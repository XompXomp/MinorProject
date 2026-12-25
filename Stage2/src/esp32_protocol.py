"""Upgraded 5-compartment Smart Bin Controller with CRC-16 UART protocol, pluggable HIL/Serial transports & overflow safety."""
from __future__ import annotations

import json
import os
import select
import termios
import time
import tty
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def build_crc_frame(payload: str) -> str:
    """Return a real newline-terminated CCITT CRC-16 framed UART packet."""
    crc = crc16_ccitt(payload.encode("ascii"))
    return f"${payload},{crc:04X}\n"


def verify_uart_packet(raw_line: str) -> Tuple[bool, str]:
    """Verify CCITT CRC-16 frame integrity and extract payload string."""
    line = raw_line.strip().replace("\\n", "")
    if len(line) < 7 or not line.startswith("$"):
        return False, ""
    last_comma = line.rfind(",")
    if last_comma <= 1 or last_comma + 5 != len(line):
        return False, ""
    payload = line[1:last_comma]
    rx_crc = line[last_comma + 1 :].upper()
    expected = f"{crc16_ccitt(payload.encode('ascii')):04X}"
    return (rx_crc == expected), payload


class BaseUARTTransport:
    """Pluggable UART transport interface (Mock, POSIX PTY/Serial, or pyserial)."""

    mode_name: str = "base"

    def send_and_receive(self, frame: str, timeout_s: float = 2.0) -> str:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MockUARTTransport(BaseUARTTransport):
    """Offline mock transport matching Stage 2 behavior."""

    mode_name = "mock"

    def __init__(self, fill_levels_ref: Optional[Dict[int, float]] = None) -> None:
        self._fills = fill_levels_ref

    def send_and_receive(self, frame: str, timeout_s: float = 2.0) -> str:
        ok, payload = verify_uart_packet(frame)
        if not ok:
            return build_crc_frame("NACK,BAD_CRC")
        parts = payload.split(",")
        cmd = parts[0]
        if cmd == "SORT" and len(parts) == 4:
            return build_crc_frame(f"ACK,{parts[1]},1250")
        if cmd == "HOME":
            return build_crc_frame("ACK,HOME,180")
        if cmd == "FILL":
            fills = self._fills or {i: 12.0 for i in range(1, 6)}
            return build_crc_frame("FILL_DATA," + ",".join(f"{fills.get(i, 12.0):.1f}" for i in range(1, 6)))
        if cmd == "ESTOP":
            return build_crc_frame("ACK,ESTOP,0")
        if cmd == "LED":
            return build_crc_frame("ACK,LED,0")
        return build_crc_frame("NACK,UNKNOWN_CMD")


class PosixSerialTransport(BaseUARTTransport):
    """Zero-dependency POSIX serial/PTY transport using stdlib os/termios/select.

    Works seamlessly with VirtualESP32HIL (/dev/ttysXXX) AND real USB-UART ESP32 devices.
    """

    mode_name = "posix_serial"

    def __init__(self, port_path: str, baudrate: int = 115200) -> None:
        self.port_path = port_path
        self.baudrate = baudrate
        self.fd: Optional[int] = None
        self.open()

    def open(self) -> None:
        if self.fd is not None:
            return
        if self.port_path.startswith("fd://"):
            self.fd = os.dup(int(self.port_path[len("fd://") :]))
            os.set_blocking(self.fd, False)
        else:
            self.fd = os.open(self.port_path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        tty.setraw(self.fd)
        try:
            attrs = termios.tcgetattr(self.fd)
            baud_const = getattr(termios, f"B{self.baudrate}", termios.B115200)
            attrs[4] = baud_const  # ispeed
            attrs[5] = baud_const  # ospeed
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        except termios.error:
            pass  # PTYs may ignore baud rate ioctl

    def send_and_receive(self, frame: str, timeout_s: float = 2.0) -> str:
        if self.fd is None:
            self.open()
        assert self.fd is not None
        if not frame.endswith("\n"):
            frame += "\n"
        # Drain stale bytes before TX
        while True:
            r, _, _ = select.select([self.fd], [], [], 0.0)
            if not r:
                break
            try:
                if not os.read(self.fd, 512):
                    break
            except BlockingIOError:
                break
        os.write(self.fd, frame.encode("ascii"))
        deadline = time.monotonic() + timeout_s
        buf = b""
        while time.monotonic() < deadline:
            remaining = max(0.01, deadline - time.monotonic())
            r, _, _ = select.select([self.fd], [], [], remaining)
            if not r:
                continue
            try:
                chunk = os.read(self.fd, 512)
            except BlockingIOError:
                continue
            if chunk:
                buf += chunk
                if b"\n" in buf:
                    line, _ = buf.split(b"\n", 1)
                    return line.decode("ascii", errors="replace").strip() + "\n"
        raise TimeoutError(f"UART RX timeout after {timeout_s:.2f}s waiting on {self.port_path}")

    def close(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None


@dataclass
class GateDecision:
    accepted: bool
    action: str  # "SORT" | "RE_SCAN" | "FALLBACK_SLOT_5" | "WAIT_ITEM" | "BIN_FULL_ALERT"
    reason: str
    chosen_class: str
    slot_id: int
    slot_name: str
    target_angle_deg: float
    confidence: float
    margin: float
    overflow_rerouted: bool = False


@dataclass
class ActuationTrace:
    states_executed: List[str]
    previous_angle_deg: float
    target_angle_deg: float
    shortest_delta_deg: float
    estimated_rotation_ms: float
    estimated_flap_cycle_ms: float
    uart_tx_packet: str
    uart_rx_ack: str
    disposal_note: str
    transport_mode: str = "mock"
    crc_verified: bool = True


class SmartBinController:
    """Confidence/margin/OOD-gated sorting controller with deterministic CRC-16 UART framing."""

    def __init__(
        self,
        rules_path: Path,
        conf_threshold: Optional[float] = None,
        margin_threshold: Optional[float] = None,
        min_proto_cosine: Optional[float] = None,
        stepper_deg_per_sec: float = 90.0,  # Matches Stage3 smooth 1.60s / 144deg profile (FoS 2.70x!)
        flap_cycle_ms: float = 650.0,
        log_path: Optional[Path] = None,
        transport: Optional[BaseUARTTransport] = None,
    ) -> None:
        self.rules_path = rules_path
        self.reload_rules()
        defaults = self.rules.get("gating_defaults", {})
        self.conf_threshold = float(conf_threshold if conf_threshold is not None else defaults.get("confidence_threshold", 0.65))
        self.margin_threshold = float(margin_threshold if margin_threshold is not None else defaults.get("margin_threshold", 0.12))
        self.min_proto_cosine = float(min_proto_cosine if min_proto_cosine is not None else defaults.get("min_proto_cosine", 0.55))
        self.stepper_deg_per_sec = stepper_deg_per_sec
        self.flap_cycle_ms = flap_cycle_ms
        self.log_path = log_path

        self.current_angle_deg: float = 0.0
        self.fill_levels_pct: Dict[int, float] = {sid: 12.0 for sid in self.slots}
        self.uncertain_queue: List[dict] = []
        self.transport: BaseUARTTransport = transport if transport is not None else MockUARTTransport(self.fill_levels_pct)

    def reload_rules(self) -> None:
        with open(self.rules_path, "r", encoding="utf-8") as f:
            self.rules = json.load(f)
        self.max_fill_pct = float(self.rules.get("max_fill_pct", 90.0))
        self.slots: Dict[int, dict] = {c["slot_id"]: c for c in self.rules["compartments"]}
        self.class_to_slot: Dict[str, int] = self.rules["waste_class_to_slot"]

    def build_uart_sort_packet(self, slot_id: int, target_angle_deg: float) -> str:
        payload = f"SORT,{slot_id},{int(round(target_angle_deg))},{int(round(self.flap_cycle_ms))}"
        return build_crc_frame(payload)

    def build_uart_home_packet(self) -> str:
        return build_crc_frame("HOME")

    def build_uart_fill_packet(self) -> str:
        return build_crc_frame("FILL")

    def build_uart_status_packet(self) -> str:
        return build_crc_frame("STATUS")

    def build_uart_led_packet(self, mode: str) -> str:
        return build_crc_frame(f"LED,{mode.upper()}")

    def build_uart_estop_packet(self) -> str:
        return build_crc_frame("ESTOP")

    def send_home(self, timeout_s: float = 4.0) -> Tuple[bool, str]:
        rx = self.transport.send_and_receive(self.build_uart_home_packet(), timeout_s=timeout_s)
        ok, payload = verify_uart_packet(rx)
        if ok and payload.startswith("ACK,HOME"):
            self.current_angle_deg = 0.0
        return ok and payload.startswith("ACK,HOME"), rx

    def send_estop(self, timeout_s: float = 1.5) -> Tuple[bool, str]:
        rx = self.transport.send_and_receive(self.build_uart_estop_packet(), timeout_s=timeout_s)
        ok, payload = verify_uart_packet(rx)
        return ok and payload.startswith("ACK,ESTOP"), rx

    def sync_fill_levels(self, timeout_s: float = 2.0) -> Tuple[bool, Dict[int, float], str]:
        rx = self.transport.send_and_receive(self.build_uart_fill_packet(), timeout_s=timeout_s)
        ok, payload = verify_uart_packet(rx)
        if ok and payload.startswith("FILL_DATA,"):
            vals = payload.split(",")[1:]
            if len(vals) == 5:
                for i, v in enumerate(vals, start=1):
                    self.fill_levels_pct[i] = float(v)
                return True, dict(self.fill_levels_pct), rx
        return False, dict(self.fill_levels_pct), rx

    def evaluate_gate(
        self,
        predicted_class: str,
        confidence: float,
        margin: float,
        max_proto_cosine: float = 1.0,
        retry_count: int = 0,
        cluttered: bool = False,
        empty_bay: bool = False,
        conf_override: Optional[float] = None,
        margin_override: Optional[float] = None,
    ) -> GateDecision:
        fallback_slot = self.slots[5]
        c_thr = self.conf_threshold if conf_override is None else conf_override
        m_thr = self.margin_threshold if margin_override is None else margin_override

        if empty_bay:
            return GateDecision(
                accepted=False,
                action="WAIT_ITEM",
                reason="Intake bay is empty; keeping flap closed and waiting for item",
                chosen_class="empty",
                slot_id=5,
                slot_name=fallback_slot["name"],
                target_angle_deg=float(fallback_slot["carousel_angle_deg"]),
                confidence=0.0,
                margin=0.0,
            )

        if cluttered:
            return GateDecision(
                accepted=False,
                action="RE_SCAN" if retry_count == 0 else "FALLBACK_SLOT_5",
                reason=(
                    "Multiple or cluttered objects detected; requesting single-item presentation"
                    if retry_count == 0
                    else "Persistent multi-object clutter after retry; safely routed to Slot 5"
                ),
                chosen_class="uncertain",
                slot_id=5,
                slot_name=fallback_slot["name"],
                target_angle_deg=float(fallback_slot["carousel_angle_deg"]),
                confidence=round(confidence, 4),
                margin=round(margin, 4),
            )

        if max_proto_cosine < self.min_proto_cosine:
            return GateDecision(
                accepted=False,
                action="FALLBACK_SLOT_5",
                reason=(
                    f"Low prototype cosine similarity ({max_proto_cosine:.3f} < {self.min_proto_cosine:.2f}); "
                    "flagged as unfamiliar/OOD and safely routed to Slot 5"
                ),
                chosen_class="ood",
                slot_id=5,
                slot_name=fallback_slot["name"],
                target_angle_deg=float(fallback_slot["carousel_angle_deg"]),
                confidence=round(confidence, 4),
                margin=round(margin, 4),
            )

        if confidence < c_thr or margin < m_thr:
            action = "RE_SCAN" if retry_count == 0 else "FALLBACK_SLOT_5"
            reason = (
                f"Below gate threshold (conf={confidence:.3f} < {c_thr:.2f} "
                f"or margin={margin:.3f} < {m_thr:.2f})"
            )
            return GateDecision(
                accepted=False,
                action=action,
                reason=reason,
                chosen_class="uncertain",
                slot_id=5,
                slot_name=fallback_slot["name"],
                target_angle_deg=float(fallback_slot["carousel_angle_deg"]),
                confidence=round(confidence, 4),
                margin=round(margin, 4),
            )

        slot_id = self.class_to_slot.get(predicted_class, 5)
        overflow_rerouted = False
        if self.fill_levels_pct.get(slot_id, 0.0) >= self.max_fill_pct:
            if slot_id != 5 and self.fill_levels_pct.get(5, 0.0) < self.max_fill_pct:
                overflow_rerouted = True
                slot_id = 5
            else:
                return GateDecision(
                    accepted=False,
                    action="BIN_FULL_ALERT",
                    reason=f"Target Slot {slot_id} and Fallback Slot 5 both reached >= {self.max_fill_pct:.0f}% capacity",
                    chosen_class=predicted_class,
                    slot_id=slot_id,
                    slot_name=self.slots[slot_id]["name"],
                    target_angle_deg=float(self.slots[slot_id]["carousel_angle_deg"]),
                    confidence=round(confidence, 4),
                    margin=round(margin, 4),
                )

        slot_info = self.slots[slot_id]
        reason = (
            f"Overflow safety rerouted to Slot 5 (primary slot >= {self.max_fill_pct:.0f}%)"
            if overflow_rerouted
            else "Passed clutter, OOD similarity, confidence, and margin gates"
        )
        return GateDecision(
            accepted=(not overflow_rerouted),
            action="FALLBACK_SLOT_5" if overflow_rerouted else "SORT",
            reason=reason,
            chosen_class=predicted_class,
            slot_id=slot_id,
            slot_name=slot_info["name"],
            target_angle_deg=float(slot_info["carousel_angle_deg"]),
            confidence=round(confidence, 4),
            margin=round(margin, 4),
            overflow_rerouted=overflow_rerouted,
        )

    def simulate_actuation(self, decision: GateDecision, update_fill: bool = True) -> Optional[ActuationTrace]:
        """Backwards-compatible actuation helper; uses configured transport when live."""
        return self.execute_actuation(decision, update_fill=update_fill)

    def execute_actuation(self, decision: GateDecision, update_fill: bool = True, timeout_s: float = 3.0) -> Optional[ActuationTrace]:
        if decision.action in ("RE_SCAN", "WAIT_ITEM", "BIN_FULL_ALERT"):
            return None

        prev = self.current_angle_deg
        target = decision.target_angle_deg
        raw_diff = (target - prev) % 360.0
        shortest_delta = raw_diff if raw_diff <= 180.0 else raw_diff - 360.0
        rotation_ms = (abs(shortest_delta) / self.stepper_deg_per_sec * 1000.0) if abs(shortest_delta) > 0 else 0.0

        uart_tx = self.build_uart_sort_packet(decision.slot_id, target)
        uart_rx = self.transport.send_and_receive(uart_tx, timeout_s=timeout_s)
        crc_ok, rx_payload = verify_uart_packet(uart_rx)

        if crc_ok and rx_payload.startswith("ACK,"):
            self.current_angle_deg = target
            if update_fill and self.transport.mode_name == "mock":
                self.fill_levels_pct[decision.slot_id] = min(100.0, self.fill_levels_pct[decision.slot_id] + 2.5)
            elif update_fill and self.transport.mode_name != "mock":
                self.sync_fill_levels(timeout_s=1.5)

        slot_info = self.slots[decision.slot_id]
        return ActuationTrace(
            states_executed=[
                "IDLE",
                "ITEM_DETECTED",
                "CLASSIFYING",
                f"ALIGNING_CAROUSEL(slot={decision.slot_id}, angle={target:.0f}deg)",
                "OPENING_INTAKE_FLAP",
                "CLOSING_FLAP",
                "LOGGED" if (crc_ok and rx_payload.startswith("ACK,")) else "UART_ERROR",
            ],
            previous_angle_deg=prev,
            target_angle_deg=target,
            shortest_delta_deg=shortest_delta,
            estimated_rotation_ms=round(rotation_ms, 2),
            estimated_flap_cycle_ms=self.flap_cycle_ms,
            uart_tx_packet=uart_tx,
            uart_rx_ack=uart_rx,
            disposal_note=slot_info["disposal_note"],
            transport_mode=self.transport.mode_name,
            crc_verified=crc_ok,
        )

    def log_event(self, payload: dict) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **payload}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def to_dict(self, decision: GateDecision, trace: Optional[ActuationTrace]) -> dict:
        return {
            "gate_decision": asdict(decision),
            "actuation_trace": asdict(trace) if trace else None,
        }
