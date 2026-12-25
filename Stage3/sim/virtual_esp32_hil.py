"""Bit-exact Virtual ESP32 Digital-Twin HIL Server over a real POSIX PTY.

Mirrors Stage3/firmware/esp32_smart_bin/src/main.cpp packet-for-packet:
- Validates CCITT CRC-16 (0x1021 / 0xFFFF) on every incoming frame
- Simulates 4:1 GT2 shortest-path stepper rotation + MG996R flap cycle
- Tracks 5-compartment fill levels (and returns $FILL_DATA)
- Supports fault injection (--inject-crc-error, --inject-jam) and --fast mode for CI tests
"""
from __future__ import annotations

import argparse
import os
import pty
import select
import sys
import threading
import time
import tty
from pathlib import Path
from typing import Dict, Optional

STAGE2_SRC = Path(__file__).resolve().parent.parent.parent / "Stage2" / "src"
if str(STAGE2_SRC) not in sys.path:
    sys.path.insert(0, str(STAGE2_SRC))

from esp32_protocol import build_crc_frame, verify_uart_packet


class VirtualESP32HIL:
    """In-process or standalone POSIX-PTY ESP32 firmware simulator."""

    def __init__(
        self,
        fast_mode: bool = True,
        inject_crc_error: bool = False,
        inject_jam: bool = False,
        initial_fills: Optional[Dict[int, float]] = None,
    ) -> None:
        self.fast_mode = fast_mode
        self.inject_crc_error = inject_crc_error
        self.inject_jam = inject_jam

        self.is_homed = True
        self.is_estop = False
        self.current_angle_deg = 0.0
        self.led_mode = "IDLE"
        self.fills: Dict[int, float] = {
            1: 12.0,
            2: 12.0,
            3: 12.0,
            4: 12.0,
            5: 12.0,
        }
        if initial_fills:
            self.fills.update(initial_fills)

        self.master_fd: Optional[int] = None
        self.slave_fd: Optional[int] = None
        self.slave_path: str = ""
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.command_log: list[dict] = []

    def start(self) -> str:
        """Open real POSIX pseudo-terminal pair and start the RX/TX loop thread."""
        self.master_fd, self.slave_fd = pty.openpty()
        tty.setraw(self.master_fd)
        tty.setraw(self.slave_fd)
        try:
            self.slave_path = os.ttyname(self.slave_fd)
        except OSError:
            # macOS sandbox may raise ERANGE in ttyname() even though the kernel PTY fd pair is live
            self.slave_path = f"fd://{self.slave_fd}"
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()
        return self.slave_path

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        for fd in (self.master_fd, self.slave_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.master_fd = None
        self.slave_fd = None

    def _compute_shortest_delta(self, target_deg: float) -> float:
        raw = (target_deg - self.current_angle_deg) % 360.0
        return raw if raw <= 180.0 else raw - 360.0

    def _estimate_motion_ms(self, delta_deg: float, flap_ms: float) -> int:
        # Matches Stage3 mechatronics_report.json: smooth 1.60 s max for 144 deg
        rot_ms = (abs(delta_deg) / 144.0) * 1600.0 if abs(delta_deg) > 0.1 else 0.0
        return int(round(rot_ms + flap_ms))

    def process_line(self, line: str) -> str:
        """Parse one raw UART frame and return one CRC-framed response."""
        ok, payload = verify_uart_packet(line)
        if not ok:
            self.command_log.append({"raw": line.strip(), "error": "BAD_CRC"})
            return build_crc_frame("NACK,BAD_CRC")

        parts = payload.split(",")
        cmd = parts[0]
        self.command_log.append({"cmd": cmd, "payload": payload})

        if cmd == "ESTOP":
            self.is_estop = True
            self.led_mode = "ESTOP"
            return build_crc_frame("ACK,ESTOP,0")

        if cmd == "HOME":
            self.is_estop = False
            self.is_homed = True
            self.current_angle_deg = 0.0
            self.led_mode = "IDLE"
            if not self.fast_mode:
                time.sleep(0.15)
            return build_crc_frame("ACK,HOME,180")

        if cmd == "FILL":
            vals = ",".join(f"{self.fills[i]:.1f}" for i in range(1, 6))
            return build_crc_frame(f"FILL_DATA,{vals}")

        if cmd == "STATUS":
            vals = ",".join(f"{self.fills[i]:.1f}" for i in range(1, 6))
            return build_crc_frame(
                f"STATUS_DATA,{self.current_angle_deg:.1f},{int(self.is_homed)},{int(self.is_estop)},{vals}"
            )

        if cmd == "LED":
            self.led_mode = parts[1] if len(parts) > 1 else "IDLE"
            return build_crc_frame("ACK,LED,0")

        if cmd == "SORT":
            if self.is_estop:
                return build_crc_frame("NACK,ESTOP_ACTIVE")
            if self.inject_jam:
                return build_crc_frame("NACK,FLAP_JAM")
            if len(parts) != 4:
                return build_crc_frame("NACK,BAD_ARGS")
            slot = int(parts[1])
            angle = float(parts[2]) % 360.0
            flap_ms = float(parts[3])
            if slot < 1 or slot > 5:
                return build_crc_frame("NACK,BAD_SLOT")

            delta = self._compute_shortest_delta(angle)
            est_ms = self._estimate_motion_ms(delta, flap_ms)
            if not self.fast_mode:
                time.sleep(min(0.35, est_ms / 1000.0 * 0.2))
            self.current_angle_deg = angle
            self.fills[slot] = min(100.0, round(self.fills[slot] + 2.5, 1))
            self.led_mode = "IDLE"
            resp = build_crc_frame(f"ACK,{slot},{est_ms}")
            if self.inject_crc_error:
                # Flip one hex digit to verify host detects corrupted RX CRC
                corrupt = resp[:-2] + ("0" if resp[-2] != "0" else "F") + "\n"
                return corrupt
            return resp

        return build_crc_frame("NACK,UNKNOWN_CMD")

    def _serve_loop(self) -> None:
        assert self.master_fd is not None
        buf = b""
        while not self._stop_evt.is_set():
            try:
                rlist, _, _ = select.select([self.master_fd], [], [], 0.05)
            except (OSError, ValueError):
                break
            if not rlist:
                continue
            try:
                chunk = os.read(self.master_fd, 512)
            except OSError:
                break
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                text = raw_line.decode("ascii", errors="replace").strip()
                if not text:
                    continue
                reply = self.process_line(text)
                try:
                    os.write(self.master_fd, reply.encode("ascii"))
                except OSError:
                    break


def main() -> None:
    parser = argparse.ArgumentParser(description="Virtual ESP32 Digital-Twin HIL Server (POSIX PTY)")
    parser.add_argument("--fast", action="store_true", help="Zero-sleep fast simulation mode")
    parser.add_argument("--inject-crc-error", action="store_true", help="Corrupt ACK CRC for fault testing")
    parser.add_argument("--inject-jam", action="store_true", help="Return NACK,FLAP_JAM on SORT commands")
    args = parser.parse_args()

    hil = VirtualESP32HIL(
        fast_mode=args.fast,
        inject_crc_error=args.inject_crc_error,
        inject_jam=args.inject_jam,
    )
    pty_path = hil.start()
    print(f"VIRTUAL_ESP32_PTY={pty_path}", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        hil.stop()


if __name__ == "__main__":
    main()
