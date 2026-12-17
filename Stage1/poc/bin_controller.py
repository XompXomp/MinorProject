"""Simulated 5-compartment smart dustbin controller and confidence-gated decision logic.

Minor Project Software PoC only — physical ESP32/stepper/servo hardware actuation
will replace the simulated timing and state transitions in the Major Project.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class GateDecision:
    accepted: bool
    action: str  # "SORT" | "RE_SCAN" | "FALLBACK_SLOT_5"
    reason: str
    chosen_class: str
    slot_id: int
    slot_name: str
    target_angle_deg: float
    confidence: float
    margin: float


@dataclass
class ActuationTrace:
    states_executed: List[str]
    previous_angle_deg: float
    target_angle_deg: float
    shortest_delta_deg: float
    estimated_rotation_ms: float
    estimated_flap_cycle_ms: float
    disposal_note: str


class SmartBinController:
    """Implements JEV-style confidence-gated sorting and simulated 5-slot carousel actuation."""

    def __init__(
        self,
        rules_path: Path,
        conf_threshold: float = 0.65,
        margin_threshold: float = 0.10,
        stepper_deg_per_sec: float = 180.0,
        flap_cycle_ms: float = 650.0,
    ) -> None:
        with open(rules_path, "r", encoding="utf-8") as f:
            self.rules = json.load(f)

        self.conf_threshold = conf_threshold
        self.margin_threshold = margin_threshold
        self.stepper_deg_per_sec = stepper_deg_per_sec
        self.flap_cycle_ms = flap_cycle_ms

        self.slots: Dict[int, dict] = {
            c["slot_id"]: c for c in self.rules["compartments"]
        }
        self.class_to_slot: Dict[str, int] = self.rules["waste_class_to_slot"]
        self.coco_to_waste: Dict[str, str] = self.rules["coco_to_waste_heuristic"]
        self.current_angle_deg: float = 0.0
        self.fill_levels_pct: Dict[int, float] = {sid: 12.0 for sid in self.slots}

    def evaluate_gate(
        self,
        predicted_class: str,
        confidence: float,
        margin: float,
        retry_count: int = 0,
        cluttered: bool = False,
    ) -> GateDecision:
        """Apply discriminative confidence + top-1/top-2 margin gating before moving hardware."""
        fallback_slot = self.slots[5]

        if cluttered:
            return GateDecision(
                accepted=False,
                action="RE_SCAN" if retry_count == 0 else "FALLBACK_SLOT_5",
                reason="Multiple or cluttered objects detected; requesting single-item presentation"
                if retry_count == 0
                else "Persistent clutter after retry; safely routed to Slot 5 to avoid contamination",
                chosen_class="uncertain",
                slot_id=5,
                slot_name=fallback_slot["name"],
                target_angle_deg=float(fallback_slot["carousel_angle_deg"]),
                confidence=round(confidence, 4),
                margin=round(margin, 4),
            )

        if confidence < self.conf_threshold or margin < self.margin_threshold:
            action = "RE_SCAN" if retry_count == 0 else "FALLBACK_SLOT_5"
            reason = (
                f"Below gate threshold (conf={confidence:.3f} < {self.conf_threshold:.2f} "
                f"or margin={margin:.3f} < {self.margin_threshold:.2f})"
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
        slot_info = self.slots[slot_id]
        return GateDecision(
            accepted=True,
            action="SORT",
            reason="Passed confidence and margin thresholds",
            chosen_class=predicted_class,
            slot_id=slot_id,
            slot_name=slot_info["name"],
            target_angle_deg=float(slot_info["carousel_angle_deg"]),
            confidence=round(confidence, 4),
            margin=round(margin, 4),
        )

    def simulate_actuation(self, decision: GateDecision) -> Optional[ActuationTrace]:
        """Simulate stepper carousel alignment and servo intake flap cycle."""
        if decision.action == "RE_SCAN":
            return None

        prev = self.current_angle_deg
        target = decision.target_angle_deg
        raw_diff = (target - prev) % 360.0
        shortest_delta = raw_diff if raw_diff <= 180.0 else raw_diff - 360.0
        rotation_ms = abs(shortest_delta) / self.stepper_deg_per_sec * 1000.0

        self.current_angle_deg = target
        self.fill_levels_pct[decision.slot_id] = min(
            100.0, self.fill_levels_pct[decision.slot_id] + 2.5
        )
        slot_info = self.slots[decision.slot_id]

        return ActuationTrace(
            states_executed=[
                "IDLE",
                "ITEM_DETECTED",
                "CLASSIFYING",
                f"ALIGNING_CAROUSEL(slot={decision.slot_id}, angle={target:.0f}deg)",
                "OPENING_INTAKE_FLAP",
                "CLOSING_FLAP",
                "LOGGED",
            ],
            previous_angle_deg=prev,
            target_angle_deg=target,
            shortest_delta_deg=shortest_delta,
            estimated_rotation_ms=round(rotation_ms, 2),
            estimated_flap_cycle_ms=self.flap_cycle_ms,
            disposal_note=slot_info["disposal_note"],
        )

    def to_dict(self, decision: GateDecision, trace: Optional[ActuationTrace]) -> dict:
        return {
            "gate_decision": asdict(decision),
            "actuation_trace": asdict(trace) if trace else None,
        }
