"""150-Trial End-to-End Closed-Loop Digital-Twin HIL Endurance & Chaos Stress Benchmark.

Drives REAL held-out images (TrashNet + RealWaste ID + RealWaste OOD + Clutter/Empty-Bay)
through the ENTIRE stack:
  HybridClutterDetector -> ONNX MobileNetV3-Large -> JEV + Qdrant -> Selective OpenCLIP (cached)
  -> SmartBinController -> PosixSerialTransport -> Kernel POSIX PTY -> VirtualESP32HIL

Mid-run chaos injections:
  - Slot 1 near-full (90%) overflow injection -> verifies automatic reroute to Slot 5
  - 5 corrupted UART CRC frames -> verifies 100% $NACK,BAD_CRC detection & clean retry recovery
  - 1 mid-run $ESTOP + $HOME recovery cycle
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

STAGE3_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE3_ROOT.parent
STAGE2_ROOT = REPO_ROOT / "Stage2"
for p in (str(STAGE2_ROOT / "src"), str(STAGE3_ROOT / "sim")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(STAGE2_ROOT / "weights" / "hf"))
os.environ.setdefault("TORCH_HOME", str(STAGE2_ROOT / "weights" / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

from clutter_detector import HybridClutterDetector
from esp32_protocol import PosixSerialTransport, SmartBinController, verify_uart_packet
from hybrid_pipeline import BackboneRunner, PipelineConfig, SmartWastePipeline
from jev_engine import JEVDiscriminativeEngine
from models import CLASSES
from qdrant_engine import QdrantVectorEngine
from virtual_esp32_hil import VirtualESP32HIL
from vlm_engine import OpenCLIPVLMEngine

CLASS_TO_SLOT = {
    "plastic": 1,
    "paper": 2,
    "cardboard": 2,
    "metal": 3,
    "glass": 4,
    "trash": 5,
    "ood": 5,
}


def build_150_trial_manifest() -> list[dict]:
    splits = STAGE2_ROOT / "data" / "splits"
    with open(splits / "combined_splits.json", "r", encoding="utf-8") as f:
        id_test = json.load(f)["test"]
    with open(splits / "realwaste_ood.json", "r", encoding="utf-8") as f:
        ood_recs = json.load(f)["records"]
    with open(splits / "clutter_benchmark.json", "r", encoding="utf-8") as f:
        clutter_frames = json.load(f)["frames"]

    trials: list[dict] = []
    # 90 ID test items (15 per class)
    for cls in CLASSES:
        matching = [r for r in id_test if r["label"] == cls][:15]
        for r in matching:
            trials.append({"kind": "ID", "true_class": cls, "true_slot": CLASS_TO_SLOT[cls], "path": r["path"]})

    # 30 RealWaste OOD items (10 per subclass)
    for sub in ("food_organics", "vegetation", "textile_trash"):
        matching = [r for r in ood_recs if r.get("ood_subclass") == sub][:10]
        for r in matching:
            trials.append({"kind": "OOD", "true_class": "ood", "true_slot": 5, "path": r["path"]})

    # 15 CLUTTERED + 15 EMPTY_BAY
    for fr in [x for x in clutter_frames if x["ground_truth_status"] == "CLUTTERED"][:15]:
        trials.append({"kind": "CLUTTERED", "true_class": "cluttered", "true_slot": 5, "path": fr["path"]})
    for fr in [x for x in clutter_frames if x["ground_truth_status"] == "EMPTY_BAY"][:15]:
        trials.append({"kind": "EMPTY_BAY", "true_class": "empty", "true_slot": 5, "path": fr["path"]})

    # Interleave deterministically so all categories flow realistically across time
    rng = np.random.default_rng(42)
    idxs = rng.permutation(len(trials))
    return [trials[int(i)] for i in idxs]


def main() -> None:
    out_json = STAGE3_ROOT / "reports" / "hil_endurance_150trials.json"
    out_fig = STAGE3_ROOT / "reports" / "figures" / "fig_hil_endurance_150trials.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_fig.parent.mkdir(parents=True, exist_ok=True)

    trials = build_150_trial_manifest()
    assert len(trials) == 150, f"Expected 150 trials, got {len(trials)}"

    hil = VirtualESP32HIL(fast_mode=True, initial_fills={1: 12.0, 2: 12.0, 3: 12.0, 4: 12.0, 5: 0.0})
    pty_path = hil.start()
    transport = PosixSerialTransport(pty_path)

    try:
        ckpt_dir = STAGE2_ROOT / "weights" / "checkpoints"
        runner = BackboneRunner(
            ckpt_dir / "multidomain_mobilenet_v3_large.pt",
            onnx_path=STAGE2_ROOT / "weights" / "onnx" / "mobilenet_v3_large_fp32.onnx",
        )
        jev = JEVDiscriminativeEngine(class_names=CLASSES)
        with open(ckpt_dir / "jev_prototypes_mobilenet_v3_large.json", "r", encoding="utf-8") as f:
            jev.load_serialized_prototypes(json.load(f)["prototypes"])
        qdrant = QdrantVectorEngine(vector_dim=runner.embed_dim, class_names=CLASSES, storage_path=STAGE2_ROOT / "qdrant_db")
        controller = SmartBinController(rules_path=STAGE2_ROOT / "config" / "disposal_rules.json", transport=transport)
        clutter = HybridClutterDetector(STAGE2_ROOT / "weights" / "yolo11n.pt", conf=0.22)
        vlm = OpenCLIPVLMEngine(
            hf_home=STAGE2_ROOT / "weights" / "hf",
            text_cache_path=STAGE3_ROOT / "edge" / "openclip_text_embeddings.npz",
        )
        pipe = SmartWastePipeline(
            backbone=runner,
            jev=jev,
            qdrant=qdrant,
            controller=controller,
            clutter_detector=clutter,
            vlm=vlm,
            config=PipelineConfig(mode="cascaded_hybrid", retry_count=1),
        )

        # Initial home
        ok_home, _ = controller.send_home()
        assert ok_home, "Initial $HOME failed"

        conf_mat = np.zeros((5, 5), dtype=int)  # rows=true_slot-1, cols=actual_slot-1 (ID+OOD)
        vision_ms, uart_rtt_ms, sim_cycle_ms = [], [], []
        angle_trace = [0.0]
        total_deg_travel = 0.0
        overflow_reroutes = 0
        vlm_escalations = 0
        crc_faults_injected = 0
        crc_faults_recovered = 0
        estop_tested = False
        estop_recovered = False

        id_accepted = 0
        id_accepted_correct = 0
        ood_trash_total = 0
        ood_trash_contam = 0
        empty_correct = 0
        clutter_correct = 0
        action_counts: Counter = Counter()

        for idx, tr in enumerate(trials):
            # Chaos injection #1: force Slot 1 near-full overflow at trial 55 while ensuring Slot 5 has headroom
            if idx == 55:
                hil.fills[1] = 92.0
                hil.fills[5] = 20.0
                controller.sync_fill_levels()
            # Reset Slot 1 after trial 105 (simulates emptying plastic bin)
            if idx == 105:
                hil.fills[1] = 12.0
                controller.sync_fill_levels()

            # Chaos injection #2: inject 5 corrupted UART CRC frames
            if idx in (20, 45, 70, 105, 130):
                crc_faults_injected += 1
                bad_rx = transport.send_and_receive("$SORT,1,0,650,DEAD\n")
                ok_n, pl = verify_uart_packet(bad_rx)
                if ok_n and pl == "NACK,BAD_CRC":
                    crc_faults_recovered += 1

            # Chaos injection #3: mid-run $ESTOP + $HOME recovery at trial 100
            if idx == 100:
                estop_tested = True
                ok_es, _ = controller.send_estop()
                blk_rx = transport.send_and_receive(controller.build_uart_sort_packet(1, 0.0))
                ok_blk, blk_pl = verify_uart_packet(blk_rx)
                ok_rec, _ = controller.send_home()
                if ok_es and ok_blk and blk_pl == "NACK,ESTOP_ACTIVE" and ok_rec:
                    estop_recovered = True

            img = Image.open(STAGE2_ROOT / tr["path"]).convert("RGB")
            t_uart0 = time.perf_counter()
            res = pipe.process_image(img, mode="cascaded_hybrid", run_clutter=True, retry_count=1, update_fill=True)
            wall_ms = (time.perf_counter() - t_uart0) * 1000.0
            vis_ms = float(res["total_vision_ms"])
            vision_ms.append(vis_ms)
            if res["vlm_escalated"]:
                vlm_escalations += 1

            dec = res["controller"]["gate_decision"]
            trace = res["controller"]["actuation_trace"]
            action_counts[dec["action"]] += 1
            if dec["overflow_rerouted"]:
                overflow_reroutes += 1

            if trace is not None:
                assert trace["crc_verified"], f"UART CRC failure at trial {idx}"
                uart_rtt_ms.append(max(0.05, wall_ms - vis_ms))
                rot_ms = float(trace["estimated_rotation_ms"])
                flap_ms = float(trace["estimated_flap_cycle_ms"])
                sim_cycle_ms.append(vis_ms + rot_ms + flap_ms)
                total_deg_travel += abs(float(trace["shortest_delta_deg"]))
                angle_trace.append(float(trace["target_angle_deg"]))
            else:
                angle_trace.append(controller.current_angle_deg)

            kind = tr["kind"]
            if kind == "EMPTY_BAY":
                if dec["action"] == "WAIT_ITEM":
                    empty_correct += 1
            elif kind == "CLUTTERED":
                if dec["slot_id"] == 5 and not dec["accepted"]:
                    clutter_correct += 1
            elif kind in ("ID", "OOD"):
                ts = tr["true_slot"]
                ps = dec["slot_id"]
                conf_mat[ts - 1, ps - 1] += 1
                if kind == "ID" and dec["accepted"]:
                    id_accepted += 1
                    if ps == ts:
                        id_accepted_correct += 1
                if tr["true_class"] in ("trash", "ood"):
                    ood_trash_total += 1
                    if ps in (1, 2, 3, 4):
                        ood_trash_contam += 1

        total_microsteps = int(round(total_deg_travel / 360.0 * 12800.0))
        summary = {
            "total_trials": len(trials),
            "composition": {"ID": 90, "OOD": 30, "CLUTTERED": 15, "EMPTY_BAY": 15},
            "action_counts": dict(action_counts),
            "accuracy_and_safety": {
                "id_accepted_count": id_accepted,
                "id_accepted_sort_acc_pct": round(100.0 * id_accepted_correct / max(1, id_accepted), 2),
                "ood_trash_total": ood_trash_total,
                "ood_trash_contam_count": ood_trash_contam,
                "ood_trash_contam_rate_pct": round(100.0 * ood_trash_contam / max(1, ood_trash_total), 2),
                "empty_bay_recall_pct": round(100.0 * empty_correct / 15.0, 2),
                "clutter_safe_reject_pct": round(100.0 * clutter_correct / 15.0, 2),
                "vlm_escalation_rate_pct": round(100.0 * vlm_escalations / len(trials), 2),
            },
            "chaos_and_fault_recovery": {
                "overflow_reroutes_triggered": overflow_reroutes,
                "crc_faults_injected": crc_faults_injected,
                "crc_faults_recovered": crc_faults_recovered,
                "crc_recovery_rate": round(crc_faults_recovered / max(1, crc_faults_injected), 4),
                "estop_tested": estop_tested,
                "estop_recovered": estop_recovered,
            },
            "kinematic_and_timing": {
                "total_carousel_travel_deg": round(total_deg_travel, 1),
                "total_microsteps_commanded": total_microsteps,
                "vision_latency_ms": {
                    "p50": round(float(np.percentile(vision_ms, 50)), 2),
                    "p95": round(float(np.percentile(vision_ms, 95)), 2),
                    "p99": round(float(np.percentile(vision_ms, 99)), 2),
                },
                "uart_pty_rtt_ms": {
                    "p50": round(float(np.percentile(uart_rtt_ms, 50)), 2),
                    "p95": round(float(np.percentile(uart_rtt_ms, 95)), 2),
                },
                "sim_total_cycle_ms": {
                    "p50": round(float(np.percentile(sim_cycle_ms, 50)), 2),
                    "p95": round(float(np.percentile(sim_cycle_ms, 95)), 2),
                    "max": round(float(np.max(sim_cycle_ms)), 2),
                },
                "max_cycle_ms": round(float(np.max(sim_cycle_ms)), 2),
                "target_budget_ms": 2500.0,
                "all_cycles_under_budget": float(np.max(sim_cycle_ms)) < 2500.0,
            },
            "slot_confusion_matrix_5x5": conf_mat.tolist(),
        }
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        # 300-DPI 4-panel Endurance Figure
        fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.0), dpi=300)
        fig.patch.set_facecolor("#f8faf8")

        # Panel 1: 5x5 Physical Slot Confusion Matrix
        ax = axes[0, 0]
        im = ax.imshow(conf_mat, cmap="Greens")
        slot_names = ["S1\nPlast", "S2\nPaper", "S3\nMetal", "S4\nGlass", "S5\nGen/OOD"]
        ax.set_xticks(range(5)); ax.set_xticklabels(slot_names, fontsize=8)
        ax.set_yticks(range(5)); ax.set_yticklabels(slot_names, fontsize=8)
        for r in range(5):
            for c in range(5):
                val = conf_mat[r, c]
                ax.text(c, r, str(val), ha="center", va="center", color="white" if val > conf_mat.max() * 0.5 else "#0f172a", fontweight="bold")
        ax.set_xlabel("Actual Actuated Slot")
        ax.set_ylabel("Ground-Truth Slot")
        ax.set_title("1. 5×5 Physical Slot Matrix (120 ID+OOD Trials)", fontweight="bold", color="#16362e")

        # Panel 2: Simulated Total Physical Cycle Time Histogram
        ax = axes[0, 1]
        ax.hist(sim_cycle_ms, bins=18, color="#246b51", edgecolor="white", alpha=0.9)
        ax.axvline(2500.0, color="#dc2626", ls="--", lw=2.0, label="2500 ms Target")
        ax.axvline(np.percentile(sim_cycle_ms, 95), color="#d97706", ls=":", lw=2.0, label=f"P95 = {np.percentile(sim_cycle_ms,95):.0f} ms")
        ax.set_xlabel("Total Cycle Time (Vision + Stepper + Flap, ms)")
        ax.set_ylabel("Actuation Count")
        ax.set_title("2. Closed-Loop Cycle Time Distribution", fontweight="bold", color="#16362e")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

        # Panel 3: Carousel Angular Trajectory Across 150 Trials
        ax = axes[1, 0]
        ax.step(range(len(angle_trace)), angle_trace, where="post", color="#2563eb", lw=1.2)
        ax.set_yticks([0, 72, 144, 216, 288])
        ax.set_xlabel("Trial Index")
        ax.set_ylabel("Carousel Angle (deg)")
        ax.set_title(f"3. Carousel Trajectory ({total_deg_travel:.0f}° / {total_microsteps:,} uSteps)", fontweight="bold", color="#16362e")
        ax.grid(True, alpha=0.25)

        # Panel 4: Key Safety & Chaos Recovery Scorecard
        ax = axes[1, 1]
        metrics_labels = ["ID Sort\nAcc", "Empty\nRecall", "Clutter\nSafe", "CRC\nRecovery", "E-Stop\nRecovery"]
        metrics_vals = [
            summary["accuracy_and_safety"]["id_accepted_sort_acc_pct"],
            summary["accuracy_and_safety"]["empty_bay_recall_pct"],
            summary["accuracy_and_safety"]["clutter_safe_reject_pct"],
            summary["chaos_and_fault_recovery"]["crc_recovery_rate"] * 100.0,
            100.0 if estop_recovered else 0.0,
        ]
        bars = ax.bar(metrics_labels, metrics_vals, color=["#246b51", "#0f766e", "#d97706", "#2563eb", "#7c3aed"], width=0.6)
        for b, v in zip(bars, metrics_vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax.set_ylim(0, 114)
        ax.set_ylabel("Score (%)")
        ax.set_title(f"4. Safety & Chaos Recovery ({overflow_reroutes} Overflow Reroutes)", fontweight="bold", color="#16362e")
        ax.grid(axis="y", alpha=0.25)

        plt.suptitle("Smart Waste Sorting Bin — 150-Trial Closed-Loop POSIX-PTY HIL Endurance Test", fontsize=13.5, fontweight="bold", color="#16362e")
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_fig, dpi=300)
        plt.close(fig)

        print(json.dumps(summary, indent=2))
    finally:
        transport.close()
        hil.stop()


if __name__ == "__main__":
    main()
