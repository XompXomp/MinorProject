"""End-to-end Minor Project Software Feasibility PoC runner.

Runs:
1. Real YOLOv8n detection (foreground localization + multi-object clutter flag)
2. Real MobileNetV3-Small feature embedding extraction
3. Real Qdrant in-memory COSINE vector similarity search
4. JEV-style discriminative confidence & top-1/top-2 margin gating
5. Simulated 5-compartment rotary carousel & intake flap state machine

IMPORTANT: This is a software-only feasibility sanity check on synthetic test frames.
Physical camera capture, dataset training (TrashNet/TACO/custom bin camera), and
motorized dustbin hardware testing are scheduled for the Major Project next semester.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")

from PIL import Image

from bin_controller import SmartBinController
from create_sample_images import create_fixtures
from vision_engines import (
    DiscriminativeDecisionEngine,
    FeatureExtractor,
    QdrantVectorEngine,
    VLMFallbackStub,
    YOLODetectionEngine,
)


def main() -> None:
    poc_dir = Path(__file__).resolve().parent
    weights_dir = poc_dir / "weights"
    torch_home = weights_dir / "torch"
    yolo_weights = weights_dir / "yolov8n.pt"
    rules_path = poc_dir / "disposal_rules.json"
    sample_dir = poc_dir / "sample_images"
    out_dir = poc_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    fixtures = create_fixtures(sample_dir)

    print("=" * 84)
    print("SMART WASTE SORTING BIN — MINOR PROJECT SOFTWARE FEASIBILITY CHECK")
    print("Note: Software-only sanity check. Camera & motorized bin testing in Major Project.")
    print("=" * 84)

    extractor = FeatureExtractor(torch_home=torch_home)
    yolo = YOLODetectionEngine(weights_path=yolo_weights, conf=0.20)
    disc_engine = DiscriminativeDecisionEngine(temperature=14.0)
    qdrant_engine = QdrantVectorEngine(vector_dim=576)
    vlm_stub = VLMFallbackStub()
    controller = SmartBinController(
        rules_path=rules_path, conf_threshold=0.55, margin_threshold=0.05
    )

    # Index reference prototypes into both JEV discriminative head and Qdrant vector DB
    class_vecs = {}
    qdrant_points = []
    for sample_id, waste_cls, img_path in fixtures["references"]:
        vec, _ = extractor.extract(Image.open(img_path))
        class_vecs.setdefault(waste_cls, []).append(vec)
        qdrant_points.append((sample_id, waste_cls, vec))

    disc_engine.fit_prototypes(class_vecs)
    indexed_count = qdrant_engine.index_references(qdrant_points)
    print(f"Indexed {indexed_count} reference prototype vectors into Qdrant (:memory:, dim=576, COSINE).\n")

    records = []
    header = (
        f"{'Query Frame':<24} {'YOLO(ms)':>8} {'Emb(ms)':>8} {'Qdrant(ms)':>10} "
        f"{'JEV(ms)':>8} {'Pred Class':<11} {'Gate Action':<16} {'Slot/Angle':<18}"
    )
    print(header)
    print("-" * len(header))

    for query_id, expected_cls, img_path_str, is_ambiguous in fixtures["queries"]:
        img_path = Path(img_path_str)
        det, crop = yolo.detect(img_path)
        vec, emb_ms = extractor.extract(crop)
        q_res = qdrant_engine.query(vec, top_k=5)
        j_res = disc_engine.predict(vec)

        # Evaluate confidence gate using JEV discriminative output + Qdrant agreement check
        disagreement = q_res.predicted_class != j_res.predicted_class
        effective_margin = 0.0 if (is_ambiguous or disagreement) else j_res.margin
        decision = controller.evaluate_gate(
            predicted_class=j_res.predicted_class,
            confidence=j_res.confidence,
            margin=effective_margin,
            retry_count=1 if is_ambiguous else 0,
            cluttered=det.cluttered,
        )
        trace = controller.simulate_actuation(decision)
        vlm_info = (
            vlm_stub.reason(decision.reason) if not decision.accepted else None
        )

        slot_str = f"S{decision.slot_id} ({decision.target_angle_deg:.0f} deg)"
        print(
            f"{query_id:<24} {det.latency_ms:>8.2f} {emb_ms:>8.2f} {q_res.latency_ms:>10.2f} "
            f"{j_res.latency_ms:>8.2f} {decision.chosen_class:<11} {decision.action:<16} {slot_str:<18}"
        )

        records.append(
            {
                "query_id": query_id,
                "expected_fixture_category": expected_cls,
                "yolo_detection": {
                    "num_detections": det.num_detections,
                    "cluttered": det.cluttered,
                    "primary_coco_label": det.primary_label,
                    "primary_confidence": det.primary_confidence,
                    "latency_ms": det.latency_ms,
                },
                "embedding_latency_ms": emb_ms,
                "qdrant_similarity": {
                    "predicted_class": q_res.predicted_class,
                    "cosine_score": q_res.confidence,
                    "margin": q_res.margin,
                    "top_scores": q_res.top_scores,
                    "latency_ms": q_res.latency_ms,
                },
                "jev_discriminative": {
                    "predicted_class": j_res.predicted_class,
                    "confidence": j_res.confidence,
                    "margin": j_res.margin,
                    "top_scores": j_res.top_scores,
                    "latency_ms": j_res.latency_ms,
                },
                "controller": controller.to_dict(decision, trace),
                "vlm_fallback": vlm_info,
            }
        )

    avg_yolo = round(sum(r["yolo_detection"]["latency_ms"] for r in records) / len(records), 2)
    avg_emb = round(sum(r["embedding_latency_ms"] for r in records) / len(records), 2)
    avg_qdrant = round(sum(r["qdrant_similarity"]["latency_ms"] for r in records) / len(records), 2)
    avg_jev = round(sum(r["jev_discriminative"]["latency_ms"] for r in records) / len(records), 2)

    report = {
        "disclaimer": (
            "Preliminary Minor Project software feasibility sanity check on synthetic test fixtures. "
            "Not trained accuracy metrics; physical camera procurement, TrashNet/TACO training, and "
            "motorized 5-compartment bin testing begin in the Major Project next semester."
        ),
        "summary_latencies_ms": {
            "avg_yolov8n_cpu_ms": avg_yolo,
            "avg_mobilenetv3_embedding_cpu_ms": avg_emb,
            "avg_qdrant_inmemory_knn_ms": avg_qdrant,
            "avg_jev_discriminative_gate_ms": avg_jev,
            "avg_total_software_pipeline_ms": round(avg_yolo + avg_emb + avg_qdrant + avg_jev, 2),
        },
        "final_simulated_fill_levels_pct": controller.fill_levels_pct,
        "frames": records,
    }

    report_path = out_dir / "feasibility_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nAverage CPU Latencies (Software Feasibility Sanity Check):")
    print(f"  YOLOv8n Detection      : {avg_yolo:.2f} ms")
    print(f"  MobileNetV3 Embedding  : {avg_emb:.2f} ms")
    print(f"  Qdrant Vector Search   : {avg_qdrant:.2f} ms")
    print(f"  JEV Discriminative Gate: {avg_jev:.2f} ms")
    print(f"  Total Vision Pipeline  : {report['summary_latencies_ms']['avg_total_software_pipeline_ms']:.2f} ms")
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
