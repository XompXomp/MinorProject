"""Automated verification suite for Stage 2 models, engines, ONNX parity, and FastAPI."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

STAGE2_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = STAGE2_ROOT / "src"
APP_DIR = STAGE2_ROOT / "app"
for p in (str(SRC_DIR), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("TORCH_HOME", str(STAGE2_ROOT / "weights" / "torch"))
os.environ.setdefault("HF_HOME", str(STAGE2_ROOT / "weights" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")


class Stage2PipelineTests(unittest.TestCase):
    def test_zero_dataset_leakage(self) -> None:
        splits_dir = STAGE2_ROOT / "data" / "splits"
        for fname in ["trashnet_splits.json", "realwaste_id_splits.json", "combined_splits.json"]:
            with open(splits_dir / fname, "r", encoding="utf-8") as f:
                data = json.load(f)
            tr_p = {r["path"] for r in data["train"]}
            va_p = {r["path"] for r in data["val"]}
            te_p = {r["path"] for r in data["test"]}
            self.assertTrue(tr_p.isdisjoint(va_p))
            self.assertTrue(tr_p.isdisjoint(te_p))
            self.assertTrue(va_p.isdisjoint(te_p))

            tr_h = {r["md5"] for r in data["train"]}
            va_h = {r["md5"] for r in data["val"]}
            te_h = {r["md5"] for r in data["test"]}
            self.assertTrue(tr_h.isdisjoint(va_h))
            self.assertTrue(tr_h.isdisjoint(te_h))
            self.assertTrue(va_h.isdisjoint(te_h))

    def test_onnx_parity_and_int8_metrics(self) -> None:
        report_path = STAGE2_ROOT / "reports" / "metrics" / "onnx_export_report.json"
        with open(report_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        self.assertLess(rep["max_abs_logit_diff_fp32"], 1e-4)
        self.assertLess(rep["max_abs_emb_diff_fp32"], 1e-4)
        self.assertLess(abs(rep["pytorch_fp32"]["macro_f1"] - rep["onnx_fp32"]["macro_f1"]), 1e-3)
        self.assertGreaterEqual(rep["onnx_int8"]["macro_f1"], rep["pytorch_fp32"]["macro_f1"] - 0.03)

    def test_clutter_detector_single_clutter_empty(self) -> None:
        from clutter_detector import HybridClutterDetector

        det = HybridClutterDetector(STAGE2_ROOT / "weights" / "yolo11n.pt", conf=0.22)
        with open(STAGE2_ROOT / "data" / "splits" / "clutter_benchmark.json", "r", encoding="utf-8") as f:
            frames = json.load(f)["frames"]

        empty_frame = next(fr for fr in frames if fr["ground_truth_status"] == "EMPTY_BAY")
        clutter_frame = next(fr for fr in frames if fr["ground_truth_status"] == "CLUTTERED")
        single_frame = next(fr for fr in frames if fr["ground_truth_status"] == "SINGLE_ITEM")

        res_e, _ = det.detect(Image.open(STAGE2_ROOT / empty_frame["path"]))
        res_c, _ = det.detect(Image.open(STAGE2_ROOT / clutter_frame["path"]))
        res_s, _ = det.detect(Image.open(STAGE2_ROOT / single_frame["path"]))

        self.assertTrue(res_e.empty_bay)
        self.assertTrue(res_c.cluttered)
        self.assertFalse(res_s.empty_bay)

    def test_qdrant_upsert_and_retrieval(self) -> None:
        from models import CLASSES
        from qdrant_engine import QdrantVectorEngine

        qd = QdrantVectorEngine(vector_dim=16, class_names=CLASSES, storage_path=None)
        rng = np.random.default_rng(7)
        base_records = []
        for c in CLASSES:
            v = rng.normal(size=16).astype(np.float32)
            base_records.append((f"base_{c}", c, v, "unit_test"))
        qd.index_batch(base_records, recreate=True)

        target_vec = np.ones(16, dtype=np.float32)
        target_vec[0] = 5.0
        qd.upsert_sample("custom_glass_bottle", "glass", target_vec, source="unit_test")
        res = qd.query(target_vec, top_k=3)
        self.assertEqual(res.predicted_class, "glass")
        self.assertGreater(res.top1_cosine, 0.99)

    def test_openclip_vlm_runs_on_cpu(self) -> None:
        from models import CLASSES
        from vlm_engine import OpenCLIPVLMEngine

        vlm = OpenCLIPVLMEngine(hf_home=STAGE2_ROOT / "weights" / "hf")
        with open(STAGE2_ROOT / "data" / "splits" / "trashnet_splits.json", "r", encoding="utf-8") as f:
            rec = json.load(f)["test"][0]
        res = vlm.predict(Image.open(STAGE2_ROOT / rec["path"]))
        self.assertIn(res.predicted_class, CLASSES)
        self.assertGreaterEqual(res.confidence, 0.0)
        self.assertLessEqual(res.confidence, 1.0)

    def test_controller_uart_and_overflow_safety(self) -> None:
        from esp32_protocol import SmartBinController, crc16_ccitt

        ctrl = SmartBinController(rules_path=STAGE2_ROOT / "config" / "disposal_rules.json")
        pkt = ctrl.build_uart_sort_packet(2, 72.0)
        self.assertTrue(pkt.startswith("$SORT,2,72,650,"))
        body = pkt[1:].split(",")[0:4]
        crc_hex = pkt.strip().split(",")[-1].replace("\\n", "")
        expected_crc = f"{crc16_ccitt(','.join(body).encode('ascii')):04X}"
        self.assertEqual(crc_hex, expected_crc)

        # Overflow test: fill Slot 1 to 92% -> must reroute safely to Slot 5
        ctrl.fill_levels_pct[1] = 92.0
        dec = ctrl.evaluate_gate("plastic", confidence=0.95, margin=0.80, max_proto_cosine=0.90)
        self.assertTrue(dec.overflow_rerouted)
        self.assertEqual(dec.slot_id, 5)
        self.assertEqual(dec.action, "FALLBACK_SLOT_5")

    def test_fastapi_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        import server

        client = TestClient(server.app)
        r_home = client.get("/")
        self.assertEqual(r_home.status_code, 200)

        r_rules = client.get("/api/rules")
        self.assertEqual(r_rules.status_code, 200)
        self.assertEqual(len(r_rules.json()["compartments"]), 5)

        r_tel = client.get("/api/telemetry")
        self.assertEqual(r_tel.status_code, 200)
        self.assertGreater(r_tel.json()["qdrant_total_vectors"], 0)

        r_samples = client.get("/api/samples")
        self.assertEqual(r_samples.status_code, 200)
        first_sid = r_samples.json()["samples"][0]["sample_id"]

        r_cls = client.post("/api/classify", data={"sample_id": first_sid, "mode": "cascaded_hybrid"})
        self.assertEqual(r_cls.status_code, 200)
        payload = r_cls.json()
        self.assertIn("controller", payload)
        self.assertIn("gate_decision", payload["controller"])

        r_add = client.post("/api/qdrant/add", data={"sample_id": first_sid, "waste_class": "plastic"})
        self.assertEqual(r_add.status_code, 200)
        self.assertEqual(r_add.json()["status"], "indexed")


if __name__ == "__main__":
    unittest.main()
