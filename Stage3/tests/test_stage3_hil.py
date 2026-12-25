"""Automated Stage 3 Pre-Hardware Digital Twin & POSIX-PTY HIL Verification Suite."""
from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

from PIL import Image

STAGE3_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE3_ROOT.parent
STAGE2_ROOT = REPO_ROOT / "Stage2"
for p in (
    str(STAGE2_ROOT / "src"),
    str(STAGE2_ROOT / "app"),
    str(STAGE3_ROOT / "sim"),
    str(STAGE3_ROOT / "edge"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", str(STAGE2_ROOT / "weights" / "hf"))
os.environ.setdefault("TORCH_HOME", str(STAGE2_ROOT / "weights" / "torch"))
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")


class Stage3DigitalTwinTests(unittest.TestCase):
    def test_cad_artifacts_exist_and_nonempty(self) -> None:
        required = [
            STAGE3_ROOT / "cad" / "smart_bin_assembly.step",
            STAGE3_ROOT / "cad" / "smart_bin_assembly.stl",
            STAGE3_ROOT / "cad" / "laser_cut_panels.dxf",
            STAGE3_ROOT / "cad" / "smart_bin_assembly_views.png",
            STAGE3_ROOT / "cad" / "smart_bin_assembly_section_views.png",
        ]
        for path in required:
            self.assertTrue(path.exists(), f"Missing CAD artifact: {path}")
            self.assertGreater(path.stat().st_size, 5000, f"Artifact suspiciously small: {path}")

    def test_mechatronics_report_invariants(self) -> None:
        rep_path = STAGE3_ROOT / "reports" / "mechatronics_report.json"
        self.assertTrue(rep_path.exists())
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(rep["carousel_dynamics"]["gt2_4to1_fos"], 2.5)
        self.assertGreater(rep["trapdoor_flap_dynamics"]["swing_clearance_margin_mm"], 10.0)
        self.assertTrue(rep["cycle_time_budget_ms"]["passes_target"])
        # Verify 90 deg DFOV lens covers full drop tray
        l90 = next(l for l in rep["camera_fov_analysis"]["lenses"] if l["diag_fov_deg"] == 90.0)
        self.assertTrue(l90["covers_full_tray"])

    def test_power_electronics_and_spice_netlists(self) -> None:
        rep = json.loads((STAGE3_ROOT / "reports" / "power_electronics_report.json").read_text(encoding="utf-8"))
        self.assertTrue(rep["servo_and_led_buck_12v_to_5v5_3a"]["passed"])
        self.assertTrue(rep["logic_buck_12v_to_5v1_5a"]["passed"])
        div = rep["hcsr04_echo_divider_5v_to_3v3"]
        self.assertGreaterEqual(div["v_out_min_v"], 3.0)
        self.assertLessEqual(div["v_out_max_v"], 3.45)

        for name in [
            "buck_servo_5v5.cir",
            "buck_logic_5v1.cir",
            "hcsr04_echo_divider.cir",
            "esp32_rail_filter.cir",
        ]:
            p = STAGE3_ROOT / "electronics" / "spice" / name
            self.assertTrue(p.exists(), f"Missing SPICE deck: {p}")
            self.assertIn(".end", p.read_text(encoding="utf-8"))

        self.assertTrue((STAGE3_ROOT / "electronics" / "smart_bin_wiring_diagram.png").exists())
        self.assertTrue((STAGE3_ROOT / "electronics" / "smart_bin_wiring_diagram.svg").exists())

    def test_posix_pty_closed_loop_hil(self) -> None:
        from esp32_protocol import PosixSerialTransport, SmartBinController, verify_uart_packet
        from virtual_esp32_hil import VirtualESP32HIL

        hil = VirtualESP32HIL(fast_mode=True, initial_fills={1: 15.0, 2: 92.0, 3: 10.0, 4: 10.0, 5: 10.0})
        pty_path = hil.start()
        transport = PosixSerialTransport(pty_path)
        try:
            ctrl = SmartBinController(rules_path=STAGE2_ROOT / "config" / "disposal_rules.json", transport=transport)

            # 1. Home command
            ok_home, rx_home = ctrl.send_home()
            self.assertTrue(ok_home, f"HOME failed: {rx_home}")
            self.assertEqual(ctrl.current_angle_deg, 0.0)

            # 2. Sync real fills from Virtual ESP32
            ok_fill, fills, _ = ctrl.sync_fill_levels()
            self.assertTrue(ok_fill)
            self.assertEqual(fills[2], 92.0)

            # 3. Normal sort (plastic -> Slot 1 @ 0 deg)
            d1 = ctrl.evaluate_gate("plastic", confidence=0.95, margin=0.80, max_proto_cosine=0.90)
            tr1 = ctrl.execute_actuation(d1, update_fill=True)
            self.assertIsNotNone(tr1)
            self.assertTrue(tr1.crc_verified)
            self.assertEqual(tr1.transport_mode, "posix_serial")
            self.assertEqual(ctrl.fill_levels_pct[1], 17.5)

            # 4. Overflow reroute (paper -> Slot 2 is 92% -> must reroute to Slot 5 @ 288 deg!)
            d2 = ctrl.evaluate_gate("paper", confidence=0.96, margin=0.82, max_proto_cosine=0.92)
            self.assertTrue(d2.overflow_rerouted)
            self.assertEqual(d2.slot_id, 5)
            tr2 = ctrl.execute_actuation(d2, update_fill=True)
            self.assertIsNotNone(tr2)
            self.assertTrue(tr2.crc_verified)
            self.assertEqual(ctrl.current_angle_deg, 288.0)
            self.assertEqual(ctrl.fill_levels_pct[5], 12.5)

            # 5. Fault injection: corrupted TX packet must return $NACK,BAD_CRC
            bad_rx = transport.send_and_receive("$SORT,1,0,650,DEAD\n")
            ok_nack, payload_nack = verify_uart_packet(bad_rx)
            self.assertTrue(ok_nack)
            self.assertEqual(payload_nack, "NACK,BAD_CRC")

            # 6. E-Stop blocks further SORT commands
            ok_es, _ = ctrl.send_estop()
            self.assertTrue(ok_es)
            d3 = ctrl.evaluate_gate("metal", confidence=0.95, margin=0.85, max_proto_cosine=0.90)
            tr3 = ctrl.execute_actuation(d3, update_fill=False)
            self.assertIsNotNone(tr3)
            self.assertIn("NACK,ESTOP_ACTIVE", tr3.uart_rx_ack)
        finally:
            transport.close()
            hil.stop()

    def test_camera_daemon_synthetic_stream_and_edge_assets(self) -> None:
        from camera_daemon import build_pipeline, run_synthetic_stream

        self.assertTrue((STAGE2_ROOT / "weights" / "onnx" / "yolo11n_320.onnx").exists())
        self.assertTrue((STAGE3_ROOT / "edge" / "openclip_text_embeddings.npz").exists())

        pipe, hil = build_pipeline(use_hil=True)
        try:
            results = run_synthetic_stream(pipe)
            self.assertEqual(len(results), 3)
            by_name = {r["scenario"]: r for r in results}
            self.assertTrue(by_name["EMPTY_BAY"]["motion_settled"])
            self.assertEqual(by_name["EMPTY_BAY"]["final_action"], "WAIT_ITEM")
            self.assertEqual(by_name["CLUTTERED_2STAGE"]["attempt_0_action"], "RE_SCAN")
            self.assertEqual(by_name["CLUTTERED_2STAGE"]["retries_used"], 1)
            self.assertEqual(by_name["CLUTTERED_2STAGE"]["final_action"], "FALLBACK_SLOT_5")
            self.assertTrue(by_name["CLUTTERED_2STAGE"]["crc_verified"])
        finally:
            pipe.controller.transport.close()
            if hil:
                hil.stop()

    def test_fastapi_hil_endpoints(self) -> None:
        from fastapi.testclient import TestClient
        import server

        client = TestClient(server.app)
        r_conn = client.post("/api/hil/connect_pty")
        self.assertEqual(r_conn.status_code, 200)
        self.assertEqual(r_conn.json()["transport_mode"], "posix_serial")
        try:
            r_home = client.post("/api/hil/home")
            self.assertEqual(r_home.status_code, 200)
            self.assertTrue(r_home.json()["ok"])

            r_fill = client.post("/api/hil/fill")
            self.assertEqual(r_fill.status_code, 200)
            self.assertTrue(r_fill.json()["ok"])

            r_stat = client.get("/api/hil/status")
            self.assertEqual(r_stat.status_code, 200)
            self.assertTrue(r_stat.json()["virtual_hil_active"])
        finally:
            client.post("/api/hil/connect_pty", data={"mode": "mock"})

    def test_native_cpp_firmware_and_crc_parity(self) -> None:
        import subprocess
        from esp32_protocol import crc16_ccitt

        fw_rep_path = STAGE3_ROOT / "reports" / "firmware_native_test_report.json"
        self.assertTrue(fw_rep_path.exists())
        fw_rep = json.loads(fw_rep_path.read_text(encoding="utf-8"))
        self.assertTrue(fw_rep["all_passed"])
        self.assertEqual(fw_rep["failed"], 0)
        self.assertGreaterEqual(fw_rep["passed"], 20)

        bin_path = Path("/tmp/test_esp32_fw")
        if bin_path.exists():
            for payload in ("SORT,1,0,650", "SORT,2,72,650", "SORT,5,288,650", "HOME", "FILL", "ESTOP"):
                py_crc = f"{crc16_ccitt(payload.encode('ascii')):04X}"
                cpp_crc = subprocess.check_output([str(bin_path), "--crc", payload], text=True).strip()
                self.assertEqual(py_crc, cpp_crc, f"CRC mismatch on {payload}")

    def test_kinematic_sweep_and_showcase_steps(self) -> None:
        k_path = STAGE3_ROOT / "reports" / "kinematic_sweep_report.json"
        self.assertTrue(k_path.exists())
        k = json.loads(k_path.read_text(encoding="utf-8"))
        self.assertTrue(k["all_carousel_poses_clear"])
        self.assertTrue(k["all_flap_poses_clear"])
        self.assertTrue(k["all_drop_items_clear"])
        for p in k["exports"].values():
            fp = Path(p)
            self.assertTrue(fp.exists(), f"Missing export: {fp}")
            self.assertGreater(fp.stat().st_size, 5000)

    def test_150trial_hil_endurance_and_cache_parity(self) -> None:
        e_path = STAGE3_ROOT / "reports" / "hil_endurance_150trials.json"
        self.assertTrue(e_path.exists())
        e = json.loads(e_path.read_text(encoding="utf-8"))
        self.assertEqual(e["total_trials"], 150)
        self.assertEqual(e["chaos_and_fault_recovery"]["crc_recovery_rate"], 1.0)
        self.assertTrue(e["chaos_and_fault_recovery"]["estop_recovered"])
        self.assertGreater(e["chaos_and_fault_recovery"]["overflow_reroutes_triggered"], 0)
        self.assertLess(e["kinematic_and_timing"]["max_cycle_ms"], 2500.0)
        self.assertTrue((STAGE3_ROOT / "reports" / "figures" / "fig_hil_endurance_150trials.png").exists())

        prof_path = STAGE3_ROOT / "reports" / "edge_profile_report.json"
        self.assertTrue(prof_path.exists())
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
        self.assertTrue(prof["openclip_vlm"]["loaded_from_cache"])
        self.assertTrue(prof["openclip_vlm"]["parity_ok"])
        self.assertLess(prof["openclip_vlm"]["text_prototype_max_abs_diff"], 1e-5)

    def test_real_ngspice_simulations(self) -> None:
        rep = json.loads((STAGE3_ROOT / "reports" / "ngspice_sim_report.json").read_text(encoding="utf-8"))
        self.assertTrue(rep["all_5_decks_passed"])
        r = rep["results"]
        self.assertAlmostEqual(r["buck_servo_5v5"]["vout_avg_v"], 5.5, delta=0.15)
        self.assertAlmostEqual(r["buck_logic_5v1"]["vout_avg_v"], 5.1, delta=0.15)
        self.assertAlmostEqual(r["hcsr04_echo_divider"]["vout_at_5v_v"], 3.3333, delta=0.01)
        self.assertGreater(r["snubber_peaking_reduction_db"], 6.0)
        self.assertLess(r["esp32_rail_filter_snubbed"]["peak_db"], 2.0)
        self.assertTrue((STAGE3_ROOT / "reports" / "figures" / "fig_ngspice_waveforms.png").exists())

    def test_real_calculix_fea_studies(self) -> None:
        rep = json.loads((STAGE3_ROOT / "reports" / "calculix_fea_report.json").read_text(encoding="utf-8"))
        for key in ("trapdoor_flap_10n_bending", "top_lid_5n_rigidity"):
            st = rep["studies"][key]
            self.assertEqual(st["fea_trust_status"], "trusted")
            self.assertEqual(st["force_equilibrium_error_pct"], 0.0)
            self.assertGreaterEqual(st["safety_factor"], 2.0)

    def test_real_mujoco_drop_physics(self) -> None:
        rep = json.loads((STAGE3_ROOT / "reports" / "mujoco_drop_report.json").read_text(encoding="utf-8"))
        self.assertTrue(rep["all_items_landed_in_target_slot"])
        self.assertEqual(len(rep["scenarios"]), 4)
        for s in rep["scenarios"]:
            self.assertTrue(s["landed_in_slot1"])
            self.assertLess(s["flap_to_bin_drop_s"], 0.65)
        self.assertTrue((STAGE3_ROOT / "reports" / "figures" / "fig_mujoco_drop_physics.png").exists())

    def test_real_kicad_pcb_and_gerbers(self) -> None:
        rep = json.loads((STAGE3_ROOT / "reports" / "kicad_pcb_report.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["electrical_drc_errors"], 0)
        self.assertEqual(rep["unconnected_count"], 0)
        self.assertTrue((STAGE3_ROOT / "electronics" / "pcb" / "smart_bin_controller.kicad_pcb").exists())
        self.assertTrue((STAGE3_ROOT / "electronics" / "pcb" / "smart_bin_controller_pcb.step").exists())
        self.assertTrue((STAGE3_ROOT / "electronics" / "pcb" / "smart_bin_controller_pcb_3d.png").exists())
        gerbers = list((STAGE3_ROOT / "electronics" / "pcb" / "gerbers").glob("*"))
        self.assertGreaterEqual(len(gerbers), 10)
        # Confirm full 8/8 COTS pack including NEMA-17 STEP
        self.assertTrue((STAGE3_ROOT / "cad" / "cots" / "cots_8020_openbuilds_nema-nema17-40.step").exists())


if __name__ == "__main__":
    unittest.main()
