"""Real MuJoCo 3D rigid-body gravity & contact-dynamics drop-chute simulation.

Models the exact Smart Waste Sorting Bin geometry (meters):
  - mid_deck chute aperture: 150 mm radial (X=0.040..0.190) x 170 mm tangential (Y=-0.085..+0.085) @ Z=0.500 m
  - Underside-hinged trapdoor_flap pivoted at (X=0.041, Z=0.498), swung 0 -> 85 deg downward via position actuator
  - 5-compartment rotary carousel drum (R=0.212 m, turntable top Z=0.026 m, 5 radial dividers at 36,108,180,252,324 deg, H=0.310 m)

Runs 4 real physics rollouts:
  1. pet_bottle_500ml (D=65mm, H=210mm, 28g)
  2. alu_can_330ml    (D=66mm, H=122mm, 15g)
  3. glass_bottle_330ml (D=62mm, H=225mm, 240g)
  4. cardboard_edge_first (110x25x140mm, 45g)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

STAGE3_ROOT = Path(__file__).resolve().parent.parent
OUT_XML = STAGE3_ROOT / "sim" / "smart_bin_drop.xml"
OUT_JSON = STAGE3_ROOT / "reports" / "mujoco_drop_report.json"
OUT_FIG = STAGE3_ROOT / "reports" / "figures" / "fig_mujoco_drop_physics.png"


def build_mjcf(item_geom_xml: str, start_xyz: tuple[float, float, float]) -> str:
    # 5 radial divider walls at 36, 108, 180, 252, 324 deg (center r=0.1145 m, half-length=0.0975 m, half-t=0.002 m, half-h=0.155 m)
    dividers = []
    for i in range(5):
        deg = 36.0 + i * 72.0
        rad = math.radians(deg)
        wx = 0.1145 * math.cos(rad)
        wy = 0.1145 * math.sin(rad)
        dividers.append(
            f'<geom name="div_{i}" type="box" pos="{wx:.4f} {wy:.4f} 0.181" euler="0 0 {deg:.1f}" '
            f'size="0.0975 0.002 0.155" rgba="0.72 0.78 0.74 1"/>'
        )
    # Approximate outer drum wall (R=0.212 m) using 20 box segments for rock-solid collision containment
    outer_segs = []
    n_seg = 20
    seg_half_len = 0.212 * math.tan(math.pi / n_seg)
    for i in range(n_seg):
        deg = i * (360.0 / n_seg)
        rad = math.radians(deg)
        sx = 0.212 * math.cos(rad)
        sy = 0.212 * math.sin(rad)
        outer_segs.append(
            f'<geom name="wall_{i}" type="box" pos="{sx:.4f} {sy:.4f} 0.181" euler="0 0 {deg:.1f}" '
            f'size="0.003 {seg_half_len:.4f} 0.155" rgba="0.18 0.48 0.37 0.45"/>'
        )

    # mid_deck slabs forming the rectangular chute aperture X=0.040..0.190, Y=-0.085..+0.085 at Z=0.500..0.508
    xml = f"""<mujoco model="smart_bin_drop">
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <geom friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" pos="0 0 0" size="1 1 0.1" rgba="0.9 0.9 0.9 1"/>
    <!-- Turntable disc top at Z=0.026 m -->
    <geom name="turntable" type="cylinder" pos="0 0 0.013" size="0.212 0.013" rgba="0.6 0.65 0.62 1"/>
    <!-- Central hub -->
    <geom name="hub" type="cylinder" pos="0 0 0.046" size="0.019 0.020" rgba="0.4 0.45 0.42 1"/>
    {''.join(dividers)}
    {''.join(outer_segs)}

    <!-- Mid-deck chute surround (Z=0.500..0.508) -->
    <geom name="deck_inner" type="box" pos="-0.095 0 0.504" size="0.135 0.230 0.004" rgba="0.35 0.42 0.50 0.7"/>
    <geom name="deck_outer" type="box" pos="0.210 0 0.504" size="0.020 0.230 0.004" rgba="0.35 0.42 0.50 0.7"/>
    <geom name="deck_yp" type="box" pos="0.115 0.1575 0.504" size="0.075 0.0725 0.004" rgba="0.35 0.42 0.50 0.7"/>
    <geom name="deck_yn" type="box" pos="0.115 -0.1575 0.504" size="0.075 0.0725 0.004" rgba="0.35 0.42 0.50 0.7"/>

    <!-- Hinged trapdoor flap pivoted at (0.041, 0, 0.498); +angle rotates +X toward -Z (downward!) -->
    <body name="flap_body" pos="0.041 0 0.498">
      <joint name="flap_hinge" type="hinge" axis="0 1 0" range="0 88" damping="0.15"/>
      <geom name="flap_plate" type="box" pos="0.074 0 0.004" size="0.073 0.083 0.002" mass="0.130" rgba="0.85 0.47 0.02 1"/>
    </body>

    <!-- Falling waste item -->
    <body name="item" pos="{start_xyz[0]:.4f} {start_xyz[1]:.4f} {start_xyz[2]:.4f}">
      <freejoint name="item_free"/>
      {item_geom_xml}
    </body>
  </worldbody>
  <actuator>
    <position name="flap_servo" joint="flap_hinge" kp="30" kv="3.0" ctrlrange="0 1.5359"/>
  </actuator>
</mujoco>
"""
    return xml


def run_item(name: str, geom_xml: str, start_xyz: tuple[float, float, float]) -> dict:
    xml = build_mjcf(geom_xml, start_xyz)
    if name == "pet_bottle_500ml":
        OUT_XML.write_text(xml, encoding="utf-8")

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    item_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "item")
    flap_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "flap_hinge")
    q_flap = model.jnt_qposadr[flap_jid]

    times, xs, zs, flap_degs = [], [], [], []
    drop_hit_time_s = None
    open_start_s = 0.25  # Let item settle on closed flap for 250 ms, then open flap to 85 deg!
    target_rad = math.radians(85.0)

    for step in range(1600):  # 1.60 s total rollout
        t = step * model.opt.timestep
        if t < open_start_s:
            data.ctrl[0] = 0.0
        else:
            frac = min(1.0, (t - open_start_s) / 0.18)
            data.ctrl[0] = target_rad * frac
        mujoco.mj_step(model, data)

        px, py, pz = data.xpos[item_bid]
        if step % 4 == 0:
            times.append(round(t, 4))
            xs.append(round(float(px * 1000.0), 2))
            zs.append(round(float(pz * 1000.0), 2))
            flap_degs.append(round(float(math.degrees(data.qpos[q_flap])), 2))
        if drop_hit_time_s is None and t > open_start_s and pz < 0.16:
            drop_hit_time_s = round(t - open_start_s, 3)

    fx, fy, fz = [float(v) for v in data.xpos[item_bid]]
    r_mm = math.hypot(fx, fy) * 1000.0
    ang_deg = math.degrees(math.atan2(fy, fx))
    landed_in_slot1 = (abs(ang_deg) < 36.0) and (r_mm < 212.0) and (fz < 0.30) and (fz > 0.02)

    return {
        "item": name,
        "final_xyz_mm": [round(fx * 1000.0, 1), round(fy * 1000.0, 1), round(fz * 1000.0, 1)],
        "final_radius_mm": round(r_mm, 1),
        "final_angle_deg": round(ang_deg, 1),
        "flap_to_bin_drop_s": drop_hit_time_s,
        "landed_in_slot1": landed_in_slot1,
        "trace": {"t": times, "x_mm": xs, "z_mm": zs, "flap_deg": flap_degs},
    }


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

    # Items positioned cleanly over Slot 1 chute (X=0.125 m) so opening flap guides them into Slot 1
    scenarios = [
        ("pet_bottle_500ml", '<geom type="cylinder" size="0.0325 0.105" mass="0.028" rgba="0.12 0.56 1.0 0.9"/>', (0.125, 0.0, 0.610)),
        ("alu_can_330ml", '<geom type="cylinder" size="0.033 0.061" mass="0.015" rgba="0.65 0.68 0.72 1"/>', (0.125, 0.0, 0.566)),
        ("glass_bottle_330ml", '<geom type="cylinder" size="0.031 0.1125" mass="0.240" rgba="0.05 0.62 0.41 0.9"/>', (0.125, 0.0, 0.618)),
        ("cardboard_edge_first", '<geom type="box" size="0.055 0.0125 0.070" mass="0.045" rgba="0.72 0.50 0.22 1"/>', (0.125, 0.0, 0.575)),
    ]

    results = [run_item(n, g, p) for n, g, p in scenarios]
    summary = {
        "mujoco_version": mujoco.__version__,
        "timestep_s": 0.001,
        "gravity_m_s2": -9.81,
        "all_items_landed_in_target_slot": all(r["landed_in_slot1"] for r in results),
        "scenarios": [{k: v for k, v in r.items() if k != "trace"} for r in results],
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 300-DPI 2-panel physics trajectory figure
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)
    fig.patch.set_facecolor("#f8faf8")
    colors = ["#2563eb", "#475569", "#059669", "#b45309"]

    ax = axes[0]
    for r, c in zip(results, colors):
        ax.plot(r["trace"]["t"], r["trace"]["z_mm"], color=c, lw=2.0, label=f"{r['item']} ({r['final_angle_deg']:.1f}°)")
    ax.axhline(500, color="#334155", ls="--", lw=1.2, label="Mid-Deck Chute (500 mm)")
    ax.axhline(336, color="#dc2626", ls=":", lw=1.4, label="Divider Top (336 mm)")
    ax.axhline(26, color="#16362e", ls="-", lw=1.4, label="Turntable Floor (26 mm)")
    ax.axvline(0.25, color="#d97706", ls="-.", lw=1.0, label="Flap Opens (0.25 s)")
    ax.set_xlabel("Simulation Time (s)")
    ax.set_ylabel("Item COM Height Z (mm)")
    ax.set_title("1. Real MuJoCo Drop Trajectories (Z vs Time)", fontweight="bold", color="#16362e")
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(True, alpha=0.25)

    ax = axes[1]
    # Top-down Slot 1 sector (±36 deg)
    th = np.linspace(math.radians(-36), math.radians(36), 100)
    ax.plot(212 * np.cos(th), 212 * np.sin(th), color="#16362e", lw=2.0, label="Drum Rim (R=212 mm)")
    for d in (-36, 36):
        rad = math.radians(d)
        ax.plot([0, 212 * math.cos(rad)], [0, 212 * math.sin(rad)], color="#dc2626", lw=1.8, ls="--")
    for r, c in zip(results, colors):
        fx, fy, _ = r["final_xyz_mm"]
        ax.scatter([fx], [fy], s=140, color=c, edgecolor="white", lw=1.5, zorder=5, label=f"{r['item']} (R={r['final_radius_mm']:.0f}mm)")
    ax.set_aspect("equal")
    ax.set_xlim(-10, 235)
    ax.set_ylim(-155, 155)
    ax.set_xlabel("X Radial (mm)")
    ax.set_ylabel("Y Tangential (mm)")
    ax.set_title("2. Final Resting Positions Inside Slot 1 (±36° Sector)", fontweight="bold", color="#16362e")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(True, alpha=0.25)

    plt.suptitle(f"MuJoCo {mujoco.__version__} — Smart Waste Bin 3D Drop-Chute Rigid-Body Physics", fontsize=13, fontweight="bold", color="#16362e")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
