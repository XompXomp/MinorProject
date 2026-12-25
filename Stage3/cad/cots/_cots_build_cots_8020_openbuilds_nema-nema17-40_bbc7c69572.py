import json
import math
import os
from build123d import (
    Align,
    Axis,
    Box,
    BuildPart,
    Compound,
    Cylinder,
    HexLocations,
    Locations,
    Mode,
    Part,
    Plane,
    Pos,
    RegularPolygon,
    Sphere,
    chamfer,
    export_step,
    export_stl,
    extrude,
    import_step,
)

spec_path = '/Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/cots/cots_8020_openbuilds_nema-nema17-40_spec_input_bbc7c69572.json'
step_path = '/Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/cots/cots_8020_openbuilds_nema-nema17-40.step'
stl_path = '/Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/cots/cots_8020_openbuilds_nema-nema17-40.stl'
brep_json_path = '/Users/Meghraj/Desktop/uniprojects/minorproject/Stage3/cad/cots/cots_8020_openbuilds_nema-nema17-40_brep_meta_bbc7c69572.json'

with open(spec_path, "r", encoding="utf-8") as fh:
  spec = json.load(fh)

def _build_jedec_ecad_shape(spec_dict):
  jp = dict(spec_dict.get("jedec_package") or {})
  fam = str(jp.get("package_family") or "GENERIC_IC").upper()
  pin_count = max(2, int(jp.get("pin_count") or 8))
  pitch = max(0.2, float(jp.get("pad_pitch_mm") or 1.27))
  bl = max(0.4, float(jp.get("body_l_mm") or 4.9))
  bw = max(0.25, float(jp.get("body_w_mm") or 3.9))
  bh = max(0.2, float(jp.get("body_h_mm") or 1.5))
  align_min_z = (Align.CENTER, Align.CENTER, Align.MIN)
  solids = []

  def _molded_ic_body(bx, by, bz, z0):
    with BuildPart() as bp_body:
      with Locations((0.0, 0.0, z0)):
        Box(bx, by, bz, align=align_min_z)
      r_mark = max(0.08, min(bx, by) * 0.07)
      with Locations((-bx * 0.34, by * 0.34, z0 + bz - 0.06)):
        Cylinder(radius=r_mark, height=0.12, align=align_min_z, mode=Mode.SUBTRACT)
    try:
      vert_edges = bp_body.part.edges().filter_by(Axis.Z)
      pin1_edge = min(vert_edges, key=lambda e: e.center().X - e.center().Y)
      ch_d = min(0.25, min(bx, by) * 0.08)
      if ch_d >= 0.04:
        return chamfer(pin1_edge, length=ch_d)
    except Exception:
      pass
    return bp_body.part

  def _gull_wing_along_y(x_pos, y_sign, body_half_y, span_half_y, lw, z_exit):
    lt = min(0.18, max(0.08, bh * 0.14))
    foot_l = max(0.32, (span_half_y - body_half_y) * 0.55)
    leg_y = body_half_y + max(0.10, (span_half_y - body_half_y - foot_l) * 0.5)
    sh_len = abs(leg_y - body_half_y) + lt + 0.06
    sh_yc = y_sign * (body_half_y + (abs(leg_y - body_half_y)) * 0.5)
    ft_yc = y_sign * (span_half_y - foot_l * 0.5)
    return [
        Pos(x_pos, sh_yc, z_exit) * Box(lw, sh_len, lt, align=align_min_z),
        Pos(x_pos, y_sign * leg_y, 0.0) * Box(lw, lt, z_exit + lt, align=align_min_z),
        Pos(x_pos, ft_yc, 0.0) * Box(lw, foot_l, lt, align=align_min_z),
    ]

  def _gull_wing_along_x(y_pos, x_sign, body_half_x, span_half_x, lw, z_exit):
    lt = min(0.18, max(0.08, bh * 0.14))
    foot_l = max(0.32, (span_half_x - body_half_x) * 0.55)
    leg_x = body_half_x + max(0.10, (span_half_x - body_half_x - foot_l) * 0.5)
    sh_len = abs(leg_x - body_half_x) + lt + 0.06
    sh_xc = x_sign * (body_half_x + (abs(leg_x - body_half_x)) * 0.5)
    ft_xc = x_sign * (span_half_x - foot_l * 0.5)
    return [
        Pos(sh_xc, y_pos, z_exit) * Box(sh_len, lw, lt, align=align_min_z),
        Pos(x_sign * leg_x, y_pos, 0.0) * Box(lt, lw, z_exit + lt, align=align_min_z),
        Pos(ft_xc, y_pos, 0.0) * Box(foot_l, lw, lt, align=align_min_z),
    ]

  if fam == "CHIP_PASSIVE":
    ec = min(bl * 0.35, max(0.12, float(jp.get("endcap_len_mm") or bl * 0.22)))
    core_l = max(0.1, bl - 2.0 * ec * 0.85)
    solids.append(Pos(0.0, 0.0, 0.02) * Box(core_l, bw * 0.94, max(0.15, bh - 0.04), align=align_min_z))
    solids.append(Pos(-(bl - ec) * 0.5, 0.0, 0.0) * Box(ec, bw, bh, align=align_min_z))
    solids.append(Pos((bl - ec) * 0.5, 0.0, 0.0) * Box(ec, bw, bh, align=align_min_z))
  elif fam == "SMD_INDUCTOR":
    pad_l = min(bl * 0.35, max(0.6, float(jp.get("pad_len_mm") or bl * 0.25)))
    pad_w = min(bw * 0.92, max(0.8, float(jp.get("pad_width_mm") or bw * 0.8)))
    with BuildPart() as bp_ind:
      with Locations((0.0, 0.0, 0.06)):
        Box(bl, bw, max(0.4, bh - 0.06), align=align_min_z)
    try:
      ch_i = min(0.35, min(bl, bw) * 0.08)
      shield_part = chamfer(bp_ind.part.edges().filter_by(Axis.Z), length=ch_i)
    except Exception:
      shield_part = bp_ind.part
    solids.append(shield_part)
    solids.append(Pos(-(bl - pad_l) * 0.5, 0.0, 0.0) * Box(pad_l, pad_w, 0.14, align=align_min_z))
    solids.append(Pos((bl - pad_l) * 0.5, 0.0, 0.0) * Box(pad_l, pad_w, 0.14, align=align_min_z))
  elif fam == "BGA":
    grid_n = max(2, int(jp.get("grid_n") or math.ceil(math.sqrt(pin_count))))
    ball_d = max(0.16, float(jp.get("ball_diam_mm") or min(pitch * 0.55, 0.45)))
    ball_r = ball_d * 0.5
    z_sub = ball_d * 0.82
    solids.append(_molded_ic_body(bl, bw, max(0.25, bh - z_sub * 0.5), z_sub))
    placed = 0
    for r in range(grid_n):
      for c in range(grid_n):
        if placed >= pin_count:
          break
        bx_c = (c - (grid_n - 1) * 0.5) * pitch
        by_c = (r - (grid_n - 1) * 0.5) * pitch
        solids.append(Pos(bx_c, by_c, ball_r) * Sphere(radius=ball_r))
        placed += 1
  elif fam in ("QFN", "DFN"):
    sides = int(jp.get("sides") or (2 if fam == "DFN" else 4))
    pps = max(1, pin_count // sides)
    plen = max(0.25, float(jp.get("pad_len_mm") or 0.45))
    pwid = max(0.15, float(jp.get("pad_width_mm") or min(0.28, pitch * 0.52)))
    pad_t = 0.05
    # Place molded body flush above the pad thickness (`z0 = pad_t`) so
    # perimeter and exposed thermal pads never Z-intersect the package body.
    solids.append(_molded_ic_body(bl, bw, max(0.25, bh - pad_t), pad_t))
    ep = jp.get("exposed_thermal_pad_mm") or [bl * 0.52, bw * 0.52]
    ep_l_clamped = max(0.2, min(float(ep[0]), bl - 2.0 * plen - 0.25))
    ep_w_clamped = max(0.2, min(float(ep[1]), bw - 2.0 * plen - 0.25))
    solids.append(Pos(0.0, 0.0, 0.0) * Box(ep_l_clamped, ep_w_clamped, pad_t, align=align_min_z))
    for i in range(pps):
      off = (i - (pps - 1) * 0.5) * pitch
      solids.append(Pos(off, -(bw - plen) * 0.5, 0.0) * Box(pwid, plen, pad_t, align=align_min_z))
      solids.append(Pos(off, (bw - plen) * 0.5, 0.0) * Box(pwid, plen, pad_t, align=align_min_z))
      if sides == 4:
        solids.append(Pos(-(bl - plen) * 0.5, off, 0.0) * Box(plen, pwid, pad_t, align=align_min_z))
        solids.append(Pos((bl - plen) * 0.5, off, 0.0) * Box(plen, pwid, pad_t, align=align_min_z))
  elif fam == "SOT-223":
    standoff = 0.08
    solids.append(_molded_ic_body(bl, bw, bh - standoff, standoff))
    span_hy = float(jp.get("span_y_mm") or 7.0) * 0.5
    z_ex = standoff + (bh - standoff) * 0.42
    for i in range(3):
      solids.extend(_gull_wing_along_y((i - 1) * pitch, -1.0, bw * 0.5, span_hy, 0.72, z_ex))
    solids.extend(_gull_wing_along_y(0.0, 1.0, bw * 0.5, span_hy, 3.0, z_ex))
  elif fam == "SOT-23":
    standoff = 0.08
    solids.append(_molded_ic_body(bl, bw, bh - standoff, standoff))
    span_hy = float(jp.get("span_y_mm") or 2.8) * 0.5
    z_ex = standoff + (bh - standoff) * 0.45
    lw = 0.38
    if pin_count == 3:
      solids.extend(_gull_wing_along_y(-pitch, -1.0, bw * 0.5, span_hy, lw, z_ex))
      solids.extend(_gull_wing_along_y(pitch, -1.0, bw * 0.5, span_hy, lw, z_ex))
      solids.extend(_gull_wing_along_y(0.0, 1.0, bw * 0.5, span_hy, lw, z_ex))
    elif pin_count == 5:
      for i in range(3):
        solids.extend(_gull_wing_along_y((i - 1) * pitch, -1.0, bw * 0.5, span_hy, lw, z_ex))
      solids.extend(_gull_wing_along_y(-pitch, 1.0, bw * 0.5, span_hy, lw, z_ex))
      solids.extend(_gull_wing_along_y(pitch, 1.0, bw * 0.5, span_hy, lw, z_ex))
    else:
      for i in range(3):
        solids.extend(_gull_wing_along_y((i - 1) * pitch, -1.0, bw * 0.5, span_hy, lw, z_ex))
        solids.extend(_gull_wing_along_y((i - 1) * pitch, 1.0, bw * 0.5, span_hy, lw, z_ex))
  else:
    sides = int(jp.get("sides") or (4 if fam in ("LQFP", "TQFP", "QFP") else 2))
    pps = max(1, pin_count // sides)
    lw = max(0.16, float(jp.get("lead_width_mm") or min(0.4, pitch * 0.45)))
    standoff = 0.12
    body_net_h = max(0.4, bh - standoff)
    solids.append(_molded_ic_body(bl, bw, body_net_h, standoff))
    z_ex = standoff + body_net_h * 0.45
    span_hx = float(jp.get("span_x_mm") or (bl + 2.0)) * 0.5
    span_hy = float(jp.get("span_y_mm") or (bw + 2.0)) * 0.5
    for i in range(pps):
      off = (i - (pps - 1) * 0.5) * pitch
      solids.extend(_gull_wing_along_y(off, -1.0, bw * 0.5, span_hy, lw, z_ex))
      solids.extend(_gull_wing_along_y(off, 1.0, bw * 0.5, span_hy, lw, z_ex))
      if sides == 4:
        solids.extend(_gull_wing_along_x(off, -1.0, bl * 0.5, span_hx, lw, z_ex))
        solids.extend(_gull_wing_along_x(off, 1.0, bl * 0.5, span_hx, lw, z_ex))

  return Compound(children=solids)

shape = None
if os.path.isfile(step_path) and os.path.getsize(step_path) > 128:
  try:
    shape = import_step(step_path)
  except Exception:
    shape = None

def _fuse_fastener_solids(shp):
  try:
    f_solids = list(shp.solids())
  except Exception:
    return shp
  if len(f_solids) <= 1:
    return shp
  fused = f_solids[0]
  for s_part in f_solids[1:]:
    try:
      cand = fused.fuse(s_part) if hasattr(fused, "fuse") else (fused + s_part)
      if cand is None or len(cand.solids()) < 1:
        return shp
      fused = cand
    except Exception:
      return shp
  try:
    if fused is not None and len(fused.solids()) == 1:
      return fused
  except Exception:
    pass
  return shp

def _strip_degenerate_stl_faces(stl_file):
  try:
    import trimesh as _tm
    if not os.path.isfile(stl_file) or os.path.getsize(stl_file) <= 84:
      return
    _m = _tm.load_mesh(stl_file, process=False)
    if not getattr(_m, "is_watertight", True):
      _nondeg = _m.nondegenerate_faces()
      if hasattr(_nondeg, "all") and not _nondeg.all() and _nondeg.any():
        _m.update_faces(_nondeg)
        _m.remove_unreferenced_vertices()
        _m.export(stl_file)
  except Exception:
    pass

def _build_parametric_iso15_bearing(spec_dict):
  d_id = max(2.0, float(spec_dict.get("id_mm", 8.0)))
  d_od = max(d_id + 4.0, float(spec_dict.get("od_mm", 22.0)))
  b_w = max(2.0, float(spec_dict.get("width_mm", 7.0)))
  radial_h = 0.5 * (d_od - d_id)
  ring_t = max(0.8, radial_h * 0.28)
  ir_od = d_id + 2.0 * ring_t
  or_id = d_od - 2.0 * ring_t
  pitch_r = 0.25 * (d_id + d_od)
  ball_r = max(0.5, min(0.32 * radial_h, 0.36 * b_w))
  ch_len = min(0.6, max(0.15, radial_h * 0.06, b_w * 0.05))
  align_c = (Align.CENTER, Align.CENTER, Align.CENTER)
  brg_solids = []

  with BuildPart() as bp_ir:
    Cylinder(radius=ir_od * 0.5, height=b_w, align=align_c)
    Cylinder(radius=d_id * 0.5, height=b_w + 1.0, align=align_c, mode=Mode.SUBTRACT)
    try:
      chamfer(bp_ir.edges(), length=ch_len)
    except Exception:
      pass
  brg_solids.append(bp_ir.part)

  with BuildPart() as bp_or:
    Cylinder(radius=d_od * 0.5, height=b_w, align=align_c)
    Cylinder(radius=or_id * 0.5, height=b_w + 1.0, align=align_c, mode=Mode.SUBTRACT)
    try:
      chamfer(bp_or.edges(), length=ch_len)
    except Exception:
      pass
  brg_solids.append(bp_or.part)

  n_balls = max(6, min(16, int(math.pi * pitch_r / max(ball_r * 1.45, 0.5))))
  for bi in range(n_balls):
    ang = 2.0 * math.pi * bi / n_balls
    bx = pitch_r * math.cos(ang)
    by = pitch_r * math.sin(ang)
    with BuildPart() as bp_ball:
      with Locations((bx, by, 0.0)):
        Sphere(radius=ball_r)
    brg_solids.append(bp_ball.part)

  seal_t_str = str(spec_dict.get("seal_type") or "open").upper()
  if seal_t_str in ("2RS", "ZZ", "RS", "2Z", "SEALED", "SHIELDED"):
    seal_thk = max(0.3, min(1.0, b_w * 0.08))
    seal_r_in = ir_od * 0.5 + 0.1
    seal_r_out = or_id * 0.5 - 0.05
    if seal_r_out > seal_r_in + 0.2:
      z_off = max(0.0, b_w * 0.5 - seal_thk * 0.65)
      for sgn in (-1.0, 1.0):
        with BuildPart() as bp_seal:
          with Locations((0.0, 0.0, sgn * z_off)):
            Cylinder(radius=seal_r_out, height=seal_thk, align=align_c)
            Cylinder(radius=seal_r_in, height=seal_thk + 0.5, align=align_c, mode=Mode.SUBTRACT)
        brg_solids.append(bp_seal.part)

  return Compound(children=brg_solids)

def _build_parametric_tslot_extrusion(rail_size_str, length_val):
  dims = [float(v) for v in str(rail_size_str).lower().split("x") if v.strip()]
  w_mm = dims[0] if len(dims) >= 1 else 20.0
  h_mm = dims[1] if len(dims) >= 2 else w_mm
  l_mm = max(20.0, float(length_val))
  mod_mm = min(w_mm, h_mm)
  nx = max(1, int(round(w_mm / mod_mm)))
  ny = max(1, int(round(h_mm / mod_mm)))
  slot_w = max(3.0, min(10.0, mod_mm * 0.26))
  slot_d = max(3.0, min(12.0, mod_mm * 0.30))
  cav_w = slot_w * 1.8
  cav_d = slot_d * 0.55
  bore_r = max(1.6, mod_mm * 0.11)
  align_min_z = (Align.CENTER, Align.CENTER, Align.MIN)

  with BuildPart() as bp_ext:
    Box(w_mm, h_mm, l_mm, align=align_min_z)
    for ix in range(nx):
      cx = (ix - (nx - 1) * 0.5) * mod_mm
      for iy in range(ny):
        cy = (iy - (ny - 1) * 0.5) * mod_mm
        with Locations((cx, cy, 0.0)):
          Cylinder(radius=bore_r, height=l_mm + 1.0, align=align_min_z, mode=Mode.SUBTRACT)
      for sgn in (-1.0, 1.0):
        edge_y = sgn * (h_mm * 0.5)
        with Locations((cx, edge_y - sgn * (slot_d * 0.5), 0.0)):
          Box(slot_w, slot_d + 0.4, l_mm + 1.0, align=align_min_z, mode=Mode.SUBTRACT)
        with Locations((cx, edge_y - sgn * (slot_d - cav_d * 0.5), 0.0)):
          Box(cav_w, cav_d, l_mm + 1.0, align=align_min_z, mode=Mode.SUBTRACT)
    for iy in range(ny):
      cy = (iy - (ny - 1) * 0.5) * mod_mm
      for sgn in (-1.0, 1.0):
        edge_x = sgn * (w_mm * 0.5)
        with Locations((edge_x - sgn * (slot_d * 0.5), cy, 0.0)):
          Box(slot_d + 0.4, slot_w, l_mm + 1.0, align=align_min_z, mode=Mode.SUBTRACT)
        with Locations((edge_x - sgn * (slot_d - cav_d * 0.5), cy, 0.0)):
          Box(cav_d, cav_w, l_mm + 1.0, align=align_min_z, mode=Mode.SUBTRACT)
  return bp_ext.part

def _build_parametric_screw_fallback(spec_dict):
  d_maj = max(1.6, float(spec_dict.get("major_diam_mm", 3.0)))
  ln = max(4.0, float(spec_dict.get("length_mm", 10.0)))
  st = str(spec_dict.get("head_style", "shcs")).lower()
  align_min_z = (Align.CENTER, Align.CENTER, Align.MIN)
  with BuildPart() as bp_sc:
    with Locations((0.0, 0.0, -ln)):
      Cylinder(radius=d_maj * 0.5, height=ln, align=align_min_z)
    if st == "hex":
      af = float(spec_dict.get("hex_head_af_mm", d_maj * 1.5))
      hh = float(spec_dict.get("hex_head_h_mm", d_maj * 0.65))
      with Locations((0.0, 0.0, 0.0)):
        RegularPolygon(radius=af / math.sqrt(3.0), side_count=6)
      extrude(amount=hh)
    else:
      hd = float(spec_dict.get("head_dia_mm", d_maj * 1.6))
      hh = float(spec_dict.get("head_h_mm", d_maj))
      with Locations((0.0, 0.0, 0.0)):
        Cylinder(radius=hd * 0.5, height=hh, align=align_min_z)
  return bp_sc.part

if shape is None and os.path.isfile(stl_path) and os.path.getsize(stl_path) > 84:
  meta = {"cad_format": "stl_mesh_only"}
  with open(brep_json_path, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
elif shape is None:
  kind = spec.get("kind", "")
  if kind == "maker_cots":
    mc_ns = {}
    exec(compile(str(spec.get("maker_cots_script") or ""), "<maker_cots>", "exec"), mc_ns, mc_ns)
    shape = mc_ns.get("part")
  elif kind == "screw":
    sz = spec.get("bd_size", "M3-0.5")
    ln = float(spec.get("length_mm", 10.0))
    st = spec.get("head_style", "shcs")
    use_simple = True
    if spec.get("threaded") is True or spec.get("simple") is False:
      use_simple = False
    try:
      from bd_warehouse import fastener as _bd_fast
      if st == "bhcs":
        shape = _bd_fast.ButtonHeadScrew(size=sz, length=ln, fastener_type="iso7380", simple=use_simple)
      elif st == "fhcs":
        shape = _bd_fast.CounterSunkScrew(size=sz, length=ln, fastener_type="iso10642", simple=use_simple)
      elif st == "hex" and hasattr(_bd_fast, "HexHeadScrew"):
        shape = _bd_fast.HexHeadScrew(size=sz, length=ln, fastener_type="iso4017", simple=use_simple)
      elif st == "hex":
        shape = _build_parametric_screw_fallback(spec)
      else:
        shape = _bd_fast.SocketHeadCapScrew(size=sz, length=ln, fastener_type="iso4762", simple=use_simple)
    except Exception:
      shape = _build_parametric_screw_fallback(spec)
    shape = _fuse_fastener_solids(shape)
  elif kind == "heat_set_insert":
    try:
      from bd_warehouse.fastener import HeatSetNut
      shape = HeatSetNut(size=spec.get("bd_size", "M3-0.5-Standard"))
    except Exception:
      ins_l = float((spec.get("specs") or {}).get("installed_length_mm") or 4.7)
      ins_od = float((spec.get("mating_specs") or {}).get("mounting_hole_diameter_mm") or 4.0) + 0.6
      with BuildPart() as bp_ins:
        Cylinder(radius=ins_od * 0.5, height=ins_l, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=ins_od * 0.28, height=ins_l + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
      shape = bp_ins.part
    shape = _fuse_fastener_solids(shape)
  elif kind == "hex_standoff":
    af = float(spec.get("across_flats_mm", 5.5))
    ln = float(spec.get("length_mm", 10.0))
    bore_r = float(spec.get("bore_diam_mm", 2.5)) * 0.5
    circum_r = af / math.sqrt(3.0)
    with BuildPart() as bp:
      with Locations((0, 0, 0)):
        RegularPolygon(radius=circum_r, side_count=6)
      extrude(amount=ln)
      Cylinder(radius=bore_r, height=ln + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    shape = bp.part
  elif kind == "retaining_ring":
    from bd_warehouse import retaining_ring as bd_rr
    r_cls_name = spec.get("ring_class", "InternalSnapRing")
    r_cls = getattr(bd_rr, r_cls_name, bd_rr.InternalSnapRing)
    avail_sizes = list(r_cls.sizes())
    req_sz = str(spec.get("bd_size", "22"))
    if req_sz not in avail_sizes and avail_sizes:
      try:
        req_num = float(req_sz)
        req_sz = min(avail_sizes, key=lambda s: abs(float(s) - req_num))
      except Exception:
        req_sz = avail_sizes[0]
    shape = r_cls(size=req_sz)
  elif kind == "ball_bearing":
    req_sz = str(spec.get("bd_size", "M8-22-7"))
    b_cls_name = spec.get("bearing_class", "SingleRowDeepGrooveBallBearing")
    used_bd_warehouse = False
    try:
      from bd_warehouse import bearing as bd_brg
      b_cls = getattr(bd_brg, b_cls_name, bd_brg.SingleRowDeepGrooveBallBearing)
      avail_sizes = list(b_cls.sizes("SKT"))
      if req_sz in avail_sizes:
        shape = b_cls(size=req_sz, bearing_type="SKT")
        used_bd_warehouse = True
    except Exception:
      used_bd_warehouse = False
    if not used_bd_warehouse:
      shape = _build_parametric_iso15_bearing(spec)
  elif kind == "gear":
    from bd_warehouse.gear import BevelGear, HelicalGear, SpurGear
    m = float(spec.get("module", 1.0))
    z = int(spec.get("tooth_count", 20))
    th = float(spec.get("thickness_mm", 6.0))
    sub = spec.get("gear_subtype", "spur")
    if sub == "helical":
      shape = HelicalGear(module=m, tooth_count=z, pressure_angle=20.0, helix_angle=15.0, thickness=th)
    elif sub == "bevel":
      shape = BevelGear(module=m, tooth_count=z, mate_tooth_count=z, face_width=th, pressure_angle=20.0)
    else:
      shape = SpurGear(module=m, tooth_count=z, pressure_angle=20.0, thickness=th, root_fillet=0.15 * m)
  elif kind == "stepper_motor":
    from bd_warehouse.open_builds import StepperMotor
    shape = StepperMotor(motor_type=spec.get("motor_type", "Nema17"), motor_length=float(spec.get("motor_length", 40.0)))
  elif kind == "extrusion":
    r_sz = str(spec.get("rail_size", "20x20"))
    ext_l = float(spec.get("length_mm", 120.0))
    used_vslot = False
    if r_sz in ("20x20", "20x40", "20x60", "20x80", "40x40"):
      try:
        from bd_warehouse.open_builds import VSlotLinearRail
        shape = VSlotLinearRail(rail_size=r_sz, length=ext_l)
        used_vslot = True
      except Exception:
        used_vslot = False
    if not used_vslot:
      shape = _build_parametric_tslot_extrusion(r_sz, ext_l)
  elif kind == "thorlabs_post":
    od_r = float(spec.get("post_diameter_mm", 12.7)) * 0.5
    ln = float(spec.get("post_length_mm", 50.8))
    with BuildPart() as bp:
      Cylinder(radius=od_r, height=ln, align=(Align.CENTER, Align.CENTER, Align.MIN))
      with Locations((0, 0, ln)):
        Cylinder(radius=2.08, height=6.35, align=(Align.CENTER, Align.CENTER, Align.MIN))
      with Locations((0, 0, 0)):
        Cylinder(radius=2.65, height=9.5, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
    shape = bp.part
  elif kind == "o_ring":
    from bd_warehouse.o_rings import ORing
    shape = ORing(size=spec.get("bd_size", "012"), o_ring_type="iso3601")
  elif kind == "hex_nut":
    try:
      from bd_warehouse.fastener import HexNut
      shape = HexNut(size=spec.get("bd_size", "M3-0.5"), fastener_type="iso4032")
    except Exception:
      af = float(spec.get("nut_af_mm", 5.5))
      nh = float(spec.get("nut_h_mm", 2.4))
      d_maj = float(spec.get("major_diam_mm", 3.0))
      with BuildPart() as bp_nut:
        RegularPolygon(radius=af / math.sqrt(3.0), side_count=6)
        extrude(amount=nh)
        Cylinder(radius=d_maj * 0.45, height=nh + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
      shape = bp_nut.part
    shape = _fuse_fastener_solids(shape)
  elif kind == "washer":
    try:
      from bd_warehouse.fastener import PlainWasher
      shape = PlainWasher(size=spec.get("bd_size", "M3"), fastener_type="iso7089")
    except Exception:
      w_od = float(spec.get("washer_od_mm", 7.0))
      w_id = float(spec.get("inner_diam_mm", 3.2))
      w_t = float(spec.get("washer_t_mm", 0.5))
      with BuildPart() as bp_w:
        Cylinder(radius=w_od * 0.5, height=w_t, align=(Align.CENTER, Align.CENTER, Align.MIN))
        Cylinder(radius=w_id * 0.5, height=w_t + 1.0, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.SUBTRACT)
      shape = bp_w.part
  elif kind == "ecad_component" or kind:
    shape = _build_jedec_ecad_shape(spec)
  else:
    raise RuntimeError(f"Unsupported parametric COTS kind: {kind!r}")
  export_step(shape, step_path)

if shape is not None:
  stl_written = False
  try:
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer
    occ_raw = getattr(shape, "wrapped", None)
    if occ_raw is not None:
      try:
        BRepMesh_IncrementalMesh(occ_raw, 0.04, False, 0.1, True)
      except TypeError:
        BRepMesh_IncrementalMesh(occ_raw, 0.04, False, 0.1)
      stl_writer = StlAPI_Writer()
      if hasattr(stl_writer, "ASCIIMode"):
        stl_writer.ASCIIMode = False
      stl_writer.Write(occ_raw, stl_path)
      stl_written = os.path.isfile(stl_path) and os.path.getsize(stl_path) > 84
  except Exception:
    stl_written = False
  if not stl_written:
    export_stl(shape, stl_path)
  _strip_degenerate_stl_faces(stl_path)
  bb = shape.bounding_box()
  meta = {
      "volume_mm3": round(float(shape.volume), 4),
      "area_mm2": round(float(shape.area), 4),
      "bbox_min_mm": [round(float(bb.min.X), 4), round(float(bb.min.Y), 4), round(float(bb.min.Z), 4)],
      "bbox_max_mm": [round(float(bb.max.X), 4), round(float(bb.max.Y), 4), round(float(bb.max.Z), 4)],
      "bbox_mm": [round(float(bb.size.X), 4), round(float(bb.size.Y), 4), round(float(bb.size.Z), 4)],
      "bbox_size_mm": [round(float(bb.size.X), 4), round(float(bb.size.Y), 4), round(float(bb.size.Z), 4)],
      "solid_count": len(shape.solids()),
      "face_count": len(shape.faces()),
      "edge_count": len(shape.edges()),
      "vertex_count": len(shape.vertices()),
  }
  with open(brep_json_path, "w", encoding="utf-8") as fh:
    json.dump(meta, fh, indent=2)
