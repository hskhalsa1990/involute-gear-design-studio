"""
CAD Export Module (v5.0) — AutoCAD DXF (2D) & 3D-Printable Binary STL (3D)
Zero external CAD dependencies required.
  - export_gear_dxf(): Writes valid ASCII R12 DXF with GEAR_PROFILE polyline, BORE, PITCH_CIRCLE, BASE_CIRCLE
  - export_gear_stl(): Writes watertight binary STL mesh of extruded involute spur gear with central bore
  - export_helical_gear_stl(): Writes watertight binary STL mesh of twisted helical involute gear
"""

import os
import struct
import argparse
import numpy as np

from gear_model import SpurGearParameters
from engineering_suite import din6885_key, shaft_key_bearing_calculator


def bore_profile(gear: SpurGearParameters, n_pts: int, torque_nm: float = 15.0, shaft_d_mm: float = None):
    """
    Angles and bore radius for a shaft bore with a hub keyway (keyway centred on +X).
    The shaft size comes from the shaft calculator unless shaft_d_mm is given.
    Corner angles are added so the keyway stays sharp.
    """
    if shaft_d_mm is None:
        shaft_d_mm = shaft_key_bearing_calculator(gear, torque_nm=torque_nm)["Recommended Shaft Dia [mm]"]
    width, _, t2 = din6885_key(shaft_d_mm)
    rs, half, top = shaft_d_mm / 2.0, width / 2.0, shaft_d_mm / 2.0 + t2
    wall = gear.root_radius - np.hypot(top, half)
    if wall < 0.5 * gear.module:
        raise ValueError(f"Gear too small for a {shaft_d_mm} mm shaft with keyway: increase teeth or module")
    mouth = np.arcsin(half / rs)
    corner = np.arctan2(half, top)
    corners = np.mod([mouth, corner, -corner, -mouth], 2.0 * np.pi)
    theta = np.unique(np.concatenate([np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False), corners]))
    cos, sin = np.cos(theta), np.abs(np.sin(theta))
    with np.errstate(divide="ignore"):
        slot = np.minimum(np.where(cos > 0, top / np.abs(cos), 0.0), half / sin)
    return theta, np.maximum(rs, slot)


def export_gear_dxf(gear: SpurGearParameters, filepath: str, n_pts: int = 720, torque_nm: float = 15.0) -> str:
    """Export exact involute spur gear profile to ASCII AutoCAD DXF (R12 / AC1009)."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    r = gear.generate_ground_truth_profile(theta)
    xs = r * np.cos(theta)
    ys = r * np.sin(theta)

    lines = [
        "0", "SECTION",
        "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "9", "$INSUNITS", "70", "4",  # Millimeters
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "TABLES",
        "0", "TABLE", "2", "LAYER", "70", "4",
        "0", "LAYER", "2", "GEAR_PROFILE", "70", "0", "62", "5", "6", "CONTINUOUS",
        "0", "LAYER", "2", "BORE", "70", "0", "62", "7", "6", "CONTINUOUS",
        "0", "LAYER", "2", "PITCH_CIRCLE", "70", "0", "62", "2", "6", "CONTINUOUS",
        "0", "LAYER", "2", "BASE_CIRCLE", "70", "0", "62", "6", "6", "CONTINUOUS",
        "0", "ENDTAB",
        "0", "ENDSEC",
        "0", "SECTION",
        "2", "ENTITIES",
        # Closed 2D POLYLINE for involute gear profile
        "0", "POLYLINE",
        "8", "GEAR_PROFILE",
        "66", "1",
        "70", "1",  # Closed polyline flag
    ]

    for x, y in zip(xs, ys):
        lines.extend([
            "0", "VERTEX",
            "8", "GEAR_PROFILE",
            "10", f"{x:.6f}",
            "20", f"{y:.6f}",
            "30", "0.0",
        ])
    lines.extend(["0", "SEQEND", "8", "GEAR_PROFILE"])

    # Reference circles (Bore, Pitch, Base)
    for layer, radius in [
        ("PITCH_CIRCLE", gear.pitch_radius),
        ("BASE_CIRCLE", gear.base_radius),
    ]:
        lines.extend([
            "0", "CIRCLE",
            "8", layer,
            "10", "0.0",
            "20", "0.0",
            "30", "0.0",
            "40", f"{radius:.6f}",
        ])

    # Bore with keyway as a closed polyline
    th_b, r_b = bore_profile(gear, n_pts, torque_nm)
    lines.extend(["0", "POLYLINE", "8", "BORE", "66", "1", "70", "1"])
    for x, y in zip(r_b * np.cos(th_b), r_b * np.sin(th_b)):
        lines.extend(["0", "VERTEX", "8", "BORE", "10", f"{x:.6f}", "20", f"{y:.6f}", "30", "0.0"])
    lines.extend(["0", "SEQEND", "8", "BORE"])

    lines.extend(["0", "ENDSEC", "0", "EOF"])

    with open(filepath, "w", encoding="ascii") as f:
        f.write("\n".join(lines) + "\n")
    return filepath


def _write_binary_stl(filepath: str, triangles: list, header_text: str = "SpurGear-DL-360-Kinematics STL"):
    """Write a list of (v1, v2, v3) 3D triangles into a valid binary STL file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    header = header_text.encode("ascii")[:80].ljust(80, b"\x00")
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(triangles)))
        for v1, v2, v3 in triangles:
            p1, p2, p3 = np.asarray(v1, dtype=np.float32), np.asarray(v2, dtype=np.float32), np.asarray(v3, dtype=np.float32)
            n = np.cross(p2 - p1, p3 - p1)
            norm = np.linalg.norm(n)
            if norm > 1e-12:
                n = n / norm
            else:
                n = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            f.write(struct.pack("<12fH", n[0], n[1], n[2], p1[0], p1[1], p1[2], p2[0], p2[1], p2[2], p3[0], p3[1], p3[2], 0))


def export_gear_stl(gear: SpurGearParameters, filepath: str, n_pts: int = 360, torque_nm: float = 15.0) -> str:
    """Export watertight 3D-printable binary STL of an extruded involute spur gear with central bore."""
    theta, r_in = bore_profile(gear, n_pts, torque_nm)
    n_pts = len(theta)
    r_out = gear.generate_ground_truth_profile(theta)

    xo, yo = r_out * np.cos(theta), r_out * np.sin(theta)
    xi, yi = r_in * np.cos(theta), r_in * np.sin(theta)
    z0, z1 = 0.0, float(gear.face_width)

    triangles = []
    for i in range(n_pts):
        j = (i + 1) % n_pts
        # Outer involute flank (2 triangles per segment, outward normal)
        ob0, ob1 = (xo[i], yo[i], z0), (xo[j], yo[j], z0)
        ot0, ot1 = (xo[i], yo[i], z1), (xo[j], yo[j], z1)
        triangles.append((ob0, ob1, ot1))
        triangles.append((ob0, ot1, ot0))

        # Inner bore wall (inward-facing normal toward center)
        ib0, ib1 = (xi[i], yi[i], z0), (xi[j], yi[j], z0)
        it0, it1 = (xi[i], yi[i], z1), (xi[j], yi[j], z1)
        triangles.append((ib0, it1, ib1))
        triangles.append((ib0, it0, it1))

        # Top annular face (+Z normal)
        triangles.append((it0, ot0, ot1))
        triangles.append((it0, ot1, it1))

        # Bottom annular face (-Z normal)
        triangles.append((ib0, ob1, ob0))
        triangles.append((ib0, ib1, ob1))

    _write_binary_stl(filepath, triangles, f"Involute Spur Gear Z={gear.num_teeth} m={gear.module}mm b={gear.face_width}mm")
    return filepath


def export_helical_gear_stl(
    num_teeth: int = 18,
    normal_module: float = 2.5,
    helix_angle_deg: float = 15.0,
    face_width: float = 15.0,
    filepath: str = "helical_gear.stl",
    n_pts: int = 240,
    n_layers: int = 16,
    torque_nm: float = 15.0,
) -> str:
    """Export watertight 3D-printable binary STL of a twisted helical involute gear."""
    beta_rad = np.deg2rad(helix_angle_deg)
    mt = normal_module / np.cos(beta_rad)
    alpha_t_deg = np.rad2deg(np.arctan(np.tan(np.deg2rad(20.0)) / np.cos(beta_rad)))
    base_spur = SpurGearParameters(num_teeth=num_teeth, module=mt, pressure_angle_deg=alpha_t_deg, face_width=face_width, depth_module=normal_module)

    theta, r_in = bore_profile(base_spur, n_pts, torque_nm)
    n_pts = len(theta)
    r_out = base_spur.generate_ground_truth_profile(theta)

    z_levels = np.linspace(0.0, face_width, n_layers + 1)
    # Twist angle along Z: d(theta)/dz = tan(beta) / pitch_radius
    twists = (z_levels * np.tan(beta_rad)) / base_spur.pitch_radius

    triangles = []
    # Side walls (layered helical twist)
    for k in range(n_layers):
        z0, z1 = z_levels[k], z_levels[k + 1]
        t0, t1 = twists[k], twists[k + 1]
        xo0, yo0 = r_out * np.cos(theta + t0), r_out * np.sin(theta + t0)
        xo1, yo1 = r_out * np.cos(theta + t1), r_out * np.sin(theta + t1)
        xi0, yi0 = r_in * np.cos(theta), r_in * np.sin(theta)
        xi1, yi1 = r_in * np.cos(theta), r_in * np.sin(theta)

        for i in range(n_pts):
            j = (i + 1) % n_pts
            # Outer helical flank
            triangles.append(((xo0[i], yo0[i], z0), (xo0[j], yo0[j], z0), (xo1[j], yo1[j], z1)))
            triangles.append(((xo0[i], yo0[i], z0), (xo1[j], yo1[j], z1), (xo1[i], yo1[i], z1)))
            # Inner bore
            triangles.append(((xi0[i], yi0[i], z0), (xi1[j], yi1[j], z1), (xi0[j], yi0[j], z0)))
            triangles.append(((xi0[i], yi0[i], z0), (xi1[i], yi1[i], z1), (xi1[j], yi1[j], z1)))

    # Bottom and Top caps
    xo_b, yo_b = r_out * np.cos(theta + twists[0]), r_out * np.sin(theta + twists[0])
    xi_b, yi_b = r_in * np.cos(theta), r_in * np.sin(theta)
    xo_t, yo_t = r_out * np.cos(theta + twists[-1]), r_out * np.sin(theta + twists[-1])
    xi_t, yi_t = r_in * np.cos(theta), r_in * np.sin(theta)

    for i in range(n_pts):
        j = (i + 1) % n_pts
        triangles.append(((xi_t[i], yi_t[i], face_width), (xo_t[i], yo_t[i], face_width), (xo_t[j], yo_t[j], face_width)))
        triangles.append(((xi_t[i], yi_t[i], face_width), (xo_t[j], yo_t[j], face_width), (xi_t[j], yi_t[j], face_width)))
        triangles.append(((xi_b[i], yi_b[i], 0.0), (xo_b[j], yo_b[j], 0.0), (xo_b[i], yo_b[i], 0.0)))
        triangles.append(((xi_b[i], yi_b[i], 0.0), (xi_b[j], yi_b[j], 0.0), (xo_b[j], yo_b[j], 0.0)))

    _write_binary_stl(filepath, triangles, f"Helical Gear Z={num_teeth} mn={normal_module}mm beta={helix_angle_deg}deg")
    return filepath


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export Involute Spur & Helical Gear CAD Files (DXF & STL)")
    parser.add_argument("--teeth", type=int, default=18)
    parser.add_argument("--module", type=float, default=2.5)
    parser.add_argument("--width", type=float, default=12.0)
    parser.add_argument("--outdir", type=str, default=".")
    args = parser.parse_args()

    gear = SpurGearParameters(num_teeth=args.teeth, module=args.module, face_width=args.width)
    dxf_path = export_gear_dxf(gear, os.path.join(args.outdir, f"spur_gear_Z{args.teeth}_m{args.module}.dxf"))
    stl_path = export_gear_stl(gear, os.path.join(args.outdir, f"spur_gear_Z{args.teeth}_m{args.module}.stl"))
    h_stl_path = export_helical_gear_stl(args.teeth, args.module, 15.0, 15.0, os.path.join(args.outdir, f"helical_gear_Z{args.teeth}_mn{args.module}_b15.stl"))
    print(f"Exported CAD files:\n  DXF: {dxf_path}\n  Spur STL: {stl_path}\n  Helical STL: {h_stl_path}")
