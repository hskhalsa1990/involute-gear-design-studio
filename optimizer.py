"""
Gear Design Optimizer (v5.0)
Given Torque (N*m), Speed (RPM), and Gear Ratio, searches standard modules,
undercut-free tooth counts (Z1 >= 18), face widths, and materials to find
the lightest safe spur gear pair using simplified Lewis/Hertz criteria.
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from gear_model import MATERIAL_DB, SpurGearParameters

STANDARD_MODULES = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0]


def optimize_spur_gear_pair(
    torque_nm: float = 25.0,
    rpm: float = 1200.0,
    gear_ratio: float = 2.0,
    min_sf_bend: float = 1.5,
    min_sf_contact: float = 1.2,
    min_contact_ratio: float = 1.2,
    materials: list = None,
    max_outer_diam_mm: float = None,
):
    """
    Search design space and return ranked feasible gear pairs sorted by total mass (kg).
    Returns (best_design, all_feasible_designs).
    """
    if materials is None:
        materials = list(MATERIAL_DB.keys())

    feasible = []
    for mat in materials:
        for m in STANDARD_MODULES:
            for z1 in range(18, 35, 2):  # Z1 >= 18 avoids undercutting at 20 deg
                z2 = max(z1, int(round(z1 * gear_ratio)))
                actual_ratio = z2 / z1
                if abs(actual_ratio - gear_ratio) / max(gear_ratio, 1e-6) > 0.12:
                    continue
                for b_ratio in (8.0, 9.0, 10.0, 11.0, 12.0):
                    b = round(b_ratio * m, 2)
                    pinion = SpurGearParameters(num_teeth=z1, module=m, face_width=b, material=mat)
                    driven = SpurGearParameters(num_teeth=z2, module=m, face_width=b, material=mat)

                    if max_outer_diam_mm is not None and (2.0 * driven.outer_radius) > max_outer_diam_mm:
                        continue

                    cr = pinion.contact_ratio_with(driven)
                    if cr < min_contact_ratio:
                        continue

                    sb = pinion.lewis_bending_stress(torque_nm=torque_nm, rpm=rpm)
                    sh = pinion.hertzian_contact_stress(mating_teeth=z2, torque_nm=torque_nm, rpm=rpm)
                    sf_b = pinion.mat_props["allow_bend_mpa"] / sb
                    sf_c = pinion.mat_props["allow_contact_mpa"] / sh

                    if sf_b >= min_sf_bend and sf_c >= min_sf_contact:
                        total_mass_g = (pinion.mass_kg() + driven.mass_kg()) * 1000.0
                        feasible.append({
                            "material": mat,
                            "module_mm": m,
                            "z1": z1,
                            "z2": z2,
                            "actual_ratio": round(actual_ratio, 3),
                            "face_width_mm": b,
                            "center_dist_mm": round(pinion.pitch_radius + driven.pitch_radius, 2),
                            "contact_ratio": round(cr, 3),
                            "lewis_mpa": round(sb, 2),
                            "hertz_mpa": round(sh, 2),
                            "sf_bend": round(sf_b, 2),
                            "sf_contact": round(sf_c, 2),
                            "total_mass_g": round(total_mass_g, 1),
                        })

    feasible.sort(key=lambda d: d["total_mass_g"])
    best = feasible[0] if feasible else None
    return best, feasible


def generate_optimizer_plot(torque_nm: float = 25.0, rpm: float = 1200.0, gear_ratio: float = 2.0, output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    best, feasible = optimize_spur_gear_pair(torque_nm=torque_nm, rpm=rpm, gear_ratio=gear_ratio)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), facecolor="#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    colors = {
        "AISI 4140 Steel": "#38bdf8",
        "Cast Iron (G30)": "#a855f7",
        "Brass (C360)": "#f59e0b",
        "Delrin (POM)": "#22c55e",
    }

    for mat in MATERIAL_DB.keys():
        sub = [d for d in feasible if d["material"] == mat]
        if not sub:
            continue
        masses = [d["total_mass_g"] for d in sub]
        sfb = [d["sf_bend"] for d in sub]
        sfc = [d["sf_contact"] for d in sub]
        ax1.scatter(masses, sfb, label=mat, color=colors[mat], alpha=0.75, s=36, edgecolors="none")
        ax2.scatter(masses, sfc, label=mat, color=colors[mat], alpha=0.75, s=36, edgecolors="none")

    if best:
        ax1.scatter([best["total_mass_g"]], [best["sf_bend"]], color="#f43f5e", s=140, marker="*", zorder=6, label="Lightest Safe Design")
        ax2.scatter([best["total_mass_g"]], [best["sf_contact"]], color="#f43f5e", s=140, marker="*", zorder=6, label="Lightest Safe Design")
        ann = (
            f"Optimal: {best['material']}\n"
            f"Z1={best['z1']}, Z2={best['z2']}, m={best['module_mm']}mm, b={best['face_width_mm']}mm\n"
            f"Total Mass: {best['total_mass_g']} g"
        )
        ax1.text(0.42, 0.80, ann, transform=ax1.transAxes, color="#f8fafc", fontsize=8.5,
                 bbox=dict(facecolor="#1e293b", edgecolor="#f43f5e", boxstyle="round,pad=0.45"))

    ax1.axhline(1.5, color="#f43f5e", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.axhline(1.2, color="#f43f5e", linestyle="--", linewidth=1.0, alpha=0.7)

    ax1.set_title(f"Feasible Gear Pairs: Mass vs Bending SF (T={torque_nm} N·m, {rpm} RPM, i={gear_ratio})", color="white", fontsize=10.2)
    ax1.set_xlabel("Total Pair Mass [g]", color="#cbd5e1")
    ax1.set_ylabel("Bending Safety Factor", color="#cbd5e1")
    ax1.grid(True, color="#1e293b", linestyle="--")
    ax1.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8)

    ax2.set_title("Feasible Gear Pairs: Mass vs Contact SF", color="white", fontsize=10.2)
    ax2.set_xlabel("Total Pair Mass [g]", color="#cbd5e1")
    ax2.set_ylabel("Contact Safety Factor", color="#cbd5e1")
    ax2.grid(True, color="#1e293b", linestyle="--")
    ax2.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "optimizer_pareto.png")
    fig.savefig(out_path, dpi=145, facecolor="#0f172a")
    plt.close(fig)
    print(f"Optimizer plot saved to {out_path}. Best design: {best}")
    return best, feasible


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find Lightest Safe Spur Gear Pair")
    parser.add_argument("--torque", type=float, default=25.0)
    parser.add_argument("--rpm", type=float, default=1200.0)
    parser.add_argument("--ratio", type=float, default=2.0)
    parser.add_argument("--output", type=str, default=".")
    args = parser.parse_args()
    generate_optimizer_plot(args.torque, args.rpm, args.ratio, args.output)
