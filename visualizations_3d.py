"""
3D Engineering Charts, 3D Surface Graphs & 3D Comparison Table Generator (v4.0)
Uses undercut-free involute gears (Z >= 18) and corrected simplified Lewis/Hertz equations.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

from gear_model import MATERIAL_DB, SpurGearParameters, train_gear_network


def generate_3d_stress_surface_graphs(output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(14, 6.2), facecolor="#0f172a")

    # Left: Lewis Bending Stress vs Teeth (Z=18..38, undercut-free) & Module (m=1.5..4.5)
    ax1 = fig.add_subplot(121, projection="3d", facecolor="#0f172a")
    Z_vals = np.linspace(18, 38, 28)
    M_vals = np.linspace(1.5, 4.5, 28)
    ZZ, MM = np.meshgrid(Z_vals, M_vals)
    SB = np.zeros_like(ZZ)
    for i in range(ZZ.shape[0]):
        for j in range(ZZ.shape[1]):
            g = SpurGearParameters(num_teeth=int(round(ZZ[i, j])), module=float(MM[i, j]), face_width=12.0)
            SB[i, j] = g.lewis_bending_stress(torque_nm=20.0, rpm=1200.0)

    surf1 = ax1.plot_surface(ZZ, MM, SB, cmap=cm.plasma, edgecolor="none", alpha=0.92)
    ax1.contour(ZZ, MM, SB, zdir="z", offset=0, cmap=cm.plasma, linewidths=0.9, alpha=0.75)
    ax1.set_title("3D Surface Graph: Simplified Lewis Bending Stress σb(Z, m)\n(T = 20 N·m, N = 1200 RPM, b = 12 mm, Z ≥ 18)", color="white", fontsize=10.2, pad=14)
    ax1.set_xlabel("Teeth (Z)", color="#cbd5e1", fontsize=8.5)
    ax1.set_ylabel("Module m [mm]", color="#cbd5e1", fontsize=8.5)
    ax1.set_zlabel("Bending Stress σb [MPa]", color="#cbd5e1", fontsize=8.5)
    ax1.set_zlim(0, SB.max() * 1.05)
    ax1.view_init(elev=25, azim=42)

    # Right: Corrected Hertzian Contact Stress vs Torque (T) & Speed (N)
    ax2 = fig.add_subplot(122, projection="3d", facecolor="#0f172a")
    T_vals = np.linspace(5.0, 50.0, 28)
    N_vals = np.linspace(300.0, 3000.0, 28)
    TT, NN = np.meshgrid(T_vals, N_vals)
    SH = np.zeros_like(TT)
    base_gear = SpurGearParameters(num_teeth=18, module=2.5, face_width=12.0, material="AISI 4140 Steel")
    for i in range(TT.shape[0]):
        for j in range(TT.shape[1]):
            SH[i, j] = base_gear.hertzian_contact_stress(mating_teeth=28, torque_nm=float(TT[i, j]), rpm=float(NN[i, j]))

    surf2 = ax2.plot_surface(TT, NN, SH, cmap=cm.viridis, edgecolor="none", alpha=0.92)
    ax2.contour(TT, NN, SH, zdir="z", offset=SH.min() * 0.85, cmap=cm.viridis, linewidths=0.9, alpha=0.75)
    ax2.set_title("3D Surface Graph: Simplified Hertzian Contact Stress σH(T, N)\n(AISI 4140 Steel, Z1=18, Z2=28, m=2.5 mm)", color="white", fontsize=10.2, pad=14)
    ax2.set_xlabel("Torque T [N·m]", color="#cbd5e1", fontsize=8.5)
    ax2.set_ylabel("Speed N [RPM]", color="#cbd5e1", fontsize=8.5)
    ax2.set_zlabel("Contact Stress σH [MPa]", color="#cbd5e1", fontsize=8.5)
    ax2.set_zlim(SH.min() * 0.85, SH.max() * 1.05)
    ax2.view_init(elev=25, azim=-130)

    for ax in (ax1, ax2):
        ax.tick_params(colors="#94a3b8", labelsize=7.5)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

    cbar1 = fig.colorbar(surf1, ax=ax1, shrink=0.55, pad=0.08)
    cbar2 = fig.colorbar(surf2, ax=ax2, shrink=0.55, pad=0.08)
    for cb in (cbar1, cbar2):
        cb.ax.yaxis.set_tick_params(color="#94a3b8", labelsize=7.5)
        plt.setp(plt.getp(cb.ax.axes, "yticklabels"), color="#94a3b8")

    plt.subplots_adjust(top=0.86, bottom=0.08, left=0.04, right=0.96, wspace=0.16)
    out_path = os.path.join(output_dir, "3d_stress_surface_graph.png")
    fig.savefig(out_path, dpi=150, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved 3D stress surface graphs to {out_path}")


def generate_3d_ml_convergence_graph(output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    gear = SpurGearParameters(num_teeth=18, module=2.5)
    _, _, snapshots = train_gear_network(gear, epochs=260, record_snapshots=True)

    epochs_arr = np.array([s[0] for s in snapshots])
    err_matrix = np.array([s[1] for s in snapshots])
    angles_deg = np.linspace(0, 360, err_matrix.shape[1])
    AA, EE = np.meshgrid(angles_deg, epochs_arr)

    fig = plt.figure(figsize=(9.5, 6.2), facecolor="#0f172a")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f172a")
    surf = ax.plot_surface(AA, EE, err_matrix, cmap=cm.coolwarm, edgecolor="none", alpha=0.92)
    ax.set_title("3D Deep Learning Convergence: Involute Radial Error |r̂(θ) − r(θ)| Across 360° & Epochs", color="white", fontsize=10.8, pad=12)
    ax.set_xlabel("Angular Position θ [deg]", color="#cbd5e1", fontsize=9)
    ax.set_ylabel("Training Epoch", color="#cbd5e1", fontsize=9)
    ax.set_zlabel("Absolute Error [mm]", color="#cbd5e1", fontsize=9)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.view_init(elev=28, azim=-48)

    cbar = fig.colorbar(surf, ax=ax, shrink=0.58, pad=0.08)
    cbar.set_label("Error [mm]", color="#cbd5e1", fontsize=8.5)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelsize=8)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#94a3b8")

    plt.subplots_adjust(top=0.90, bottom=0.06)
    out_path = os.path.join(output_dir, "3d_ml_loss_landscape.png")
    fig.savefig(out_path, dpi=150, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved 3D ML convergence graph to {out_path}")


def generate_3d_comparison_table_chart(output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    materials = list(MATERIAL_DB.keys())
    torque_nm, rpm = 12.0, 1200.0

    rows = []
    for mat in materials:
        g = SpurGearParameters(num_teeth=18, module=2.5, face_width=12.0, material=mat)
        sb = g.lewis_bending_stress(torque_nm, rpm)
        sh = g.hertzian_contact_stress(mating_teeth=28, torque_nm=torque_nm, rpm=rpm)
        rows.append({
            "Material": mat,
            "E_GPa": g.mat_props["E_mpa"] / 1000.0,
            "Lewis_MPa": sb,
            "Hertz_MPa": sh,
            "SF_Bend": g.mat_props["allow_bend_mpa"] / sb,
            "SF_Contact": g.mat_props["allow_contact_mpa"] / sh,
            "Mass_g": g.mass_kg() * 1000.0,
        })

    max_sf_b = max(r["SF_Bend"] for r in rows)
    max_sf_c = max(r["SF_Contact"] for r in rows)
    min_mass = min(r["Mass_g"] for r in rows)
    max_e = max(r["E_GPa"] for r in rows)

    metrics_labels = ["Bending\nSafety", "Contact\nSafety", "Lightness\nScore", "Stiffness\n(E)"]
    scores = np.zeros((len(materials), len(metrics_labels)))
    for i, r in enumerate(rows):
        scores[i, 0] = (r["SF_Bend"] / max_sf_b) * 100.0
        scores[i, 1] = (r["SF_Contact"] / max_sf_c) * 100.0
        scores[i, 2] = (min_mass / r["Mass_g"]) * 100.0
        scores[i, 3] = (r["E_GPa"] / max_e) * 100.0

    fig = plt.figure(figsize=(13.5, 7.0), facecolor="#0f172a")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0], hspace=0.14)

    ax3d = fig.add_subplot(gs[0], projection="3d", facecolor="#0f172a")
    bar_colors = ["#38bdf8", "#a855f7", "#f59e0b", "#22c55e"]
    dx = dy = 0.55

    for i in range(len(materials)):
        for j in range(len(metrics_labels)):
            ax3d.bar3d(j - dx / 2, i - dy / 2, 0, dx, dy, scores[i, j],
                       color=bar_colors[i], alpha=0.88, edgecolor="#0f172a", linewidth=0.5)

    ax3d.set_xticks(range(len(metrics_labels)))
    ax3d.set_xticklabels(metrics_labels, color="#e2e8f0", fontsize=8.5)
    ax3d.set_yticks(range(len(materials)))
    ax3d.set_yticklabels([m.split(" ")[0] for m in materials], color="#e2e8f0", fontsize=8.5)
    ax3d.set_zlabel("Normalized Score (0–100)", color="#cbd5e1", fontsize=8.5)
    ax3d.set_zlim(0, 110)
    ax3d.set_title("3D Multi-Material Spur Gear Comparison (Z1=18, Z2=28, m=2.5mm, T=12 N·m, 1200 RPM)",
                   color="white", fontsize=11.5, pad=10)
    ax3d.tick_params(colors="#94a3b8", labelsize=8)
    ax3d.xaxis.pane.fill = False
    ax3d.yaxis.pane.fill = False
    ax3d.zaxis.pane.fill = False
    ax3d.view_init(elev=24, azim=-40)

    ax_tbl = fig.add_subplot(gs[1], facecolor="#0f172a")
    ax_tbl.axis("off")

    col_labels = ["Material", "Modulus E [GPa]", "Lewis σb [MPa]", "Hertz σH [MPa]", "Bending SF", "Contact SF", "Mass [g]"]
    cell_text = [
        [r["Material"], f"{r['E_GPa']:.1f}", f"{r['Lewis_MPa']:.1f}", f"{r['Hertz_MPa']:.1f}",
         f"{r['SF_Bend']:.2f}x", f"{r['SF_Contact']:.2f}x", f"{r['Mass_g']:.1f}"]
        for r in rows
    ]

    table = ax_tbl.table(cellText=cell_text, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.55)

    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#334155")
        if row_idx == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="#38bdf8", weight="bold")
        else:
            cell.set_facecolor("#0f172a" if row_idx % 2 == 1 else "#131c31")
            cell.set_text_props(color="#e2e8f0")

    out_path = os.path.join(output_dir, "3d_comparison_table_chart.png")
    fig.savefig(out_path, dpi=150, facecolor="#0f172a", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3D comparison table & chart to {out_path}")
    return rows


if __name__ == "__main__":
    generate_3d_stress_surface_graphs(".")
    generate_3d_ml_convergence_graph(".")
    generate_3d_comparison_table_chart(".")
