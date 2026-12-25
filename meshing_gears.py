"""
2D Dual Meshing Involute Spur Gear Train 360-Degree Kinematics Simulator (v4.0)
Uses Z1=18 and Z2=28 (>= 18 teeth) to avoid undercutting.
"""
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from gear_model import SpurGearParameters, encode_angular_features, train_gear_network


def generate_meshing_animation(z_pinion: int = 18, z_gear: int = 28, module: float = 2.5, epochs: int = 280, output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    pinion = SpurGearParameters(num_teeth=z_pinion, module=module)
    driven = SpurGearParameters(num_teeth=z_gear, module=module)
    gear_ratio = z_gear / z_pinion
    center_dist = pinion.pitch_radius + driven.pitch_radius
    contact_ratio = pinion.contact_ratio_with(driven)

    model_p, _ = train_gear_network(pinion, epochs=epochs, seed=42)
    model_g, _ = train_gear_network(driven, epochs=epochs, seed=99)

    theta_eval = np.linspace(0, 2 * np.pi, 800)
    with torch.no_grad():
        r_p = model_p(encode_angular_features(theta_eval, z_pinion)).numpy().flatten() * pinion.outer_radius
        r_g = model_g(encode_angular_features(theta_eval, z_gear)).numpy().flatten() * driven.outer_radius

    phase_offset_g = np.pi + (np.pi / z_gear)

    fig, ax = plt.subplots(figsize=(7.8, 5.2), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(-pinion.outer_radius * 1.2, center_dist + driven.outer_radius * 1.2)
    y_lim = max(pinion.outer_radius, driven.outer_radius) * 1.28
    ax.set_ylim(-y_lim, y_lim)
    ax.set_aspect("equal")
    ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.7)
    ax.tick_params(colors="#94a3b8")

    ax.add_patch(plt.Circle((0, 0), pinion.pitch_radius, color="#f59e0b", fill=False, linestyle="-.", linewidth=1.1))
    ax.add_patch(plt.Circle((center_dist, 0), driven.pitch_radius, color="#f59e0b", fill=False, linestyle="-.", linewidth=1.1))
    ax.add_patch(plt.Circle((0, 0), pinion.bore_radius, color="#0f172a", ec="#94a3b8", linewidth=2, zorder=5))
    ax.add_patch(plt.Circle((center_dist, 0), driven.bore_radius, color="#0f172a", ec="#94a3b8", linewidth=2, zorder=5))
    ax.plot(pinion.pitch_radius, 0, "o", color="#f43f5e", markersize=6, zorder=6, label="Pitch Point")

    loa_len = module * 4.0
    alpha = pinion.pressure_angle_rad
    ax.plot(
        [pinion.pitch_radius - loa_len * np.sin(alpha), pinion.pitch_radius + loa_len * np.sin(alpha)],
        [loa_len * np.cos(alpha), -loa_len * np.cos(alpha)],
        color="#22c55e", linestyle="--", linewidth=1.2, alpha=0.85, label="Line of Action (20°)"
    )

    line_p, = ax.plot([], [], color="#38bdf8", linewidth=1.9, label=f"Pinion (Z1={z_pinion})")
    line_g, = ax.plot([], [], color="#a855f7", linewidth=1.9, label=f"Driven Gear (Z2={z_gear})")
    marker_p, = ax.plot([], [], color="#f43f5e", linewidth=2.2, zorder=6)
    marker_g, = ax.plot([], [], color="#fbbf24", linewidth=2.2, zorder=6)
    fill_p, fill_g = None, None

    ax.set_title(
        f"Involute Meshing Gear Train — 360° Cycle (i={gear_ratio:.2f}, C={center_dist:.1f}mm, εα={contact_ratio:.2f})",
        color="white", fontsize=10.4, pad=10
    )
    info_text = ax.text(0.02, 0.92, "", transform=ax.transAxes, color="#e2e8f0", fontsize=9, fontweight="bold")
    ax.legend(loc="lower left", facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8, ncol=2)

    def update(frame):
        nonlocal fill_p, fill_g
        ang_p_deg = frame * 6
        ang_p = np.deg2rad(ang_p_deg)
        ang_g = -ang_p / gear_ratio
        xp, yp = r_p * np.cos(theta_eval + ang_p), r_p * np.sin(theta_eval + ang_p)
        xg, yg = center_dist + r_g * np.cos(theta_eval + ang_g + phase_offset_g), r_g * np.sin(theta_eval + ang_g + phase_offset_g)

        line_p.set_data(xp, yp)
        line_g.set_data(xg, yg)
        if fill_p is not None:
            fill_p.remove()
        if fill_g is not None:
            fill_g.remove()
        fill_p = ax.fill(xp, yp, color="#0284c7", alpha=0.32)[0]
        fill_g = ax.fill(xg, yg, color="#7e22ce", alpha=0.32)[0]
        marker_p.set_data([pinion.bore_radius * np.cos(ang_p), pinion.pitch_radius * np.cos(ang_p)],
                          [pinion.bore_radius * np.sin(ang_p), pinion.pitch_radius * np.sin(ang_p)])
        marker_g.set_data([center_dist + driven.bore_radius * np.cos(ang_g), center_dist + driven.pitch_radius * np.cos(ang_g)],
                          [driven.bore_radius * np.sin(ang_g), driven.pitch_radius * np.sin(ang_g)])
        info_text.set_text(f"Pinion θ1: {ang_p_deg:3d}°  |  Driven Gear θ2: {np.rad2deg(ang_g):6.1f}°")
        return line_p, line_g, marker_p, marker_g, info_text

    ani = FuncAnimation(fig, update, frames=60, interval=45, blit=False)
    ani.save(os.path.join(output_dir, "meshing_gears_360_dl.gif"), writer=PillowWriter(fps=22))
    plt.close(fig)
    print(f"2D Meshing Involute Gear Train GIF done (Z1={z_pinion}, Z2={z_gear}, εα={contact_ratio:.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--z1", type=int, default=18)
    parser.add_argument("--z2", type=int, default=28)
    parser.add_argument("--module", type=float, default=2.5)
    parser.add_argument("--output", type=str, default=".")
    args = parser.parse_args()
    generate_meshing_animation(args.z1, args.z2, args.module, output_dir=args.output)
