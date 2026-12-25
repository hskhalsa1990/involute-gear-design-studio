"""
2D Single Involute Spur Gear 360-Degree Rotational Animation & Diagnostics Generator (v4.0)
Default Z=18 (> Z_min=17.1 at 20 deg) to prevent tooth undercutting.
"""
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from gear_model import SpurGearParameters, encode_angular_features, train_gear_network


def generate_single_gear_diagrams(num_teeth: int = 18, module: float = 2.5, epochs: int = 320, output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    gear = SpurGearParameters(num_teeth=num_teeth, module=module)
    model, loss_history = train_gear_network(gear, epochs=epochs)

    theta_eval = np.linspace(0, 2 * np.pi, 900)
    r_true = gear.generate_ground_truth_profile(theta_eval)
    with torch.no_grad():
        r_pred = model(encode_angular_features(theta_eval, num_teeth)).numpy().flatten() * gear.outer_radius

    mae_mm = float(np.mean(np.abs(r_pred - r_true)))
    sb = gear.lewis_bending_stress(torque_nm=15.0, rpm=1200.0)
    sh = gear.hertzian_contact_stress(mating_teeth=28, torque_nm=15.0, rpm=1200.0)

    fig_diag, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), facecolor="#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0f172a")
        ax.tick_params(colors="#94a3b8")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    ax1.plot(loss_history, color="#38bdf8", linewidth=2)
    ax1.set_yscale("log")
    ax1.set_title("SpurGearNetV2 Convergence on Exact Involute Profile", color="white", fontsize=11)
    ax1.set_xlabel("Epoch", color="#cbd5e1")
    ax1.set_ylabel("MSE Loss (Log Scale)", color="#cbd5e1")
    ax1.grid(True, color="#1e293b", linestyle="--")
    ax1.text(
        0.44, 0.74,
        f"Final MSE: {loss_history[-1]:.2e}\nProfile MAE: {mae_mm:.4f} mm\nLewis σb @15Nm: {sb:.1f} MPa\nHertz σH @15Nm: {sh:.1f} MPa",
        transform=ax1.transAxes, color="#e2e8f0", fontsize=8.8,
        bbox=dict(facecolor="#1e293b", edgecolor="#38bdf8", boxstyle="round,pad=0.5"),
    )

    x0 = r_pred * np.cos(theta_eval)
    y0 = r_pred * np.sin(theta_eval)
    ax2.plot(x0, y0, color="#38bdf8", linewidth=2, label="DL Predicted Involute")
    ax2.fill(x0, y0, color="#0284c7", alpha=0.35)
    ax2.add_patch(plt.Circle((0, 0), gear.pitch_radius, color="#f59e0b", fill=False, linestyle="-.", linewidth=1.2, label="Pitch Circle"))
    ax2.add_patch(plt.Circle((0, 0), gear.base_radius, color="#a855f7", fill=False, linestyle=":", linewidth=1.2, label="Base Circle (20°)"))
    ax2.add_patch(plt.Circle((0, 0), gear.bore_radius, color="#0f172a", ec="#94a3b8", linewidth=2, zorder=4))
    ax2.set_aspect("equal")
    limit = gear.outer_radius * 1.25
    ax2.set_xlim(-limit, limit)
    ax2.set_ylim(-limit, limit)
    ax2.set_title(f"Involute Spur Gear (Z={num_teeth}, m={module}mm, Undercut-Free)", color="white", fontsize=10.8)
    ax2.grid(True, color="#1e293b", linestyle="--")
    ax2.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8)

    plt.tight_layout()
    fig_diag.savefig(os.path.join(output_dir, "spur_gear_diagnostics.png"), dpi=140, facecolor="#0f172a")
    plt.close(fig_diag)

    fig, ax = plt.subplots(figsize=(5.6, 5.6), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.8)

    gear_line, = ax.plot([], [], color="#38bdf8", linewidth=2.2, label="DL Involute Profile")
    gear_fill = None
    ax.add_patch(plt.Circle((0, 0), gear.pitch_radius, color="#f59e0b", fill=False, linestyle="-.", linewidth=1.2, label="Pitch Circle"))
    ax.add_patch(plt.Circle((0, 0), gear.base_radius, color="#a855f7", fill=False, linestyle=":", linewidth=1.1, label="Base Circle"))
    ax.add_patch(plt.Circle((0, 0), gear.bore_radius, color="#0f172a", ec="#94a3b8", linewidth=2, zorder=4))
    keyway_line, = ax.plot([], [], color="#f43f5e", linewidth=2.5, zorder=5, label="Rotation Marker")

    ax.set_title(f"2D 360° Involute Spur Gear (Z={num_teeth}, m={module}mm)", color="white", fontsize=11.5, pad=10)
    ax.tick_params(colors="#94a3b8")
    angle_text = ax.text(0.03, 0.94, "", transform=ax.transAxes, color="#38bdf8", fontsize=9.5, fontweight="bold")
    ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8)

    def update(frame):
        nonlocal gear_fill
        angle_deg = frame * 6
        angle_rad = np.deg2rad(angle_deg)
        theta_rot = theta_eval + angle_rad
        x, y = r_pred * np.cos(theta_rot), r_pred * np.sin(theta_rot)
        gear_line.set_data(x, y)
        if gear_fill is not None:
            gear_fill.remove()
        gear_fill = ax.fill(x, y, color="#0284c7", alpha=0.35)[0]
        keyway_line.set_data([gear.bore_radius * np.cos(angle_rad), gear.pitch_radius * np.cos(angle_rad)],
                             [gear.bore_radius * np.sin(angle_rad), gear.pitch_radius * np.sin(angle_rad)])
        angle_text.set_text(f"Rotation Angle: {angle_deg}° / 360°")
        return gear_line, keyway_line, angle_text

    ani = FuncAnimation(fig, update, frames=60, interval=45, blit=False)
    ani.save(os.path.join(output_dir, "spur_gear_360_dl.gif"), writer=PillowWriter(fps=22))
    plt.close(fig)
    print(f"2D Single Gear GIF & Diagnostics done (Z={num_teeth}, MAE={mae_mm:.4f} mm, σH={sh:.1f} MPa)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teeth", type=int, default=18)
    parser.add_argument("--module", type=float, default=2.5)
    parser.add_argument("--epochs", type=int, default=320)
    parser.add_argument("--output", type=str, default=".")
    args = parser.parse_args()
    generate_single_gear_diagrams(args.teeth, args.module, args.epochs, args.output)
