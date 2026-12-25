"""
3D Involute Spur Gear Engine (v4.0):
  1. 3D 360-Degree Rotational Spur Gear Animation (Z=18, undercut-free)
  2. 3D Dual Meshing Spur Gear Assembly Diagram (Z1=18, Z2=28)
"""
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation, PillowWriter
from gear_model import SpurGearParameters, encode_angular_features, train_gear_network


def _add_extruded_gear_to_ax(ax, x, y, face_width, cx=0.0, cy=0.0, bore_r=5.0,
                             side_color="#0284c7", top_color="#0369a1", edge_color="#38bdf8", add_shaft=False):
    n = len(x)
    x_s, y_s = x + cx, y + cy
    z_bot, z_top = np.zeros(n), np.full(n, face_width)
    quads = [[(x_s[i], y_s[i], z_bot[i]), (x_s[(i+1)%n], y_s[(i+1)%n], z_bot[(i+1)%n]),
              (x_s[(i+1)%n], y_s[(i+1)%n], z_top[(i+1)%n]), (x_s[i], y_s[i], z_top[i])] for i in range(n)]
    ax.add_collection3d(Poly3DCollection(quads, facecolor=side_color, edgecolor=edge_color, linewidth=0.22, alpha=0.88))
    ax.add_collection3d(Poly3DCollection([list(zip(x_s, y_s, z_top))], facecolor=top_color, edgecolor="#bae6fd", linewidth=0.8, alpha=0.92))
    ax.add_collection3d(Poly3DCollection([list(zip(x_s, y_s, z_bot))], facecolor="#0c4a6e", edgecolor=edge_color, linewidth=0.4, alpha=0.82))
    if add_shaft:
        tb = np.linspace(0, 2 * np.pi, 32)
        zb = np.linspace(-face_width * 0.65, face_width * 1.65, 2)
        TB, ZB = np.meshgrid(tb, zb)
        ax.plot_surface(cx + bore_r * np.cos(TB), cy + bore_r * np.sin(TB), ZB,
                        color="#94a3b8", edgecolor="#475569", linewidth=0.2, alpha=0.95)


def generate_3d_rotational_gif(num_teeth: int = 18, module: float = 2.5, face_width: float = 12.0, output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    gear = SpurGearParameters(num_teeth=num_teeth, module=module, face_width=face_width)
    model, _ = train_gear_network(gear, epochs=280)

    n_pts = 180
    theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    with torch.no_grad():
        r_pred = model(encode_angular_features(theta, num_teeth)).numpy().flatten() * gear.outer_radius

    fig = plt.figure(figsize=(6.2, 5.6), facecolor="#0f172a")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f172a")
    limit = gear.outer_radius * 1.18

    def update(frame):
        ax.cla()
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_zlim(-2, face_width + 6)
        ax.set_box_aspect([1, 1, 0.48])
        ax.set_xlabel("X [mm]", color="#94a3b8", fontsize=8)
        ax.set_ylabel("Y [mm]", color="#94a3b8", fontsize=8)
        ax.set_zlabel("Z [mm]", color="#94a3b8", fontsize=8)
        ax.tick_params(colors="#94a3b8", labelsize=7.5)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

        angle_deg = frame * 8
        angle_rad = np.deg2rad(angle_deg)
        x, y = r_pred * np.cos(theta + angle_rad), r_pred * np.sin(theta + angle_rad)
        _add_extruded_gear_to_ax(ax, x, y, face_width, bore_r=gear.bore_radius, add_shaft=False)

        tb = np.linspace(0, 2 * np.pi, 36)
        ax.plot(gear.bore_radius * np.cos(tb), gear.bore_radius * np.sin(tb),
                np.full_like(tb, face_width + 0.15), color="#e2e8f0", linewidth=1.6)
        ax.plot([gear.bore_radius * np.cos(angle_rad), gear.pitch_radius * np.cos(angle_rad)],
                [gear.bore_radius * np.sin(angle_rad), gear.pitch_radius * np.sin(angle_rad)],
                [face_width + 0.25, face_width + 0.25], color="#f43f5e", linewidth=3.0)

        ax.view_init(elev=30, azim=35 + angle_deg * 0.25)
        ax.set_title(f"3D 360° Involute Spur Gear (Z={num_teeth}, Angle: {angle_deg}° / 360°)", color="white", fontsize=10.5, pad=8)

    ani = FuncAnimation(fig, update, frames=45, interval=55, blit=False)
    ani.save(os.path.join(output_dir, "spur_gear_3d_360_rot.gif"), writer=PillowWriter(fps=18))
    plt.close(fig)
    print("3D 360° Involute Spur Gear GIF done.")


def generate_3d_meshing_assembly(z1: int = 18, z2: int = 28, module: float = 2.5, face_width: float = 12.0, output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    pinion = SpurGearParameters(num_teeth=z1, module=module, face_width=face_width)
    driven = SpurGearParameters(num_teeth=z2, module=module, face_width=face_width)
    center_dist = pinion.pitch_radius + driven.pitch_radius

    m1, _ = train_gear_network(pinion, epochs=280, seed=42)
    m2, _ = train_gear_network(driven, epochs=280, seed=99)

    theta = np.linspace(0, 2 * np.pi, 260, endpoint=False)
    with torch.no_grad():
        r1 = m1(encode_angular_features(theta, z1)).numpy().flatten() * pinion.outer_radius
        r2 = m2(encode_angular_features(theta, z2)).numpy().flatten() * driven.outer_radius

    phase_g = np.pi + (np.pi / z2)
    fig = plt.figure(figsize=(9.2, 6.2), facecolor="#0f172a")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f172a")

    _add_extruded_gear_to_ax(ax, r1 * np.cos(theta), r1 * np.sin(theta), face_width, cx=0.0, cy=0.0,
                             bore_r=pinion.bore_radius, side_color="#0284c7", top_color="#0369a1", edge_color="#38bdf8", add_shaft=True)
    _add_extruded_gear_to_ax(ax, r2 * np.cos(theta + phase_g), r2 * np.sin(theta + phase_g), face_width, cx=center_dist, cy=0.0,
                             bore_r=driven.bore_radius, side_color="#7e22ce", top_color="#6b21a8", edge_color="#c084fc", add_shaft=True)

    tp = np.linspace(0, 2 * np.pi, 100)
    ax.plot(pinion.pitch_radius * np.cos(tp), pinion.pitch_radius * np.sin(tp),
            np.full_like(tp, face_width + 0.3), color="#f59e0b", linestyle="-.", linewidth=1.4)
    ax.plot(center_dist + driven.pitch_radius * np.cos(tp), driven.pitch_radius * np.sin(tp),
            np.full_like(tp, face_width + 0.3), color="#f59e0b", linestyle="-.", linewidth=1.4)

    ax.set_xlim(-pinion.outer_radius * 1.15, center_dist + driven.outer_radius * 1.15)
    y_lim = driven.outer_radius * 1.25
    ax.set_ylim(-y_lim, y_lim)
    ax.set_zlim(-face_width * 0.8, face_width * 1.9)
    ax.set_box_aspect([1.6, 1.0, 0.55])
    ax.view_init(elev=28, azim=-55)
    ax.set_title(f"3D Involute Meshing Assembly — Pinion (Z1={z1}) & Driven Gear (Z2={z2}), C={center_dist:.1f} mm", color="white", fontsize=11.5, pad=10)
    ax.set_xlabel("X [mm]", color="#94a3b8")
    ax.set_ylabel("Y [mm]", color="#94a3b8")
    ax.set_zlabel("Shaft Axis Z [mm]", color="#94a3b8")
    ax.tick_params(colors="#94a3b8")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "spur_gear_3d_assembly.png"), dpi=150, facecolor="#0f172a")
    plt.close(fig)
    print("3D Meshing Involute Assembly Diagram done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teeth", type=int, default=18)
    parser.add_argument("--module", type=float, default=2.5)
    parser.add_argument("--width", type=float, default=12.0)
    parser.add_argument("--output", type=str, default=".")
    args = parser.parse_args()
    generate_3d_rotational_gif(args.teeth, args.module, args.width, args.output)
    generate_3d_meshing_assembly(18, 28, args.module, args.width, args.output)
