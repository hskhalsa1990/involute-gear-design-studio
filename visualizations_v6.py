"""
Advanced Visual Features (v6.0):
  1. Interactive Browser 3D Gear Viewer (Plotly Mesh3d -> standalone HTML)
  2. Illustrative Tooth Stress Colour Map (NOT FEA — clearly labeled analytical illustration)
  3. Contact Point & Force Vector Animation along Line of Action (GIF)
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.animation import FuncAnimation, PillowWriter
import plotly.graph_objects as go

from gear_model import SpurGearParameters


def build_plotly_3d_gear_figure(gear: SpurGearParameters, n_pts: int = 240) -> go.Figure:
    """Create an interactive Plotly Mesh3d figure of the exact involute spur gear."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    r_out = gear.generate_ground_truth_profile(theta)
    r_in = np.full_like(r_out, gear.bore_radius)

    xo, yo = r_out * np.cos(theta), r_out * np.sin(theta)
    xi, yi = r_in * np.cos(theta), r_in * np.sin(theta)
    z0, z1 = 0.0, float(gear.face_width)

    # Vertices layout: [0..n-1]=outer_bot, [n..2n-1]=outer_top, [2n..3n-1]=inner_bot, [3n..4n-1]=inner_top
    vx = np.concatenate([xo, xo, xi, xi])
    vy = np.concatenate([yo, yo, yi, yi])
    vz = np.concatenate([np.full(n_pts, z0), np.full(n_pts, z1), np.full(n_pts, z0), np.full(n_pts, z1)])

    I, J, K = [], [], []
    for a in range(n_pts):
        b = (a + 1) % n_pts
        ob0, ob1 = a, b
        ot0, ot1 = n_pts + a, n_pts + b
        ib0, ib1 = 2 * n_pts + a, 2 * n_pts + b
        it0, it1 = 3 * n_pts + a, 3 * n_pts + b
        # Outer wall
        I.extend([ob0, ob0]); J.extend([ob1, ot1]); K.extend([ot1, ot0])
        # Inner bore wall
        I.extend([ib0, ib0]); J.extend([it1, it0]); K.extend([ib1, it1])
        # Top cap
        I.extend([it0, it0]); J.extend([ot0, ot1]); K.extend([ot1, it1])
        # Bottom cap
        I.extend([ib0, ib0]); J.extend([ob1, ib1]); K.extend([ob0, ob1])

    mesh = go.Mesh3d(
        x=vx, y=vy, z=vz,
        i=I, j=J, k=K,
        color="#38bdf8",
        opacity=0.95,
        flatshading=True,
        lighting=dict(ambient=0.45, diffuse=0.8, specular=0.4, roughness=0.35),
        name=f"Involute Gear (Z={gear.num_teeth})",
    )

    # Reference pitch circle overlay on top face
    tp = np.linspace(0, 2 * np.pi, 120)
    pitch_trace = go.Scatter3d(
        x=gear.pitch_radius * np.cos(tp),
        y=gear.pitch_radius * np.sin(tp),
        z=np.full_like(tp, z1 + 0.15),
        mode="lines",
        line=dict(color="#f59e0b", width=4, dash="dash"),
        name="Pitch Circle",
    )

    fig = go.Figure(data=[mesh, pitch_trace])
    fig.update_layout(
        title=f"Interactive 3D Involute Spur Gear (Z={gear.num_teeth}, m={gear.module}mm, b={gear.face_width}mm) — Drag to Rotate, Scroll to Zoom",
        paper_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        scene=dict(
            bgcolor="#0f172a",
            aspectmode="data",
            xaxis=dict(title="X [mm]", gridcolor="#1e293b", color="#94a3b8"),
            yaxis=dict(title="Y [mm]", gridcolor="#1e293b", color="#94a3b8"),
            zaxis=dict(title="Z [mm]", gridcolor="#1e293b", color="#94a3b8"),
        ),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def export_interactive_3d_html(gear: SpurGearParameters, filepath: str = "interactive_3d_gear.html") -> str:
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    fig = build_plotly_3d_gear_figure(gear)
    fig.write_html(filepath, include_plotlyjs="cdn")
    print(f"Saved interactive 3D browser viewer to {filepath}")
    return filepath


def generate_illustrative_stress_map(
    gear: SpurGearParameters,
    mating_teeth: int = 28,
    torque_nm: float = 15.0,
    rpm: float = 1200.0,
    output_dir: str = ".",
) -> str:
    """
    Render a high-resolution single involute tooth colour map showing root bending
    and pitch-point contact stress hotspots.
    NOTE: Analytical / Illustrative stress field ONLY — NOT a Finite Element Analysis (FEA).
    """
    os.makedirs(output_dir, exist_ok=True)
    sb = gear.lewis_bending_stress(torque_nm, rpm)
    sh = gear.hertzian_contact_stress(mating_teeth, torque_nm, rpm)

    # Single tooth polygon centered at theta = pi/2 (pointing +Y)
    sector = 1.15 * np.pi / gear.num_teeth
    th_tooth = np.linspace(-sector, sector, 220)
    r_tooth = gear.generate_ground_truth_profile(th_tooth)
    # Rotate by +90 deg so tooth points vertically upward
    xt_out = r_tooth * np.cos(th_tooth + np.pi / 2.0)
    yt_out = r_tooth * np.sin(th_tooth + np.pi / 2.0)

    r_rim = gear.root_radius - 1.8 * gear.module
    th_rim = np.linspace(sector, -sector, 60)
    xt_in = r_rim * np.cos(th_rim + np.pi / 2.0)
    yt_in = r_rim * np.sin(th_rim + np.pi / 2.0)

    poly_x = np.concatenate([xt_out, xt_in, [xt_out[0]]])
    poly_y = np.concatenate([yt_out, yt_in, [yt_out[0]]])
    poly_path = Path(np.column_stack([poly_x, poly_y]))

    # Grid inside bounding box
    gx = np.linspace(poly_x.min() - 0.5, poly_x.max() + 0.5, 260)
    gy = np.linspace(poly_y.min() - 0.5, poly_y.max() + 0.5, 260)
    GX, GY = np.meshgrid(gx, gy)
    pts = np.column_stack([GX.ravel(), GY.ravel()])
    inside = poly_path.contains_points(pts).reshape(GX.shape)

    # Analytical hotspot centers: left/right root fillets + loaded right pitch flank
    psi_p = np.pi / (2.0 * gear.num_teeth)
    x_root = gear.root_radius * np.sin(gear.theta_base_start)
    y_root = gear.root_radius * np.cos(gear.theta_base_start)
    x_pitch = gear.pitch_radius * np.sin(psi_p)
    y_pitch = gear.pitch_radius * np.cos(psi_p)

    # Smooth illustrative von Mises-like stress intensity field (scaled to Lewis/Hertz values)
    d_root_L = np.hypot(GX + x_root, GY - y_root)
    d_root_R = np.hypot(GX - x_root, GY - y_root)
    d_contact = np.hypot(GX - x_pitch, GY - y_pitch)

    sigma_root = sb * (np.exp(-(d_root_L / (0.65 * gear.module)) ** 2) + 0.85 * np.exp(-(d_root_R / (0.65 * gear.module)) ** 2))
    sigma_contact = (sh * 0.35) * np.exp(-(d_contact / (0.42 * gear.module)) ** 2)
    base_field = 0.12 * sb * np.exp(-((GY - gear.root_radius) / (2.2 * gear.module)) ** 2)
    stress_field = np.where(inside, sigma_root + sigma_contact + base_field, np.nan)

    fig, ax = plt.subplots(figsize=(7.6, 6.4), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    im = ax.pcolormesh(GX, GY, stress_field, cmap="turbo", shading="auto")
    ax.plot(poly_x, poly_y, color="#e2e8f0", linewidth=2.0)

    # Mark pitch circle arc & load arrow
    th_arc = np.linspace(-sector, sector, 80)
    ax.plot(gear.pitch_radius * np.cos(th_arc + np.pi / 2.0), gear.pitch_radius * np.sin(th_arc + np.pi / 2.0),
            color="#fbbf24", linestyle="-.", linewidth=1.3, label="Pitch Circle")
    ax.annotate("", xy=(x_pitch, y_pitch), xytext=(x_pitch + 2.2 * gear.module, y_pitch + 0.6 * gear.module),
                arrowprops=dict(arrowstyle="->", color="#f43f5e", lw=2.6))
    ax.text(x_pitch + 0.7 * gear.module, y_pitch + 0.75 * gear.module, "Tooth Load Wn", color="#fda4af", fontsize=9, fontweight="bold")

    ax.annotate("Root Fillet Tension\nHotspot (Lewis σb)", xy=(-x_root, y_root), xytext=(-x_root - 2.3 * gear.module, y_root + 0.3 * gear.module),
                color="#f8fafc", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.4),
                bbox=dict(facecolor="#1e293b", edgecolor="#38bdf8", boxstyle="round,pad=0.35"))

    ax.annotate("Hertzian Contact\nHotspot (σH)", xy=(x_pitch, y_pitch), xytext=(x_pitch + 0.9 * gear.module, y_pitch - 1.5 * gear.module),
                color="#f8fafc", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#f43f5e", lw=1.4),
                bbox=dict(facecolor="#1e293b", edgecolor="#f43f5e", boxstyle="round,pad=0.35"))

    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.04)
    cbar.set_label("Illustrative Stress Intensity [MPa] (Not FEA)", color="#e2e8f0", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#94a3b8")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#94a3b8")

    ax.set_aspect("equal")
    ax.set_xlim(poly_x.min() - 2.6 * gear.module, poly_x.max() + 2.8 * gear.module)
    ax.set_ylim(poly_y.min() - 0.6 * gear.module, poly_y.max() + 1.2 * gear.module)
    ax.tick_params(colors="#94a3b8")
    ax.set_xlabel("X [mm]", color="#cbd5e1")
    ax.set_ylabel("Y [mm]", color="#cbd5e1")
    ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.6)
    ax.set_title(
        f"Illustrative Tooth Stress Colour Map (Analytical — Not FEA)\n"
        f"Z={gear.num_teeth}, m={gear.module}mm | Lewis σb={sb:.1f} MPa, Hertz σH={sh:.1f} MPa",
        color="white", fontsize=10.5, pad=10
    )
    ax.legend(loc="lower left", facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "stress_colour_map_illustrative.png")
    fig.savefig(out_path, dpi=150, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved illustrative stress colour map to {out_path}")
    return out_path


def generate_contact_point_force_animation(
    z1: int = 18,
    z2: int = 28,
    module: float = 2.5,
    torque_nm: float = 15.0,
    output_dir: str = ".",
) -> str:
    """
    Animate meshing involute teeth zoomed near the pitch point, showing:
      - Line of Action (20 deg)
      - Moving Contact Point sliding along path of contact (approach -> pitch -> recess)
      - Live Force Arrows (Tangential Wt, Radial Wr, Normal Wn)
    """
    os.makedirs(output_dir, exist_ok=True)
    pinion = SpurGearParameters(num_teeth=z1, module=module)
    driven = SpurGearParameters(num_teeth=z2, module=module)
    ratio = z2 / z1
    C = pinion.pitch_radius + driven.pitch_radius
    alpha = pinion.pressure_angle_rad
    forces = pinion.forces_from_torque(torque_nm)

    theta = np.linspace(0, 2 * np.pi, 900)
    r_p = pinion.generate_ground_truth_profile(theta)
    r_g = driven.generate_ground_truth_profile(theta)
    phase_g = np.pi + (np.pi / z2)

    # Path of contact length along line of action
    l_app = np.sqrt(max(driven.outer_radius ** 2 - driven.base_radius ** 2, 0.0)) - driven.pitch_radius * np.sin(alpha)
    l_rec = np.sqrt(max(pinion.outer_radius ** 2 - pinion.base_radius ** 2, 0.0)) - pinion.pitch_radius * np.sin(alpha)

    fig, ax = plt.subplots(figsize=(7.6, 5.8), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    # Zoom window centered on pitch point (pinion.pitch_radius, 0)
    px = pinion.pitch_radius
    win = module * 6.5
    ax.set_xlim(px - win, px + win)
    ax.set_ylim(-win * 0.78, win * 0.78)
    ax.set_aspect("equal")
    ax.grid(True, color="#1e293b", linestyle="--", linewidth=0.7)
    ax.tick_params(colors="#94a3b8")

    # Pitch circles & Line of Action
    ax.add_patch(plt.Circle((0, 0), pinion.pitch_radius, color="#f59e0b", fill=False, linestyle="-.", linewidth=1.2, label="Pitch Circles"))
    ax.add_patch(plt.Circle((C, 0), driven.pitch_radius, color="#f59e0b", fill=False, linestyle="-.", linewidth=1.2))
    ax.plot(
        [px - l_app * np.sin(alpha), px + l_rec * np.sin(alpha)],
        [l_app * np.cos(alpha), -l_rec * np.cos(alpha)],
        color="#22c55e", linestyle="--", linewidth=2.0, zorder=4, label="Path of Contact (20°)"
    )

    line_p, = ax.plot([], [], color="#38bdf8", linewidth=2.0, label=f"Pinion (Z1={z1})")
    line_g, = ax.plot([], [], color="#a855f7", linewidth=2.0, label=f"Driven Gear (Z2={z2})")
    contact_dot, = ax.plot([], [], "o", color="#f43f5e", markersize=9, markeredgecolor="white", zorder=7, label="Contact Point")
    fill_p, fill_g = None, None
    quivers = []

    info_text = ax.text(0.02, 0.92, "", transform=ax.transAxes, color="#f8fafc", fontsize=8.8, fontweight="bold",
                        bbox=dict(facecolor="#1e293b", edgecolor="#38bdf8", boxstyle="round,pad=0.35"))
    ax.set_title(f"Meshing Contact Point & Tooth Force Arrows (Wt={forces['Wt_N']:.0f}N, Wr={forces['Wr_N']:.0f}N, Wn={forces['Wn_N']:.0f}N)",
                 color="white", fontsize=10.2, pad=10)
    ax.legend(loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="white", fontsize=8)

    n_frames = 45
    # Rotate through one full tooth pitch (360 / z1 degrees)
    pitch_deg = 360.0 / z1

    def update(frame):
        nonlocal fill_p, fill_g, quivers
        frac = frame / n_frames
        ang_p = np.deg2rad((frac - 0.5) * pitch_deg)
        ang_g = -ang_p / ratio

        xp, yp = r_p * np.cos(theta + ang_p), r_p * np.sin(theta + ang_p)
        xg, yg = C + r_g * np.cos(theta + ang_g + phase_g), r_g * np.sin(theta + ang_g + phase_g)
        line_p.set_data(xp, yp)
        line_g.set_data(xg, yg)

        if fill_p is not None:
            fill_p.remove()
        if fill_g is not None:
            fill_g.remove()
        fill_p = ax.fill(xp, yp, color="#0284c7", alpha=0.32)[0]
        fill_g = ax.fill(xg, yg, color="#7e22ce", alpha=0.32)[0]

        # Contact point slides along path of contact from +l_app to -l_rec
        s = l_app - frac * (l_app + l_rec)
        cx = px - s * np.sin(alpha)
        cy = s * np.cos(alpha)
        contact_dot.set_data([cx], [cy])

        # Clear old force arrows & draw new Wt, Wr, Wn vectors at moving contact point
        for q in quivers:
            q.remove()
        quivers.clear()

        arrow_scale = module * 2.1
        # Wt (tangential, -Y on driven gear), Wr (radial, +X on driven gear), Wn (along line of action)
        q_wt = ax.annotate("", xy=(cx, cy - arrow_scale), xytext=(cx, cy),
                           arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=2.3), zorder=8)
        q_wr = ax.annotate("", xy=(cx + arrow_scale * np.tan(alpha), cy), xytext=(cx, cy),
                           arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.1), zorder=8)
        q_wn = ax.annotate("", xy=(cx + arrow_scale * np.tan(alpha), cy - arrow_scale), xytext=(cx, cy),
                           arrowprops=dict(arrowstyle="->", color="#f43f5e", lw=2.6), zorder=9)
        quivers.extend([q_wt, q_wr, q_wn])

        phase_name = "Approach" if s > 0.2 else ("Recess" if s < -0.2 else "Pitch Point")
        info_text.set_text(f"Phase: {phase_name}  |  Yellow: Wt  |  Blue: Wr  |  Red: Wn")
        return line_p, line_g, contact_dot, info_text

    ani = FuncAnimation(fig, update, frames=n_frames, interval=60, blit=False)
    out_gif = os.path.join(output_dir, "contact_point_forces.gif")
    ani.save(out_gif, writer=PillowWriter(fps=18))
    plt.close(fig)
    print(f"Saved contact point & force vector animation to {out_gif}")
    return out_gif


if __name__ == "__main__":
    g = SpurGearParameters(num_teeth=18, module=2.5, face_width=12.0)
    export_interactive_3d_html(g, "interactive_3d_gear.html")
    generate_illustrative_stress_map(g, 28, 15.0, 1200.0, ".")
    generate_contact_point_force_animation(18, 28, 2.5, 15.0, ".")
