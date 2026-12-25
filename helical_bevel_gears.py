"""
Helical & Straight Bevel Gear Models + 3D Engineering Visualizers (v5.0)
Uses simplified Lewis/Hertz stress equations with virtual tooth counts (Zv) and axial thrust loads.
"""

import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from gear_model import MATERIAL_DB, SpurGearParameters


class HelicalGearParameters:
    """Helical involute gear geometry, 3D force components, and simplified Lewis/Hertz stress."""

    def __init__(
        self,
        num_teeth: int = 18,
        normal_module: float = 2.5,
        helix_angle_deg: float = 15.0,
        normal_pressure_angle_deg: float = 20.0,
        face_width: float = 16.0,
        material: str = "AISI 4140 Steel",
    ):
        self.num_teeth = num_teeth
        self.normal_module = normal_module
        self.helix_angle_deg = helix_angle_deg
        self.beta = np.deg2rad(helix_angle_deg)
        self.alpha_n = np.deg2rad(normal_pressure_angle_deg)
        self.face_width = face_width
        self.material = material
        self.mat_props = MATERIAL_DB.get(material, MATERIAL_DB["AISI 4140 Steel"])

        # Transverse geometry
        self.transverse_module = normal_module / np.cos(self.beta)
        self.alpha_t = np.arctan(np.tan(self.alpha_n) / np.cos(self.beta))
        self.transverse_pressure_angle_deg = float(np.rad2deg(self.alpha_t))
        self.pitch_diameter = self.transverse_module * num_teeth
        self.pitch_radius = self.pitch_diameter / 2.0
        self.addendum = 1.0 * normal_module
        self.dedendum = 1.25 * normal_module
        self.outer_radius = self.pitch_radius + self.addendum
        self.root_radius = self.pitch_radius - self.dedendum
        self.bore_radius = self.pitch_radius * 0.35

        # Virtual number of teeth Zv = Z / cos^3(beta)
        self.virtual_teeth = float(num_teeth / (np.cos(self.beta) ** 3))
        self.axial_contact_ratio = float((face_width * np.sin(self.beta)) / (np.pi * normal_module))

    def lewis_form_factor_virtual(self) -> float:
        return float(max(0.484 - (2.87 / self.virtual_teeth), 0.15))

    def pitch_line_velocity(self, rpm: float = 1200.0) -> float:
        return float((np.pi * self.pitch_diameter * rpm) / 60000.0)

    def dynamic_factor_kv(self, rpm: float = 1200.0) -> float:
        v = self.pitch_line_velocity(rpm)
        return float((5.6 + np.sqrt(v)) / 5.6)

    def forces_from_torque(self, torque_nm: float = 20.0) -> dict:
        wt = (2000.0 * torque_nm) / self.pitch_diameter
        wa = wt * np.tan(self.beta)
        wr = wt * np.tan(self.alpha_t)
        wn = wt / (np.cos(self.alpha_n) * np.cos(self.beta))
        return {"Wt_N": float(wt), "Wa_Axial_N": float(wa), "Wr_Radial_N": float(wr), "Wn_Normal_N": float(wn)}

    def lewis_bending_stress(self, torque_nm: float = 20.0, rpm: float = 1200.0) -> float:
        wt = self.forces_from_torque(torque_nm)["Wt_N"]
        kv = self.dynamic_factor_kv(rpm)
        yv = self.lewis_form_factor_virtual()
        return float((wt * kv) / (self.face_width * self.normal_module * yv))

    def hertzian_contact_stress(self, mating_teeth: int = 28, torque_nm: float = 20.0, rpm: float = 1200.0) -> float:
        E, nu = self.mat_props["E_mpa"], self.mat_props["nu"]
        Ze = np.sqrt(1.0 / (np.pi * (2.0 * (1.0 - nu ** 2) / E)))
        wt_dyn = self.forces_from_torque(torque_nm)["Wt_N"] * self.dynamic_factor_kv(rpm)
        u = mating_teeth / self.num_teeth
        geom_term = 2.0 * (u + 1.0) * np.cos(self.beta) / (u * np.cos(self.alpha_t) * np.sin(self.alpha_t))
        return float(Ze * np.sqrt((wt_dyn / (self.face_width * self.pitch_diameter)) * geom_term))

    def summary(self, torque_nm: float = 20.0, rpm: float = 1200.0, mating_teeth: int = 28) -> dict:
        f = self.forces_from_torque(torque_nm)
        return {
            "Gear Type": "Helical Gear",
            "Teeth (Z)": self.num_teeth,
            "Normal Module mn [mm]": self.normal_module,
            "Transverse Module mt [mm]": round(self.transverse_module, 3),
            "Helix Angle beta [deg]": self.helix_angle_deg,
            "Transverse Pressure Angle [deg]": round(self.transverse_pressure_angle_deg, 2),
            "Virtual Teeth (Zv)": round(self.virtual_teeth, 2),
            "Pitch Diameter d [mm]": round(self.pitch_diameter, 2),
            "Axial Contact Ratio": round(self.axial_contact_ratio, 3),
            "Tangential Wt [N]": round(f["Wt_N"], 1),
            "Axial Thrust Wa [N]": round(f["Wa_Axial_N"], 1),
            "Radial Wr [N]": round(f["Wr_Radial_N"], 1),
            "Lewis Bending Stress [MPa]": round(self.lewis_bending_stress(torque_nm, rpm), 2),
            "Hertzian Contact Stress [MPa]": round(self.hertzian_contact_stress(mating_teeth, torque_nm, rpm), 2),
        }


class BevelGearParameters:
    """Straight bevel gear (90-degree shaft angle) geometry, forces, and simplified Lewis bending stress."""

    def __init__(
        self,
        pinion_teeth: int = 18,
        gear_teeth: int = 36,
        outer_module: float = 2.5,
        pressure_angle_deg: float = 20.0,
        face_width: float = 14.0,
        material: str = "AISI 4140 Steel",
    ):
        self.z1 = pinion_teeth
        self.z2 = gear_teeth
        self.module = outer_module
        self.pressure_angle_deg = pressure_angle_deg
        self.alpha = np.deg2rad(pressure_angle_deg)
        self.material = material
        self.mat_props = MATERIAL_DB.get(material, MATERIAL_DB["AISI 4140 Steel"])

        self.pitch_diameter_1 = pinion_teeth * outer_module
        self.pitch_diameter_2 = gear_teeth * outer_module
        self.pitch_radius_1 = self.pitch_diameter_1 / 2.0
        self.delta_1 = np.arctan(pinion_teeth / gear_teeth)
        self.delta_2 = (np.pi / 2.0) - self.delta_1
        self.pitch_cone_angle_1_deg = float(np.rad2deg(self.delta_1))
        self.pitch_cone_angle_2_deg = float(np.rad2deg(self.delta_2))

        self.cone_distance_R = float(self.pitch_diameter_1 / (2.0 * np.sin(self.delta_1)))
        # Standard bevel face width limit: b <= R/3
        self.face_width = min(face_width, round(self.cone_distance_R / 3.0, 2))
        self.bevel_factor = float(1.0 - (self.face_width / self.cone_distance_R))
        self.mean_radius_1 = float(self.pitch_radius_1 - 0.5 * self.face_width * np.sin(self.delta_1))
        self.virtual_teeth_1 = float(pinion_teeth / np.cos(self.delta_1))

    def lewis_form_factor_virtual(self) -> float:
        return float(max(0.484 - (2.87 / self.virtual_teeth_1), 0.15))

    def pitch_line_velocity(self, rpm: float = 1200.0) -> float:
        return float((np.pi * self.pitch_diameter_1 * rpm) / 60000.0)

    def barth_dynamic_factor(self, rpm: float = 1200.0) -> float:
        v = self.pitch_line_velocity(rpm)
        return float((6.0 + v) / 6.0)

    def forces_from_torque(self, torque_nm: float = 20.0) -> dict:
        wt = (1000.0 * torque_nm) / self.mean_radius_1
        wr = wt * np.tan(self.alpha) * np.cos(self.delta_1)
        wa = wt * np.tan(self.alpha) * np.sin(self.delta_1)
        return {"Wt_N": float(wt), "Wr_Radial_N": float(wr), "Wa_Axial_N": float(wa)}

    def lewis_bending_stress(self, torque_nm: float = 20.0, rpm: float = 1200.0) -> float:
        """Simplified bevel Lewis bending stress: sigma_b = (Wt * Kv) / (b * m * Yv * (1 - b/R))."""
        wt = self.forces_from_torque(torque_nm)["Wt_N"]
        kv = self.barth_dynamic_factor(rpm)
        yv = self.lewis_form_factor_virtual()
        return float((wt * kv) / (self.face_width * self.module * yv * self.bevel_factor))

    def summary(self, torque_nm: float = 20.0, rpm: float = 1200.0) -> dict:
        f = self.forces_from_torque(torque_nm)
        return {
            "Gear Type": "Straight Bevel Gear (90°)",
            "Pinion / Gear Teeth (Z1/Z2)": f"{self.z1} / {self.z2}",
            "Outer Module m [mm]": self.module,
            "Pitch Diameter d1 [mm]": round(self.pitch_diameter_1, 2),
            "Pitch Cone Angle delta1 [deg]": round(self.pitch_cone_angle_1_deg, 2),
            "Pitch Cone Distance R [mm]": round(self.cone_distance_R, 2),
            "Face Width b [mm]": round(self.face_width, 2),
            "Bevel Factor (1 - b/R)": round(self.bevel_factor, 3),
            "Virtual Teeth Zv1": round(self.virtual_teeth_1, 2),
            "Tangential Wt [N]": round(f["Wt_N"], 1),
            "Radial Wr [N]": round(f["Wr_Radial_N"], 1),
            "Axial Thrust Wa [N]": round(f["Wa_Axial_N"], 1),
            "Simplified Lewis Stress [MPa]": round(self.lewis_bending_stress(torque_nm, rpm), 2),
        }


def generate_helical_3d_plot(output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    hg = HelicalGearParameters(num_teeth=18, normal_module=2.5, helix_angle_deg=20.0, face_width=18.0)
    spur_ref = SpurGearParameters(num_teeth=hg.num_teeth, module=hg.transverse_module,
                                  pressure_angle_deg=hg.transverse_pressure_angle_deg, face_width=hg.face_width, depth_module=hg.normal_module)

    n_pts = 180
    n_layers = 12
    theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    r_out = spur_ref.generate_ground_truth_profile(theta)
    z_levels = np.linspace(0, hg.face_width, n_layers + 1)
    twists = (z_levels * np.tan(hg.beta)) / hg.pitch_radius

    fig = plt.figure(figsize=(8.2, 6.2), facecolor="#0f172a")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f172a")

    quads = []
    for k in range(n_layers):
        x0, y0 = r_out * np.cos(theta + twists[k]), r_out * np.sin(theta + twists[k])
        x1, y1 = r_out * np.cos(theta + twists[k + 1]), r_out * np.sin(theta + twists[k + 1])
        z0, z1 = z_levels[k], z_levels[k + 1]
        for i in range(n_pts):
            j = (i + 1) % n_pts
            quads.append([(x0[i], y0[i], z0), (x0[j], y0[j], z0), (x1[j], y1[j], z1), (x1[i], y1[i], z1)])

    ax.add_collection3d(Poly3DCollection(quads, facecolor="#0ea5e9", edgecolor="#38bdf8", linewidth=0.18, alpha=0.88))
    xt, yt = r_out * np.cos(theta + twists[-1]), r_out * np.sin(theta + twists[-1])
    ax.add_collection3d(Poly3DCollection([list(zip(xt, yt, np.full(n_pts, hg.face_width)))],
                                         facecolor="#0369a1", edgecolor="#bae6fd", linewidth=0.75, alpha=0.92))

    # Central bore circle on top
    tb = np.linspace(0, 2 * np.pi, 48)
    ax.plot(hg.bore_radius * np.cos(tb), hg.bore_radius * np.sin(tb),
            np.full_like(tb, hg.face_width + 0.15), color="#e2e8f0", linewidth=1.8)

    limit = hg.outer_radius * 1.15
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-2, hg.face_width + 6)
    ax.set_box_aspect([1, 1, 0.55])
    ax.view_init(elev=28, azim=42)
    ax.set_title(f"3D Helical Involute Gear (Z={hg.num_teeth}, mn={hg.normal_module}mm, β={hg.helix_angle_deg}°, b={hg.face_width}mm)",
                 color="white", fontsize=10.8, pad=10)
    ax.set_xlabel("X [mm]", color="#94a3b8")
    ax.set_ylabel("Y [mm]", color="#94a3b8")
    ax.set_zlabel("Face Width Z [mm]", color="#94a3b8")
    ax.tick_params(colors="#94a3b8")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    plt.tight_layout()
    out_path = os.path.join(output_dir, "helical_gear_3d.png")
    fig.savefig(out_path, dpi=150, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved 3D helical gear diagram to {out_path}")


def generate_bevel_3d_plot(output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)
    bg = BevelGearParameters(pinion_teeth=18, gear_teeth=36, outer_module=2.5, face_width=14.0)
    spur_ref = SpurGearParameters(num_teeth=bg.z1, module=bg.module, pressure_angle_deg=bg.pressure_angle_deg)

    n_pts = 180
    theta = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    r_heel = spur_ref.generate_ground_truth_profile(theta)
    scale_toe = bg.bevel_factor  # (1 - b/R) linear taper toward pitch cone apex
    r_toe = r_heel * scale_toe
    h_axial = bg.face_width * np.cos(bg.delta_1)

    x_b, y_b = r_heel * np.cos(theta), r_heel * np.sin(theta)
    x_t, y_t = r_toe * np.cos(theta), r_toe * np.sin(theta)

    fig = plt.figure(figsize=(8.2, 6.2), facecolor="#0f172a")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f172a")

    quads = [[(x_b[i], y_b[i], 0.0), (x_b[(i+1)%n_pts], y_b[(i+1)%n_pts], 0.0),
              (x_t[(i+1)%n_pts], y_t[(i+1)%n_pts], h_axial), (x_t[i], y_t[i], h_axial)] for i in range(n_pts)]
    ax.add_collection3d(Poly3DCollection(quads, facecolor="#9333ea", edgecolor="#c084fc", linewidth=0.22, alpha=0.88))
    ax.add_collection3d(Poly3DCollection([list(zip(x_t, y_t, np.full(n_pts, h_axial)))],
                                         facecolor="#6b21a8", edgecolor="#e9d5ff", linewidth=0.8, alpha=0.92))
    ax.add_collection3d(Poly3DCollection([list(zip(x_b, y_b, np.zeros(n_pts)))],
                                         facecolor="#4c1d95", edgecolor="#a855f7", linewidth=0.4, alpha=0.82))

    # Bore circle on top cone face
    tb = np.linspace(0, 2 * np.pi, 48)
    bore_r = bg.pitch_radius_1 * 0.30
    ax.plot(bore_r * np.cos(tb), bore_r * np.sin(tb), np.full_like(tb, h_axial + 0.15), color="#e2e8f0", linewidth=1.8)

    limit = spur_ref.outer_radius * 1.15
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-2, h_axial + 6)
    ax.set_box_aspect([1, 1, 0.55])
    ax.view_init(elev=28, azim=38)
    ax.set_title(
        f"3D Straight Bevel Pinion (Z1={bg.z1}, Z2={bg.z2}, m={bg.module}mm, δ1={bg.pitch_cone_angle_1_deg:.1f}°, R={bg.cone_distance_R:.1f}mm)",
        color="white", fontsize=10.5, pad=10
    )
    ax.set_xlabel("X [mm]", color="#94a3b8")
    ax.set_ylabel("Y [mm]", color="#94a3b8")
    ax.set_zlabel("Cone Axis Z [mm]", color="#94a3b8")
    ax.tick_params(colors="#94a3b8")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    plt.tight_layout()
    out_path = os.path.join(output_dir, "bevel_gear_3d.png")
    fig.savefig(out_path, dpi=150, facecolor="#0f172a")
    plt.close(fig)
    print(f"Saved 3D straight bevel gear diagram to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=".")
    args = parser.parse_args()
    generate_helical_3d_plot(args.output)
    generate_bevel_3d_plot(args.output)
