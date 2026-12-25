"""
SpurGear-DL-360-Kinematics (v4.0) — Simplified Lewis/Hertz Equations & True Involute Geometry Engine
Includes:
  - Exact parametric involute tooth profile: x(phi) = rb*(cos(phi) + phi*sin(phi)), y(phi) = rb*(sin(phi) - phi*cos(phi))
  - Involute function inv(alpha) = tan(alpha) - alpha & minimum teeth against undercutting Z_min
  - Transverse contact ratio (epsilon_alpha)
  - Pitch line velocity (v), Barth dynamic factor (Kv), tooth forces (Wt, Wr, Wn)
  - Simplified Lewis bending stress (sigma_b) & Hertzian contact stress (sigma_H) with exact geom_term = 2*(u+1)/(u*cos(a)*sin(a))
  - Residual Multi-Harmonic Neural Network (SpurGearNetV2)
"""

import numpy as np
import torch
import torch.nn as nn


MATERIAL_DB = {
    "AISI 4140 Steel": {"E_mpa": 205000.0, "nu": 0.29, "allow_bend_mpa": 320.0, "allow_contact_mpa": 1150.0, "density_kg_m3": 7850.0, "BHN": 300},
    "Cast Iron (G30)": {"E_mpa": 110000.0, "nu": 0.26, "allow_bend_mpa": 90.0,  "allow_contact_mpa": 520.0,  "density_kg_m3": 7200.0, "BHN": 200},
    "Brass (C360)":    {"E_mpa": 97000.0,  "nu": 0.31, "allow_bend_mpa": 110.0, "allow_contact_mpa": 450.0,  "density_kg_m3": 8500.0, "BHN": 140},
    "Delrin (POM)":    {"E_mpa": 3100.0,   "nu": 0.35, "allow_bend_mpa": 35.0,  "allow_contact_mpa": 120.0,  "density_kg_m3": 1410.0, "BHN": 80},
}


class SpurGearParameters:
    """Standard involute spur gear geometry and simplified Lewis/Hertz stress model."""

    def __init__(
        self,
        num_teeth: int = 18,
        module: float = 2.5,
        pressure_angle_deg: float = 20.0,
        face_width: float = 12.0,
        bore_ratio: float = 0.35,
        material: str = "AISI 4140 Steel",
        depth_module: float = None,
    ):
        self.num_teeth = num_teeth
        self.module = module
        self.pressure_angle_deg = pressure_angle_deg
        self.pressure_angle_rad = np.deg2rad(pressure_angle_deg)
        self.face_width = face_width
        self.material = material
        self.mat_props = MATERIAL_DB.get(material, MATERIAL_DB["AISI 4140 Steel"])

        # Standard full-depth involute geometry
        self.pitch_diameter = num_teeth * module
        self.pitch_radius = self.pitch_diameter / 2.0
        self.base_diameter = self.pitch_diameter * np.cos(self.pressure_angle_rad)
        self.base_radius = self.base_diameter / 2.0
        # Helical gears: tooth depth follows the normal module, not the transverse module
        h = module if depth_module is None else depth_module
        self.addendum = 1.0 * h
        self.dedendum = 1.25 * h
        self.clearance = 0.25 * h
        self.whole_depth = self.addendum + self.dedendum
        self.outer_radius = self.pitch_radius + self.addendum
        self.root_radius = self.pitch_radius - self.dedendum
        self.bore_radius = self.pitch_radius * bore_ratio
        self.circular_pitch = np.pi * module
        self.base_pitch = self.circular_pitch * np.cos(self.pressure_angle_rad)
        self.tooth_thickness = self.circular_pitch / 2.0

        # Precompute exact involute flank lookup table for vectorized r(theta) evaluation
        self._build_involute_lookup()

    def _build_involute_lookup(self, n_pts: int = 1000):
        """Build exact involute flank polar angle table from base circle to tip circle."""
        psi_p = np.pi / (2.0 * self.num_teeth)
        self.psi_base = psi_p + self.involute_function(self.pressure_angle_rad)

        r_start = max(self.base_radius, self.root_radius)
        r_vals = np.linspace(r_start, self.outer_radius, n_pts)
        # Parametric involute roll angle phi = tan(alpha_r)
        cos_a = np.clip(self.base_radius / r_vals, -1.0, 1.0)
        alpha_r = np.arccos(cos_a)
        inv_a = np.tan(alpha_r) - alpha_r
        theta_flank = self.psi_base - inv_a

        # Sort by ascending polar angle for np.interp (tip has smallest angle, base has largest)
        order = np.argsort(theta_flank)
        self._inv_theta = theta_flank[order]
        self._inv_r = r_vals[order]
        self.theta_tip = float(self._inv_theta[0])
        self.theta_base_start = float(self._inv_theta[-1])
        self.half_pitch_angle = np.pi / self.num_teeth

    def involute_flank_xy(self, n_pts: int = 100):
        """Return exact Cartesian coordinates (x, y) of one involute flank via parametric equations."""
        phi_max = np.sqrt(max((self.outer_radius / self.base_radius) ** 2 - 1.0, 0.0))
        phi = np.linspace(0.0, phi_max, n_pts)
        x = self.base_radius * (np.cos(phi) + phi * np.sin(phi))
        y = self.base_radius * (np.sin(phi) - phi * np.cos(phi))
        return x, y

    @staticmethod
    def involute_function(angle_rad: float) -> float:
        """Compute involute function inv(alpha) = tan(alpha) - alpha."""
        return float(np.tan(angle_rad) - angle_rad)

    def min_teeth_no_undercut(self) -> float:
        """Minimum teeth to avoid undercutting: Z_min = 2 / sin^2(alpha)."""
        return float(2.0 / (np.sin(self.pressure_angle_rad) ** 2))

    def lewis_form_factor(self) -> float:
        """Approximate Lewis Form Factor Y for 20-deg full-depth involute teeth."""
        return float(max(0.484 - (2.87 / self.num_teeth), 0.15))

    def pitch_line_velocity(self, rpm: float = 1200.0) -> float:
        """Pitch line velocity v = (pi * d * N) / 60000 [m/s]."""
        return float((np.pi * self.pitch_diameter * rpm) / 60000.0)

    def barth_dynamic_factor(self, rpm: float = 1200.0) -> float:
        """Barth dynamic velocity factor Kv = (6 + v) / 6."""
        v = self.pitch_line_velocity(rpm)
        return float((6.0 + v) / 6.0)

    def forces_from_torque(self, torque_nm: float = 15.0) -> dict:
        """Compute Tangential (Wt), Radial (Wr), and Normal (Wn) tooth forces [N]."""
        wt = (2000.0 * torque_nm) / self.pitch_diameter
        wr = wt * np.tan(self.pressure_angle_rad)
        wn = wt / np.cos(self.pressure_angle_rad)
        return {"Wt_N": float(wt), "Wr_N": float(wr), "Wn_N": float(wn)}

    def power_kw(self, torque_nm: float = 15.0, rpm: float = 1200.0) -> float:
        """Transmitted power P = (2 * pi * N * T) / 60000 [kW]."""
        return float((2.0 * np.pi * rpm * torque_nm) / 60000.0)

    def lewis_bending_stress(self, torque_nm: float = 15.0, rpm: float = 1200.0) -> float:
        """Simplified dynamic Lewis root bending stress: sigma_b = (Wt * Kv) / (b * m * Y) [MPa]."""
        wt = self.forces_from_torque(torque_nm)["Wt_N"]
        kv = self.barth_dynamic_factor(rpm)
        Y = self.lewis_form_factor()
        return float((wt * kv) / (self.face_width * self.module * Y))

    def hertzian_contact_stress(self, mating_teeth: int = 28, torque_nm: float = 15.0, rpm: float = 1200.0) -> float:
        """
        Simplified Hertzian surface contact stress sigma_H [MPa] for external meshing spur gears:
          sigma_H = Ze * sqrt( (Wt * Kv / (b * d1)) * (2 * (u + 1) / (u * cos(alpha) * sin(alpha))) )
        """
        E = self.mat_props["E_mpa"]
        nu = self.mat_props["nu"]
        Ze = np.sqrt(1.0 / (np.pi * (2.0 * (1.0 - nu ** 2) / E)))
        wt_dyn = self.forces_from_torque(torque_nm)["Wt_N"] * self.barth_dynamic_factor(rpm)
        ratio = mating_teeth / self.num_teeth
        geom_term = 2.0 * (ratio + 1.0) / (ratio * np.cos(self.pressure_angle_rad) * np.sin(self.pressure_angle_rad))
        return float(Ze * np.sqrt((wt_dyn / (self.face_width * self.pitch_diameter)) * geom_term))

    def contact_ratio_with(self, mating_gear: "SpurGearParameters") -> float:
        """Transverse contact ratio epsilon_alpha for meshing pair."""
        C = self.pitch_radius + mating_gear.pitch_radius
        term1 = np.sqrt(max(self.outer_radius ** 2 - self.base_radius ** 2, 0.0))
        term2 = np.sqrt(max(mating_gear.outer_radius ** 2 - mating_gear.base_radius ** 2, 0.0))
        path_of_contact = term1 + term2 - C * np.sin(self.pressure_angle_rad)
        return float(path_of_contact / self.base_pitch)

    def mass_kg(self) -> float:
        """Approximate gear body mass [kg] using pitch radius & bore."""
        vol_mm3 = np.pi * (self.pitch_radius ** 2 - self.bore_radius ** 2) * self.face_width
        return float(vol_mm3 * 1e-9 * self.mat_props["density_kg_m3"])

    def generate_ground_truth_profile(self, theta: np.ndarray, fault_type: str = "healthy") -> np.ndarray:
        """
        Compute exact involute spur gear radial boundary r(theta) for healthy, chipped, or worn gear.
        Uses exact involute flank between tip circle and base circle, with smooth root fillet to rf.
        """
        pitch_angle = 2.0 * np.pi / self.num_teeth
        # Fold angle into symmetric half-tooth sector [0, pi/Z]
        local = (theta + self.half_pitch_angle) % pitch_angle - self.half_pitch_angle
        phi = np.abs(local)

        # Fillet transition region below base circle (if rf < rb)
        fillet_end = min(self.theta_base_start + 0.18 * (self.half_pitch_angle - self.theta_base_start),
                         self.half_pitch_angle - 1e-5)

        r = np.full_like(phi, self.root_radius, dtype=np.float64)

        # 1. Tip land (0 <= phi <= theta_tip)
        tip_mask = phi <= self.theta_tip
        r[tip_mask] = self.outer_radius

        # 2. Exact involute flank (theta_tip < phi <= theta_base_start)
        flank_mask = (phi > self.theta_tip) & (phi <= self.theta_base_start)
        r[flank_mask] = np.interp(phi[flank_mask], self._inv_theta, self._inv_r)

        # 3. Root fillet transition (theta_base_start < phi <= fillet_end)
        if self.base_radius > self.root_radius:
            fillet_mask = (phi > self.theta_base_start) & (phi <= fillet_end)
            t = (phi[fillet_mask] - self.theta_base_start) / max(fillet_end - self.theta_base_start, 1e-9)
            r[fillet_mask] = self.root_radius + 0.5 * (self.base_radius - self.root_radius) * (1.0 + np.cos(np.pi * t))

        # Apply synthetic fault deformations if requested
        if fault_type == "chipped":
            tooth_span = (2.0 * np.pi) / self.num_teeth
            mask = (theta < tooth_span * 0.45) | (theta > 2.0 * np.pi - tooth_span * 0.45)
            r = np.where(mask, self.root_radius + 0.25 * (r - self.root_radius), r)
        elif fault_type == "worn":
            wear_factor = 0.88 + 0.04 * np.sin(3.0 * theta)
            r = self.root_radius + wear_factor * (r - self.root_radius)

        return r

    def summary(self, torque_nm: float = 15.0, rpm: float = 1200.0, mating_teeth: int = 28) -> dict:
        forces = self.forces_from_torque(torque_nm)
        return {
            "Material": self.material,
            "Teeth (Z)": self.num_teeth,
            "Module (m) [mm]": self.module,
            "Pressure Angle (alpha) [deg]": self.pressure_angle_deg,
            "Pitch Diameter (d) [mm]": round(self.pitch_diameter, 3),
            "Base Diameter (db) [mm]": round(self.base_diameter, 3),
            "Outer Radius (ra) [mm]": round(self.outer_radius, 3),
            "Root Radius (rf) [mm]": round(self.root_radius, 3),
            "Involute inv(alpha)": round(self.involute_function(self.pressure_angle_rad), 5),
            "Min Teeth (Z_min)": round(self.min_teeth_no_undercut(), 2),
            "Undercut Free": self.num_teeth >= self.min_teeth_no_undercut(),
            "Pitch Velocity v [m/s]": round(self.pitch_line_velocity(rpm), 3),
            "Dynamic Factor Kv": round(self.barth_dynamic_factor(rpm), 3),
            "Tangential Load Wt [N]": round(forces["Wt_N"], 2),
            "Lewis Bending Stress [MPa]": round(self.lewis_bending_stress(torque_nm, rpm), 2),
            "Hertzian Contact Stress [MPa]": round(self.hertzian_contact_stress(mating_teeth, torque_nm, rpm), 2),
            "Approx Mass [kg]": round(self.mass_kg(), 4),
        }


class SpurGearNetV2(nn.Module):
    """Residual Multi-Layer Perceptron learning periodic involute gear geometry r(theta)."""

    def __init__(self, in_features: int = 10, hidden_dim: int = 64):
        super().__init__()
        self.input_layer = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.SiLU())
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.act = nn.SiLU()
        self.output_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        h = self.act(h + self.res_block(h))
        return self.output_layer(h)


def encode_angular_features(theta: np.ndarray, num_teeth: int) -> torch.Tensor:
    """Multi-harmonic periodic Fourier features [1, Z, 2Z, 3Z, 4Z] for crisp involute flanks."""
    features = np.column_stack([
        np.sin(theta), np.cos(theta),
        np.sin(num_teeth * theta), np.cos(num_teeth * theta),
        np.sin(2 * num_teeth * theta), np.cos(2 * num_teeth * theta),
        np.sin(3 * num_teeth * theta), np.cos(3 * num_teeth * theta),
        np.sin(4 * num_teeth * theta), np.cos(4 * num_teeth * theta),
    ]).astype(np.float32)
    return torch.from_numpy(features)


def train_gear_network(
    gear: SpurGearParameters,
    epochs: int = 320,
    lr: float = 0.01,
    num_samples: int = 1800,
    seed: int = 42,
    record_snapshots: bool = False,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    theta_train = np.linspace(0, 2 * np.pi, num_samples, endpoint=False)
    r_train = gear.generate_ground_truth_profile(theta_train)

    X_tensor = encode_angular_features(theta_train, gear.num_teeth)
    y_tensor = torch.from_numpy((r_train / gear.outer_radius).astype(np.float32).reshape(-1, 1))

    model = SpurGearNetV2(in_features=X_tensor.shape[1], hidden_dim=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    loss_fn = nn.MSELoss()

    loss_history = []
    snapshots = []
    snap_epochs = set(np.linspace(0, epochs - 1, 22, dtype=int))

    for ep in range(epochs):
        optimizer.zero_grad()
        pred = model(X_tensor)
        loss = loss_fn(pred, y_tensor)
        loss.backward()
        optimizer.step()
        scheduler.step()
        loss_history.append(float(loss.item()))
        if record_snapshots and ep in snap_epochs:
            with torch.no_grad():
                err_mm = np.abs(pred.numpy().flatten() * gear.outer_radius - r_train)
                snapshots.append((ep, err_mm[::9]))

    if record_snapshots:
        return model, loss_history, snapshots
    return model, loss_history
