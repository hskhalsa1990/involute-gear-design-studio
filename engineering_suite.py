"""
Extended Mechanical Engineering Suite (v6.0):
  1. Backlash & Manufacturing Tolerances (approximate, not a standard rating)
  2. Shaft Diameter (von Mises/ASME), DIN 6885 Key & Bearing L10 Life Calculator
  3. Multi-Stage Gear Train Designer (2-stage & 3-stage ratio, torque, efficiency)
  4. Fatigue Life Estimator (S-N Basquin curves for bending & contact cycles/hours)
  5. Thermal & Lubrication Calculator (friction power loss, oil temp, ISO VG recommendation)
"""

import numpy as np
from gear_model import SpurGearParameters


def backlash_and_tolerance(gear: SpurGearParameters, mating_gear: SpurGearParameters, quality_grade: int = 7) -> dict:
    """
    Estimate recommended operating circular backlash and manufacturing tolerances.
    Quality grade Q5 (precision) to Q10 (commercial) using approximate empirical scaling (not DIN/ISO table values).
    """
    C = gear.pitch_radius + mating_gear.pitch_radius
    m = gear.module
    # Recommended operating circular backlash jt [mm] (approximate empirical range)
    jt_min = round(0.03 * m + 0.0005 * C, 4)
    jt_max = round(0.06 * m + 0.0012 * C, 4)

    # Approximate grade multiplier (2^((Q-5)/2))
    q_factor = 2.0 ** ((quality_grade - 5) / 2.0)
    single_pitch_tol_um = round((3.55 * (m ** 0.5) + 0.355 * (gear.pitch_diameter ** 0.5) + 5.0) * q_factor, 1)
    total_runout_tol_um = round(single_pitch_tol_um * 2.2, 1)
    center_dist_tol_mm = round((0.015 + 0.0003 * C) * (q_factor ** 0.6), 4)

    # Tooth thickness allowance (split equally across both mating gears)
    esn_upper_mm = round(-jt_min / 2.0, 4)
    esi_lower_mm = round(-jt_max / 2.0, 4)

    return {
        "Quality Grade": f"Q{quality_grade} (approximate)",
        "Center Distance C [mm]": round(C, 3),
        "Center Distance Tolerance [mm]": f"±{center_dist_tol_mm}",
        "Recommended Backlash jt_min [mm]": jt_min,
        "Recommended Backlash jt_max [mm]": jt_max,
        "Tooth Thickness Upper Dev Esn [mm]": esn_upper_mm,
        "Tooth Thickness Lower Dev Esi [mm]": esi_lower_mm,
        "Single Pitch Tolerance fpt [µm]": single_pitch_tol_um,
        "Total Radial Runout Fr [µm]": total_runout_tol_um,
    }


def din6885_key(shaft_d_mm: float) -> tuple:
    """Return (width b, height h, hub keyway depth t2) in mm for a shaft diameter."""
    table = [(8, 2, 2, 1.0), (10, 3, 3, 1.4), (12, 4, 4, 1.8), (17, 5, 5, 2.3), (22, 6, 6, 2.8),
             (30, 8, 7, 3.3), (38, 10, 8, 3.3), (44, 12, 8, 3.3), (50, 14, 9, 3.8), (58, 16, 10, 4.3),
             (65, 18, 11, 4.4), (75, 20, 12, 4.9), (85, 22, 14, 5.4), (95, 25, 14, 5.4), (110, 28, 16, 6.4)]
    for d_max, b, h, t2 in table:
        if shaft_d_mm <= d_max:
            return float(b), float(h), float(t2)
    raise ValueError(f"Shaft diameter {shaft_d_mm} mm is outside the key table (max 110 mm)")


def shaft_key_bearing_calculator(
    gear: SpurGearParameters,
    torque_nm: float = 15.0,
    rpm: float = 1200.0,
    shaft_span_mm: float = 120.0,
    shaft_yield_mpa: float = 450.0,
    safety_factor: float = 2.0,
    bearing_dynamic_C_kn: float = 19.5,
) -> dict:
    """
    Size the drive shaft, parallel key (DIN 6885), and rolling ball bearing L10 life
    from spur gear tooth loads (Wt, Wr) assuming a centrally mounted gear between two bearings.
    """
    forces = gear.forces_from_torque(torque_nm)
    wt, wr = forces["Wt_N"], forces["Wr_N"]
    f_res = np.hypot(wt, wr)  # Resultant radial load [N]

    # Max bending moment at mid-span M = F_res * L / 4 [N-mm]
    M_nmm = f_res * shaft_span_mm / 4.0
    T_nmm = torque_nm * 1000.0

    # ASME / von Mises equivalent shaft diameter: d = [ (32*n)/(pi*Sy) * sqrt(M^2 + 0.75*T^2) ]^(1/3)
    eq_moment = np.sqrt(M_nmm ** 2 + 0.75 * (T_nmm ** 2))
    d_min_mm = ((32.0 * safety_factor / (np.pi * shaft_yield_mpa)) * eq_moment) ** (1.0 / 3.0)

    # Standard metric shaft diameters [mm]
    std_shafts = [10, 12, 15, 17, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
    d_std = next((s for s in std_shafts if s >= d_min_mm), int(np.ceil(d_min_mm / 5.0) * 5))

    # DIN 6885 parallel key cross-section (b x h) and hub keyway depth t2
    bk, hk, _ = din6885_key(d_std)

    # Key tangential force at shaft surface
    f_key = (2.0 * T_nmm) / d_std
    tau_allow = 0.577 * shaft_yield_mpa / safety_factor
    sigma_c_allow = shaft_yield_mpa / safety_factor
    l_shear = f_key / (bk * tau_allow)
    l_crush = (2.0 * f_key) / (hk * sigma_c_allow)
    key_len_mm = max(round(max(l_shear, l_crush), 1), round(gear.face_width * 0.9, 1))
    key_sf_shear = (0.577 * shaft_yield_mpa) / (f_key / (bk * key_len_mm))
    key_sf_crush = shaft_yield_mpa / ((2.0 * f_key) / (hk * key_len_mm))

    # Ball bearing L10 life (each bearing takes F_res / 2)
    P_kn = max((f_res / 2.0) / 1000.0, 0.05)
    L10_mrev = (bearing_dynamic_C_kn / P_kn) ** 3.0
    L10_hours = (L10_mrev * 1e6) / (60.0 * max(rpm, 1.0))

    return {
        "Resultant Gear Force [N]": round(float(f_res), 1),
        "Max Bending Moment [N·m]": round(float(M_nmm / 1000.0), 2),
        "Min Required Shaft Dia [mm]": round(float(d_min_mm), 2),
        "Recommended Shaft Dia [mm]": int(d_std),
        "DIN 6885 Key (b x h) [mm]": f"{bk:.0f} x {hk:.0f}",
        "Recommended Key Length [mm]": float(key_len_mm),
        "Key Shear Safety Factor": round(float(key_sf_shear), 2),
        "Key Crushing Safety Factor": round(float(key_sf_crush), 2),
        "Bearing Radial Load [kN]": round(float(P_kn), 3),
        "Bearing Dynamic Rating C [kN]": bearing_dynamic_C_kn,
        "Bearing L10 Life [M rev]": round(float(L10_mrev), 1),
        "Bearing L10h Life [hours]": round(float(min(L10_hours, 1e7)), 0),
    }


def multistage_gear_train(
    stages: list = None,
    input_rpm: float = 1500.0,
    input_torque_nm: float = 15.0,
    mesh_eff_per_stage: float = 0.98,
    bearing_eff_per_stage: float = 0.99,
) -> dict:
    """
    Analyze a 2-stage or 3-stage spur gearbox.
    stages: list of tuples (z_pinion, z_gear, module_mm), e.g. [(18, 54, 2.0), (18, 45, 2.5)]
    """
    if stages is None:
        stages = [(18, 54, 2.0), (18, 45, 2.5)]

    stage_eff = mesh_eff_per_stage * bearing_eff_per_stage
    curr_rpm = float(input_rpm)
    curr_torque = float(input_torque_nm)
    total_ratio = 1.0
    total_eff = 1.0
    stage_details = []

    for idx, (zp, zg, mod) in enumerate(stages, start=1):
        i_stage = zg / zp
        c_stage = mod * (zp + zg) / 2.0
        out_rpm = curr_rpm / i_stage
        out_torque = curr_torque * i_stage * stage_eff
        stage_details.append({
            "Stage": idx,
            "Z_pinion": zp,
            "Z_gear": zg,
            "Module [mm]": mod,
            "Stage Ratio": round(i_stage, 3),
            "Center Dist [mm]": round(c_stage, 2),
            "In RPM": round(curr_rpm, 1),
            "Out RPM": round(out_rpm, 1),
            "Out Torque [N·m]": round(out_torque, 2),
            "Stage Eff [%]": round(stage_eff * 100.0, 2),
        })
        total_ratio *= i_stage
        total_eff *= stage_eff
        curr_rpm = out_rpm
        curr_torque = out_torque

    input_power_kw = (2.0 * np.pi * input_rpm * input_torque_nm) / 60000.0
    output_power_kw = input_power_kw * total_eff

    return {
        "Num Stages": len(stages),
        "Overall Gear Ratio": round(total_ratio, 3),
        "Overall Efficiency [%]": round(total_eff * 100.0, 2),
        "Input Power [kW]": round(input_power_kw, 3),
        "Output Power [kW]": round(output_power_kw, 3),
        "Power Loss [W]": round((input_power_kw - output_power_kw) * 1000.0, 1),
        "Output Speed [RPM]": round(curr_rpm, 2),
        "Output Torque [N·m]": round(curr_torque, 2),
        "Stages": stage_details,
    }


def fatigue_life_estimator(
    gear: SpurGearParameters,
    mating_teeth: int = 28,
    torque_nm: float = 15.0,
    rpm: float = 1200.0,
) -> dict:
    """
    Estimate bending & surface contact fatigue life using simplified Basquin S-N relations:
      Bending endurance reference at 10^7 cycles (slope exponent b_bend ~ -0.085)
      Contact endurance reference at 10^7 cycles (slope exponent b_cont ~ -0.056)
    """
    sb = gear.lewis_bending_stress(torque_nm, rpm)
    sh = gear.hertzian_contact_stress(mating_teeth, torque_nm, rpm)
    sb_lim = gear.mat_props["allow_bend_mpa"]
    sh_lim = gear.mat_props["allow_contact_mpa"]

    n_ref = 1e7
    # Bending fatigue cycles
    if sb <= sb_lim:
        n_bend = float("inf")
        h_bend = float("inf")
        bend_status = "Infinite Life (> 10^7 cycles)"
    else:
        n_bend = float(n_ref * ((sb_lim / sb) ** (1.0 / 0.085)))
        h_bend = float(n_bend / (60.0 * max(rpm, 1.0)))
        bend_status = f"Finite (~{n_bend:.2e} cycles)"

    # Contact (pitting) fatigue cycles
    if sh <= sh_lim:
        n_cont = float("inf")
        h_cont = float("inf")
        cont_status = "Infinite Life (> 10^7 cycles)"
    else:
        n_cont = float(n_ref * ((sh_lim / sh) ** (1.0 / 0.056)))
        h_cont = float(n_cont / (60.0 * max(rpm, 1.0)))
        cont_status = f"Finite (~{n_cont:.2e} cycles)"

    gov_cycles = min(n_bend, n_cont)
    gov_hours = min(h_bend, h_cont)
    governing = "Infinite (> 10^7 cycles)" if np.isinf(gov_cycles) else f"{gov_cycles:.2e} cycles ({gov_hours:,.0f} hrs)"

    return {
        "Lewis Stress σb [MPa]": round(sb, 2),
        "Bending Endurance Limit [MPa]": sb_lim,
        "Bending Fatigue Status": bend_status,
        "Hertz Stress σH [MPa]": round(sh, 2),
        "Contact Endurance Limit [MPa]": sh_lim,
        "Contact Fatigue Status": cont_status,
        "Governing Fatigue Life": governing,
        "Governing Cycles": "Infinite" if np.isinf(gov_cycles) else f"{gov_cycles:.2e}",
        "Governing Hours @RPM": "Infinite" if np.isinf(gov_hours) else round(gov_hours, 1),
    }


def thermal_and_lubrication(
    gear: SpurGearParameters,
    mating_gear: SpurGearParameters,
    torque_nm: float = 15.0,
    rpm: float = 1200.0,
    ambient_temp_c: float = 25.0,
    housing_area_m2: float = 0.14,
    friction_coeff: float = 0.05,
) -> dict:
    """
    Estimate gear mesh friction loss, churning/bearing loss, steady-state oil temperature,
    lubrication method, and recommended ISO VG oil grade.
    """
    p_in_w = gear.power_kw(torque_nm, rpm) * 1000.0
    v = gear.pitch_line_velocity(rpm)

    # Approximate mesh friction loss fraction: f_loss = mu * pi * (1/Z1 + 1/Z2)
    mesh_loss_frac = friction_coeff * np.pi * (1.0 / gear.num_teeth + 1.0 / mating_gear.num_teeth)
    p_mesh_w = p_in_w * mesh_loss_frac
    p_aux_w = p_in_w * 0.012  # Bearing & oil churning loss (~1.2%)
    q_total_w = p_mesh_w + p_aux_w
    eff_pct = (1.0 - (q_total_w / max(p_in_w, 1e-6))) * 100.0

    # Natural convection heat transfer h ~ 15 W/(m^2*K)
    h_conv = 15.0
    delta_t = q_total_w / (h_conv * housing_area_m2)
    oil_temp_c = ambient_temp_c + delta_t

    # Recommend ISO VG viscosity grade based on pitch line velocity v [m/s] & oil temp
    if v < 2.0:
        iso_vg = "ISO VG 320" if oil_temp_c > 70 else "ISO VG 220"
    elif v < 5.0:
        iso_vg = "ISO VG 220" if oil_temp_c > 70 else "ISO VG 150"
    elif v < 12.0:
        iso_vg = "ISO VG 150" if oil_temp_c > 70 else "ISO VG 100"
    else:
        iso_vg = "ISO VG 68"

    lube_method = "Oil Splash / Bath" if v <= 12.0 else "Forced Oil Jet Spray"
    thermal_status = "SAFE (< 85°C)" if oil_temp_c < 85.0 else "COOLING REQUIRED (>= 85°C)"

    return {
        "Input Power [W]": round(p_in_w, 1),
        "Pitch Line Velocity v [m/s]": round(v, 3),
        "Mesh Friction Loss [W]": round(p_mesh_w, 2),
        "Bearing & Churning Loss [W]": round(p_aux_w, 2),
        "Total Heat Generation Q [W]": round(q_total_w, 2),
        "Estimated Mesh Efficiency [%]": round(eff_pct, 2),
        "Estimated Oil Temp [°C]": round(oil_temp_c, 1),
        "Thermal Status": thermal_status,
        "Recommended Oil Grade": iso_vg,
        "Lubrication Method": lube_method,
    }
