"""
Comprehensive Unit Tests for SpurGear-DL-360-Kinematics v6.0 (14 Tests)
"""

import os
import sys
import struct
import tempfile
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import torch
from gear_model import SpurGearParameters, encode_angular_features, train_gear_network
from optimizer import optimize_spur_gear_pair
from cad_export import export_gear_dxf, export_gear_stl, export_helical_gear_stl
from vibration_fault_detector import VibrationFFTCNN, generate_synthetic_fft_dataset
from helical_bevel_gears import HelicalGearParameters, BevelGearParameters
from pdf_report import generate_pdf_design_report
from engineering_suite import (
    backlash_and_tolerance,
    shaft_key_bearing_calculator,
    multistage_gear_train,
    fatigue_life_estimator,
    thermal_and_lubrication,
)
from data_export import collect_full_engineering_results, export_results_to_csv, export_results_to_excel
from visualizations_v6 import export_interactive_3d_html
from cli import load_yaml_config


def test_hand_calculated_lewis_and_hertz_stress():
    gear = SpurGearParameters(num_teeth=20, module=2.0, pressure_angle_deg=20.0, face_width=10.0, material="AISI 4140 Steel")
    assert np.isclose(gear.lewis_bending_stress(10.0, 1000.0), 99.0504, rtol=1e-3)
    assert np.isclose(gear.hertzian_contact_stress(40, 10.0, 1000.0), 749.2571, rtol=1e-3)


def test_exact_involute_profile_properties():
    gear = SpurGearParameters(num_teeth=18, module=2.5, pressure_angle_deg=20.0)
    x_inv, y_inv = gear.involute_flank_xy(n_pts=100)
    r_inv = np.hypot(x_inv, y_inv)
    assert np.isclose(r_inv[0], gear.base_radius, rtol=1e-5)
    assert np.isclose(r_inv[-1], gear.outer_radius, rtol=1e-5)
    r_check = gear.generate_ground_truth_profile(np.array([0.0, np.pi / gear.num_teeth, np.pi / (2.0 * gear.num_teeth)]))
    assert np.isclose(r_check[0], gear.outer_radius, rtol=1e-6)
    assert np.isclose(r_check[1], gear.root_radius, rtol=1e-6)
    assert np.isclose(r_check[2], gear.pitch_radius, rtol=1e-3)


def test_undercut_limit_and_contact_ratio():
    pinion = SpurGearParameters(num_teeth=18, module=2.5)
    driven = SpurGearParameters(num_teeth=28, module=2.5)
    assert pinion.num_teeth >= pinion.min_teeth_no_undercut()
    assert pinion.contact_ratio_with(driven) > 1.4


def test_neural_network_convergence():
    gear = SpurGearParameters(num_teeth=18, module=2.0)
    model, losses = train_gear_network(gear, epochs=100, num_samples=500)
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.005


def test_gear_design_optimizer():
    best, feasible = optimize_spur_gear_pair(torque_nm=25.0, rpm=1200.0, gear_ratio=2.0, min_sf_bend=1.5, min_sf_contact=1.2)
    assert best is not None and best["z1"] >= 18 and best["sf_bend"] >= 1.5 and best["sf_contact"] >= 1.2


def test_cad_dxf_and_stl_exports():
    gear = SpurGearParameters(num_teeth=18, module=2.5, face_width=12.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        dxf_p = export_gear_dxf(gear, os.path.join(tmpdir, "test.dxf"), n_pts=180)
        stl_p = export_gear_stl(gear, os.path.join(tmpdir, "test.stl"), n_pts=120)
        h_stl_p = export_helical_gear_stl(18, 2.5, 15.0, 12.0, os.path.join(tmpdir, "helical.stl"), n_pts=90, n_layers=6)
        assert "POLYLINE" in open(dxf_p).read()
        for p, expected_tris in [(stl_p, (120 + 4) * 8), (h_stl_p, (90 + 4) * (6 * 4 + 4))]:
            data = open(p, "rb").read()
            assert struct.unpack("<I", data[80:84])[0] == expected_tris


def test_vibration_fft_cnn():
    X, y, classes = generate_synthetic_fft_dataset(samples_per_class=6, num_teeth=18, rpm=1200.0)
    assert len(classes) == 3
    assert VibrationFFTCNN(num_classes=3)(torch.from_numpy(X)).shape == (18, 3)


def test_helical_and_bevel_gear_models():
    hg = HelicalGearParameters(num_teeth=18, normal_module=2.5, helix_angle_deg=15.0, face_width=16.0)
    assert hg.virtual_teeth > hg.num_teeth and hg.forces_from_torque(20.0)["Wa_Axial_N"] > 0.0
    bg = BevelGearParameters(pinion_teeth=18, gear_teeth=36, outer_module=2.5, face_width=14.0)
    assert np.isclose(bg.pitch_cone_angle_1_deg + bg.pitch_cone_angle_2_deg, 90.0)


def test_pdf_design_report_generation():
    gear = SpurGearParameters(num_teeth=18, module=2.5, face_width=12.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_pdf = generate_pdf_design_report(gear, 28, 15.0, 1200.0, os.path.join(tmpdir, "report.pdf"))
        assert open(out_pdf, "rb").read(4) == b"%PDF"


def test_backlash_and_tolerance():
    g1 = SpurGearParameters(num_teeth=18, module=2.5)
    g2 = SpurGearParameters(num_teeth=28, module=2.5)
    res = backlash_and_tolerance(g1, g2, quality_grade=7)
    assert 0.0 < res["Recommended Backlash jt_min [mm]"] < res["Recommended Backlash jt_max [mm]"]
    assert res["Tooth Thickness Lower Dev Esi [mm]"] < res["Tooth Thickness Upper Dev Esn [mm]"] < 0.0


def test_shaft_key_bearing_calculator():
    g1 = SpurGearParameters(num_teeth=18, module=2.5, face_width=12.0)
    res = shaft_key_bearing_calculator(g1, torque_nm=20.0, rpm=1200.0)
    assert res["Recommended Shaft Dia [mm]"] >= res["Min Required Shaft Dia [mm]"]
    assert res["Key Shear Safety Factor"] > 1.0
    assert res["Bearing L10h Life [hours]"] > 0.0


def test_multistage_gear_train():
    res2 = multistage_gear_train([(18, 54, 2.0), (18, 45, 2.5)], input_rpm=1500.0, input_torque_nm=15.0)
    assert np.isclose(res2["Overall Gear Ratio"], 7.5, rtol=1e-3)
    assert 90.0 < res2["Overall Efficiency [%]"] < 100.0
    res3 = multistage_gear_train([(18, 36, 2.0), (18, 36, 2.5), (18, 36, 3.0)])
    assert np.isclose(res3["Overall Gear Ratio"], 8.0, rtol=1e-3)


def test_fatigue_and_thermal_lubrication():
    g1 = SpurGearParameters(num_teeth=18, module=2.5, face_width=12.0)
    g2 = SpurGearParameters(num_teeth=28, module=2.5, face_width=12.0)
    fat = fatigue_life_estimator(g1, 28, torque_nm=15.0, rpm=1200.0)
    assert "Infinite" in fat["Governing Fatigue Life"]
    fat_high = fatigue_life_estimator(g1, 28, torque_nm=80.0, rpm=1200.0)
    assert fat_high["Governing Cycles"] != "Infinite"
    thm = thermal_and_lubrication(g1, g2, torque_nm=15.0, rpm=1200.0)
    assert thm["Estimated Oil Temp [°C]"] > 25.0
    assert "ISO VG" in thm["Recommended Oil Grade"]


def test_excel_csv_yaml_and_interactive_html():
    g1 = SpurGearParameters(num_teeth=18, module=2.5, face_width=12.0)
    res = collect_full_engineering_results(g1, 28, 15.0, 1200.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        x_p = export_results_to_excel(res, os.path.join(tmpdir, "out.xlsx"))
        c_p = export_results_to_csv(res, os.path.join(tmpdir, "out.csv"))
        h_p = export_interactive_3d_html(g1, os.path.join(tmpdir, "3d.html"))
        assert os.path.getsize(x_p) > 3000
        assert "Backlash_Tolerance" in open(c_p).read()
        assert "plotly" in open(h_p).read().lower()
    cfg = load_yaml_config(os.path.abspath(os.path.join(os.path.dirname(__file__), "config.yaml")))
    assert cfg["gear"]["pinion_teeth"] == 18
