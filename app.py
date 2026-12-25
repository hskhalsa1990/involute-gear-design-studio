"""
SpurGear-DL-360-Kinematics (v6.0) — Interactive Streamlit Engineering Web App
Run locally: streamlit run app.py  |  Or Docker: docker compose up
"""

import os
import sys
import tempfile
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gear_model import MATERIAL_DB, SpurGearParameters
from optimizer import optimize_spur_gear_pair
from cad_export import export_gear_dxf, export_gear_stl, export_helical_gear_stl
from helical_bevel_gears import HelicalGearParameters, BevelGearParameters
from vibration_fault_detector import simulate_gear_vibration_signal, compute_fft_spectrum
from pdf_report import generate_pdf_design_report
from engineering_suite import (
    backlash_and_tolerance,
    shaft_key_bearing_calculator,
    multistage_gear_train,
    fatigue_life_estimator,
    thermal_and_lubrication,
)
from visualizations_v6 import build_plotly_3d_gear_figure, generate_illustrative_stress_map
from data_export import collect_full_engineering_results, export_results_to_csv, export_results_to_excel

st.set_page_config(page_title="Gear Engineering & DL Studio (v6.0)", page_icon="⚙️", layout="wide")
st.title("⚙️ SpurGear-DL-360-Kinematics — Engineering & DL Studio (v6.0)")
st.caption("Exact Involute • Backlash & Tolerances • Shaft/Key/Bearing • Multi-Stage Gearbox • Fatigue & Thermal • Interactive 3D • Excel/CSV/CAD/PDF")

# Sidebar live sliders
st.sidebar.header(T("🔧 Live Gear Parameters", "🔧 ਗਿਅਰ ਦੇ ਮਾਪ"))
lang = st.sidebar.radio("Language / ਭਾਸ਼ਾ", ["English", "ਪੰਜਾਬੀ"], horizontal=True)


def T(en: str, pa: str) -> str:
    return pa if lang == "ਪੰਜਾਬੀ" else en


material = st.sidebar.selectbox(T("Material", "ਮਟੀਰੀਅਲ"), list(MATERIAL_DB.keys()), index=0)
z1 = st.sidebar.slider(T("Pinion Teeth (Z1)", "ਛੋਟੇ ਗਿਅਰ ਦੇ ਦੰਦ (Z1)"), 14, 40, 18, 1)
z2 = st.sidebar.slider(T("Driven Gear Teeth (Z2)", "ਵੱਡੇ ਗਿਅਰ ਦੇ ਦੰਦ (Z2)"), 18, 72, 28, 1)
module = st.sidebar.select_slider(T("Module m [mm]", "ਮੋਡੀਊਲ m [mm]"), options=[1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0], value=2.5)
face_width = st.sidebar.slider(T("Face Width b [mm]", "ਦੰਦ ਦੀ ਚੌੜਾਈ b [mm]"), 6.0, 50.0, 12.0, 1.0)
torque_nm = st.sidebar.slider(T("Input Torque T [N·m]", "ਇਨਪੁੱਟ ਟਾਰਕ T [N·m]"), 1.0, 100.0, 15.0, 1.0)
rpm = st.sidebar.slider(T("Pinion Speed N [RPM]", "ਸਪੀਡ N [RPM]"), 100, 4000, 1200, 100)
quality_grade = st.sidebar.slider(T("ISO/DIN Quality Grade", "ਕੁਆਲਿਟੀ ਗ੍ਰੇਡ (ਅੰਦਾਜ਼ਨ)"), 5, 10, 7, 1)
shaft_span = st.sidebar.slider(T("Bearing Span L [mm]", "ਬੇਅਰਿੰਗਾਂ ਵਿਚਲੀ ਦੂਰੀ L [mm]"), 60.0, 300.0, 120.0, 10.0)
min_sf_b = st.sidebar.number_input(T("Min Bending SF", "ਘੱਟੋ-ਘੱਟ ਬੈਂਡਿੰਗ SF"), 1.0, 5.0, 1.5, 0.1)
min_sf_c = st.sidebar.number_input(T("Min Contact SF", "ਘੱਟੋ-ਘੱਟ ਕਾਂਟੈਕਟ SF"), 1.0, 5.0, 1.2, 0.1)

gear = SpurGearParameters(num_teeth=z1, module=module, face_width=face_width, material=material)
mating = SpurGearParameters(num_teeth=z2, module=module, face_width=face_width, material=material)
sb = gear.lewis_bending_stress(torque_nm, rpm)
sh = gear.hertzian_contact_stress(z2, torque_nm, rpm)
sf_b = gear.mat_props["allow_bend_mpa"] / sb
sf_c = gear.mat_props["allow_contact_mpa"] / sh
cr = gear.contact_ratio_with(mating)

tabs = st.tabs([
    T("📐 Live 2D & 3D Viewer", "📐 2D ਤੇ 3D ਵਿਊ"),
    T("🔥 Stress Map (Illustrative)", "🔥 ਸਟ੍ਰੈੱਸ ਨਕਸ਼ਾ (ਸਮਝਾਉਣ ਲਈ)"),
    T("🛠️ Backlash, Shaft & Bearing", "🛠️ ਬੈਕਲੈਸ਼, ਸ਼ਾਫਟ ਤੇ ਬੇਅਰਿੰਗ"),
    T("⚙️ Multi-Stage, Fatigue & Thermal", "⚙️ ਮਲਟੀ-ਸਟੇਜ, ਫਟੀਗ ਤੇ ਗਰਮੀ"),
    T("🎯 Optimizer", "🎯 ਆਪਟੀਮਾਈਜ਼ਰ"),
    T("🔩 Helical & Bevel", "🔩 ਹੈਲੀਕਲ ਤੇ ਬੈਵਲ"),
    T("📈 Vibration FFT", "📈 ਵਾਈਬ੍ਰੇਸ਼ਨ FFT"),
    T("📦 Exports (CAD / Excel / PDF)", "📦 ਫ਼ਾਈਲਾਂ ਡਾਊਨਲੋਡ"),
])

with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lewis Bending σb", f"{sb:.1f} MPa", f"SF: {sf_b:.2f}x", delta_color="normal" if sf_b >= min_sf_b else "inverse")
    c2.metric("Hertz Contact σH", f"{sh:.1f} MPa", f"SF: {sf_c:.2f}x", delta_color="normal" if sf_c >= min_sf_c else "inverse")
    c3.metric("Contact Ratio εα", f"{cr:.3f}", "PASS" if cr >= 1.2 else "LOW")
    c4.metric("Undercut Check", "SAFE" if z1 >= gear.min_teeth_no_undercut() else "RISK", f"Z_min={gear.min_teeth_no_undercut():.1f}")

    st.subheader(T("🧊 Interactive 3D Involute Gear (Drag to Rotate, Scroll to Zoom)", "🧊 3D ਗਿਅਰ (ਘੁਮਾਉਣ ਲਈ drag, zoom ਲਈ scroll)"))
    st.plotly_chart(build_plotly_3d_gear_figure(gear, n_pts=200), use_container_width=True)

with tabs[1]:
    st.subheader(T("🔥 Illustrative Tooth Stress Colour Map (Analytical — Not FEA)", "🔥 ਦੰਦ ਦਾ ਸਟ੍ਰੈੱਸ ਨਕਸ਼ਾ (FEA ਨਹੀਂ)"))
    st.warning(T("This colour map is an illustrative analytical visualization scaled to simplified Lewis/Hertz values — it is NOT a Finite Element Analysis (FEA).", "ਇਹ ਰੰਗਦਾਰ ਨਕਸ਼ਾ ਸਿਰਫ਼ ਸਮਝਾਉਣ ਲਈ ਹੈ, ਇਹ FEA ਨਹੀਂ ਹੈ।"))
    with tempfile.TemporaryDirectory() as tmpdir:
        img_p = generate_illustrative_stress_map(gear, z2, torque_nm, rpm, tmpdir)
        st.image(img_p, use_container_width=True)

with tabs[2]:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(T("📏 Backlash & Manufacturing Tolerances", "📏 ਬੈਕਲੈਸ਼ ਤੇ ਟੌਲਰੈਂਸ"))
        st.json(backlash_and_tolerance(gear, mating, quality_grade=quality_grade))
    with col_b:
        st.subheader(T("🔩 Shaft, DIN 6885 Key & Bearing L10 Life", "🔩 ਸ਼ਾਫਟ, ਚਾਬੀ ਤੇ ਬੇਅਰਿੰਗ ਉਮਰ"))
        st.json(shaft_key_bearing_calculator(gear, torque_nm=torque_nm, rpm=rpm, shaft_span_mm=shaft_span))

with tabs[3]:
    st.subheader(T("⚙️ Multi-Stage Gearbox Designer (2 or 3 Stages)", "⚙️ ਗਿਅਰਬਾਕਸ (2 ਜਾਂ 3 ਸਟੇਜ)"))
    n_stages = st.radio(T("Number of Stages", "ਕਿੰਨੀਆਂ ਸਟੇਜਾਂ"), [2, 3], horizontal=True)
    stages = [(z1, z2, module), (18, 42, round(module * 1.2, 2))]
    if n_stages == 3:
        stages.append((18, 36, round(module * 1.5, 2)))
    ms_res = multistage_gear_train(stages=stages, input_rpm=rpm, input_torque_nm=torque_nm)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(T("Overall Ratio", "ਕੁੱਲ ਰੇਸ਼ੋ"), f"{ms_res['Overall Gear Ratio']:.2f}:1")
    m2.metric(T("Overall Efficiency", "ਕੁੱਲ ਕੁਸ਼ਲਤਾ"), f"{ms_res['Overall Efficiency [%]']:.2f}%")
    m3.metric(T("Output Speed", "ਆਊਟਪੁੱਟ ਸਪੀਡ"), f"{ms_res['Output Speed [RPM]']:.1f} RPM")
    m4.metric(T("Output Torque", "ਆਊਟਪੁੱਟ ਟਾਰਕ"), f"{ms_res['Output Torque [N·m]']:.1f} N·m")
    st.dataframe(ms_res["Stages"], use_container_width=True)

    f_col, t_col = st.columns(2)
    with f_col:
        st.subheader(T("⏳ Fatigue Life Estimator (Basquin S-N)", "⏳ ਫਟੀਗ ਉਮਰ ਦਾ ਅੰਦਾਜ਼ਾ"))
        st.json(fatigue_life_estimator(gear, z2, torque_nm, rpm))
    with t_col:
        st.subheader(T("🌡️ Thermal & Lubrication Recommendation", "🌡️ ਗਰਮੀ ਤੇ ਤੇਲ ਦੀ ਸਿਫ਼ਾਰਸ਼"))
        st.json(thermal_and_lubrication(gear, mating, torque_nm, rpm))

with tabs[4]:
    st.subheader(T("🎯 Lightest Safe Gear Pair Optimizer", "🎯 ਸਭ ਤੋਂ ਹਲਕਾ ਸੁਰੱਖਿਅਤ ਗਿਅਰ"))
    oc1, oc2, oc3 = st.columns(3)
    opt_t = oc1.number_input(T("Target Torque [N·m]", "ਲੋੜੀਂਦਾ ਟਾਰਕ [N·m]"), value=float(torque_nm), min_value=1.0, max_value=500.0)
    opt_rpm = oc2.number_input(T("Target RPM", "ਲੋੜੀਂਦੀ RPM"), value=float(rpm), min_value=50.0, max_value=10000.0)
    opt_ratio = oc3.number_input(T("Target Ratio", "ਲੋੜੀਂਦੀ ਰੇਸ਼ੋ"), value=2.0, min_value=1.0, max_value=6.0, step=0.25)
    if st.button(T("🚀 Find Lightest Safe Design", "🚀 ਡਿਜ਼ਾਈਨ ਲੱਭੋ"), type="primary"):
        best, all_feas = optimize_spur_gear_pair(opt_t, opt_rpm, opt_ratio, min_sf_b, min_sf_c)
        if best:
            st.success(f"Lightest Safe: {best['material']} | Z1={best['z1']}, Z2={best['z2']}, m={best['module_mm']}mm, b={best['face_width_mm']}mm | Mass={best['total_mass_g']} g")
            st.dataframe(all_feas[:15], use_container_width=True)
        else:
            st.error(T("No feasible design found.", "ਕੋਈ ਸੁਰੱਖਿਅਤ ਡਿਜ਼ਾਈਨ ਨਹੀਂ ਮਿਲਿਆ।"))

with tabs[5]:
    hc, bc = st.columns(2)
    with hc:
        st.subheader(T("Helical Gear", "ਹੈਲੀਕਲ ਗਿਅਰ"))
        helix_deg = st.slider(T("Helix Angle β [deg]", "ਹੈਲਿਕਸ ਕੋਣ β [deg]"), 5.0, 35.0, 15.0, 1.0)
        st.json(HelicalGearParameters(z1, module, helix_deg, 20.0, face_width, material).summary(torque_nm, rpm, z2))
    with bc:
        st.subheader(T("Straight Bevel Gear (90°)", "ਸਿੱਧਾ ਬੈਵਲ ਗਿਅਰ (90°)"))
        st.json(BevelGearParameters(z1, z2, module, 20.0, face_width, material).summary(torque_nm, rpm))

with tabs[6]:
    st.subheader(T("📈 Synthetic Vibration Signal & FFT Spectrum", "📈 ਵਾਈਬ੍ਰੇਸ਼ਨ ਸਿਗਨਲ ਤੇ FFT (ਨਕਲੀ ਡਾਟਾ)"))
    fault_sel = st.radio(T("Simulated Condition", "ਗਿਅਰ ਦੀ ਹਾਲਤ"), ["healthy", "chipped", "worn"], horizontal=True)
    t_sig, sig, _, f_gmf = simulate_gear_vibration_signal(fault_sel, num_teeth=z1, rpm=rpm)
    freqs, mag = compute_fft_spectrum(sig)
    fig_v, (ax_t, ax_f) = plt.subplots(1, 2, figsize=(12, 4.0), facecolor="#0f172a")
    for ax in (ax_t, ax_f):
        ax.set_facecolor("#0f172a"); ax.tick_params(colors="#94a3b8"); ax.grid(True, color="#1e293b", linestyle="--")
    ax_t.plot(t_sig * 1000.0, sig, color="#38bdf8", lw=0.9); ax_t.set_xlim(0, 100); ax_t.set_title("Time-Domain Vibration", color="white")
    ax_f.plot(freqs, mag, color="#f43f5e", lw=1.2); ax_f.axvline(f_gmf, color="#22c55e", ls="--", label=f"GMF={f_gmf:.0f} Hz")
    ax_f.set_xlim(0, min(2000, f_gmf * 3.8)); ax_f.set_title("FFT Spectrum", color="white"); ax_f.legend()
    st.pyplot(fig_v); plt.close(fig_v)

with tabs[7]:
    st.subheader(T("📦 One-Click Exports: Excel, CSV, AutoCAD DXF, 3D STL & PDF Report", "📦 Excel, CSV, DXF, STL ਤੇ PDF ਡਾਊਨਲੋਡ"))
    results = collect_full_engineering_results(gear, z2, torque_nm, rpm, quality_grade, shaft_span)
    with tempfile.TemporaryDirectory() as tmpdir:
        xlsx_p = export_results_to_excel(results, os.path.join(tmpdir, "gear_results.xlsx"))
        csv_p = export_results_to_csv(results, os.path.join(tmpdir, "gear_results.csv"))
        try:
            dxf_p = export_gear_dxf(gear, os.path.join(tmpdir, f"spur_Z{z1}_m{module}.dxf"), torque_nm=torque_nm)
            stl_p = export_gear_stl(gear, os.path.join(tmpdir, f"spur_Z{z1}_m{module}.stl"), torque_nm=torque_nm)
        except ValueError as err:
            dxf_p = stl_p = None
            st.warning(str(err))
        pdf_p = generate_pdf_design_report(gear, z2, torque_nm, rpm, os.path.join(tmpdir, "gear_report.pdf"), min_sf_b, min_sf_c)

        e1, e2, e3, e4, e5 = st.columns(5)
        e1.download_button("📊 Excel (.xlsx)", open(xlsx_p, "rb").read(), "gear_analysis_results.xlsx")
        e2.download_button("📄 CSV (.csv)", open(csv_p, "rb").read(), "gear_analysis_results.csv")
        if stl_p:
            e3.download_button("📐 AutoCAD DXF", open(dxf_p, "rb").read(), f"spur_Z{z1}_m{module}.dxf")
        if stl_p:
            e4.download_button("🧊 3D Print STL", open(stl_p, "rb").read(), f"spur_Z{z1}_m{module}.stl")
        e5.download_button("📑 PDF Report", open(pdf_p, "rb").read(), "gear_design_report.pdf", mime="application/pdf")
