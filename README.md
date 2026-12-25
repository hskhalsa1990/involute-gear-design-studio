# ⚙️ SpurGear-DL-360-Kinematics (v7.0 — Full Engineering, Visual & Software Suite)

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B.svg)](app.py)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](Dockerfile)
[![CI](https://img.shields.io/badge/GitHub%20Actions-14%20Tests%20%2B%20Pages-2088FF.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Mechanical Engineering, CAD Export, Interactive 3D Visualization, and Deep Learning** platform in Python built on **exact involute tooth profiles** ($Z \ge 18$, undercut-free) and **simplified Lewis/Hertz** stress equations.

> **Transparency & Scope Note:** Stress formulas use **simplified Lewis/Hertz** models (not full ISO 6336 / AGMA 2001 rating standards). The tooth stress colour map (`stress_colour_map_illustrative.png`) is an **illustrative analytical visualization — NOT Finite Element Analysis (FEA)**. Both 1D-CNN fault classifiers (radial profile & Vibration+FFT) are trained and tested on **synthetically simulated datasets**.

---

## ✨ Complete Feature Matrix (v1.0 → v6.0)

### 🔧 Engineering Features
* **Exact Involute Spur, Helical & Straight Bevel Gears** (`gear_model.py`, `helical_bevel_gears.py`)
* **Backlash & Manufacturing Tolerances** (`engineering_suite.py`): Approximate (not DIN/ISO table values) circular backlash ($j_{t,\min}, j_{t,\max}$), tooth thickness deviations ($E_{sn}, E_{si}$), center distance tolerance ($\pm\Delta C$), pitch & runout tolerances ($f_{pt}, F_r$).
* **Shaft, DIN 6885 Key & Bearing $L_{10}$ Calculator** (`engineering_suite.py`): Combined bending + torsion ASME/von Mises shaft diameter, key shear/crushing safety factors, and ball bearing $L_{10}$ / $L_{10h}$ life.
* **Multi-Stage Gear Train Designer** (`engineering_suite.py`): 2-stage and 3-stage gearbox overall ratio, intermediate speeds/torques, center distances, and overall efficiency.
* **Fatigue Life Estimator** (`engineering_suite.py`): Basquin S-N estimates for bending & pitting cycles/hours.
* **Thermal & Lubrication Calculator** (`engineering_suite.py`): Mesh friction + churning heat generation $Q$ [W], steady-state oil temperature, splash vs. jet lubrication, and **ISO VG oil viscosity grade recommendation**.
* **Lightest Safe Gear Pair Optimizer** (`optimizer.py`): Searches standard modules, undercut-free tooth counts ($Z_1 \ge 18$), face widths, and 4 materials.

### 🎨 Visual Features
* **Interactive Browser 3D Viewer** (`interactive_3d_gear.html` & `app.py`): Rotate and zoom the exact involute 3D gear smoothly in any browser via Plotly `Mesh3d`.
* **Illustrative Tooth Stress Colour Map (Not FEA)** (`stress_colour_map_illustrative.png`): Highlights root fillet bending and pitch-point contact stress hotspots.
* **Contact Point & Force Arrows Animation** (`contact_point_forces.gif`): Animated meshing pair showing the $20^\circ$ path of contact, moving contact point, and live $W_t, W_r, W_n$ vectors.
* **2D & 3D 360° Rotational GIFs, 3D Meshing Assembly, 3D Stress Surfaces & 3D Material Comparison Chart**.

### 💻 Software & DevOps Features
* **YAML Config + CLI Runner** (`config.yaml`, `cli.py`): Run the entire analysis & export pipeline with `python cli.py --config config.yaml`.
* **One-Click Excel (`.xlsx`) & CSV (`.csv`) Export** (`data_export.py`): Multi-sheet formatted Excel workbook + flat CSV pre-exported in the project folder.
* **AutoCAD DXF, 3D-Printable Binary STL & Automated PDF Report** (`cad_export.py`, `pdf_report.py`).
* **Interactive 8-Tab Streamlit Web App** (`app.py`).
* **Docker & GitHub Pages** (`Dockerfile`, `docker-compose.yml`, `index.html`, `.github/workflows/pages.yml`).
* **14 Automated Pytest Unit Tests** (`test_gear_model.py`, including hand-calculated Lewis & Hertz stress verification).

---

## 🎯 New v6.0 Visual Previews

| Illustrative Tooth Stress Map (Not FEA) | Meshing Contact Point & Force Arrows |
| :---: | :---: |
| ![Illustrative Stress Map](stress_colour_map_illustrative.png) | ![Contact Point Forces](contact_point_forces.gif) |

---

## 💻 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run full design pipeline from YAML config (generates Excel, CSV, DXF, STL, 3D HTML, PDF)
python cli.py --config config.yaml

# 3. Launch Interactive Streamlit Studio
streamlit run app.py

# 4. Or launch with Docker
docker compose up --build

# 5. Run all 14 automated unit tests
pytest -v test_gear_model.py
```

Released under the [MIT License](LICENSE).

## v7.0

- Shaft bore with DIN 6885 keyway in DXF and STL files (nominal size; add print or machining clearance yourself)
- Helical tooth depth now follows the normal module
- English / Punjabi labels in the Streamlit app
- Docker healthcheck fix, tolerance values marked approximate
