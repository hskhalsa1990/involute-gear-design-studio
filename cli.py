"""
YAML-Driven Command-Line Interface (v6.0)
Run the entire gear design, engineering calculations, CAD, Excel/CSV, 3D HTML & PDF pipeline
from a single YAML configuration file:
    python cli.py --config config.yaml
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gear_model import SpurGearParameters
from data_export import collect_full_engineering_results, export_results_to_csv, export_results_to_excel
from cad_export import export_gear_dxf, export_gear_stl
from visualizations_v6 import export_interactive_3d_html
from pdf_report import generate_pdf_design_report


def load_yaml_config(filepath: str) -> dict:
    """Load YAML config using PyYAML if available, or a built-in nested YAML parser fallback."""
    try:
        import yaml
        with open(filepath, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        config = {}
        current_section = None
        with open(filepath, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.split("#", 1)[0].rstrip()
                if not line.strip():
                    continue
                if not line.startswith(" ") and line.endswith(":"):
                    current_section = line[:-1].strip()
                    config[current_section] = {}
                elif ":" in line:
                    k, v = line.split(":", 1)
                    k, v = k.strip(), v.strip().strip('"').strip("'")
                    if v.lower() == "true":
                        val = True
                    elif v.lower() == "false":
                        val = False
                    else:
                        try:
                            val = int(v) if "." not in v else float(v)
                        except ValueError:
                            val = v
                    if line.startswith(" ") and current_section is not None:
                        config[current_section][k] = val
                    else:
                        config[k] = val
        return config


def run_from_config(config_path: str) -> dict:
    cfg = load_yaml_config(config_path)
    g_cfg = cfg["gear"]
    op_cfg = cfg["operating"]
    ms_cfg = cfg.get("multistage", {})
    out_cfg = cfg.get("outputs", {})

    export_dir = out_cfg.get("export_dir", "output")
    os.makedirs(export_dir, exist_ok=True)

    gear = SpurGearParameters(
        num_teeth=int(g_cfg["pinion_teeth"]),
        module=float(g_cfg["module_mm"]),
        pressure_angle_deg=float(g_cfg.get("pressure_angle_deg", 20.0)),
        face_width=float(g_cfg["face_width_mm"]),
        material=str(g_cfg.get("material", "AISI 4140 Steel")),
    )
    z2 = int(g_cfg["driven_teeth"])
    torque = float(op_cfg["torque_nm"])
    rpm = float(op_cfg["rpm"])

    stages = [
        (int(ms_cfg.get("stage1_z1", 18)), int(ms_cfg.get("stage1_z2", 54)), float(ms_cfg.get("stage1_module", 2.0))),
        (int(ms_cfg.get("stage2_z1", 18)), int(ms_cfg.get("stage2_z2", 45)), float(ms_cfg.get("stage2_module", 2.5))),
    ]

    results = collect_full_engineering_results(
        gear=gear,
        mating_teeth=z2,
        torque_nm=torque,
        rpm=rpm,
        quality_grade=int(g_cfg.get("quality_grade", 7)),
        shaft_span_mm=float(op_cfg.get("shaft_span_mm", 120.0)),
        stages=stages,
    )

    exported = {}
    if out_cfg.get("export_excel", True):
        exported["excel"] = export_results_to_excel(results, os.path.join(export_dir, "gear_analysis_results.xlsx"))
    if out_cfg.get("export_csv", True):
        exported["csv"] = export_results_to_csv(results, os.path.join(export_dir, "gear_analysis_results.csv"))
    if out_cfg.get("export_dxf", True):
        exported["dxf"] = export_gear_dxf(gear, os.path.join(export_dir, f"spur_gear_Z{gear.num_teeth}_m{gear.module}.dxf"), torque_nm=torque)
    if out_cfg.get("export_stl", True):
        exported["stl"] = export_gear_stl(gear, os.path.join(export_dir, f"spur_gear_Z{gear.num_teeth}_m{gear.module}.stl"), torque_nm=torque)
    if out_cfg.get("export_3d_html", True):
        exported["html_3d"] = export_interactive_3d_html(gear, os.path.join(export_dir, "interactive_3d_gear.html"))
    if out_cfg.get("export_pdf", True):
        base_root = os.path.dirname(os.path.abspath(config_path))
        assets_dir = base_root
        diagrams = [
            os.path.join(assets_dir, "spur_gear_diagnostics.png"),
            os.path.join(assets_dir, "stress_colour_map_illustrative.png"),
            os.path.join(assets_dir, "3d_stress_surface_graph.png"),
            os.path.join(assets_dir, "optimizer_pareto.png"),
            os.path.join(assets_dir, "vibration_fft_fault_eval.png"),
        ]
        exported["pdf"] = generate_pdf_design_report(
            gear, z2, torque, rpm, os.path.join(export_dir, "gear_design_report.pdf"), diagram_paths=diagrams
        )

    print(f"CLI Pipeline Complete for '{cfg.get('project_name', 'GearDesign')}'!")
    for k, p in exported.items():
        print(f"  [{k.upper()}] -> {p}")
    return {"results": results, "exported": exported}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full gear engineering pipeline from YAML config")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config file")
    args = parser.parse_args()
    run_from_config(args.config)
