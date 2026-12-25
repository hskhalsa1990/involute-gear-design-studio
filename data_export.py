"""
Excel (.xlsx) & CSV (.csv) Export Module (v6.0)
Exports all gear engineering calculations into a formatted multi-sheet Excel workbook
and a flat CSV summary file.
"""

import os
import csv
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

from gear_model import SpurGearParameters
from engineering_suite import (
    backlash_and_tolerance,
    shaft_key_bearing_calculator,
    multistage_gear_train,
    fatigue_life_estimator,
    thermal_and_lubrication,
)


def collect_full_engineering_results(
    gear: SpurGearParameters,
    mating_teeth: int = 28,
    torque_nm: float = 15.0,
    rpm: float = 1200.0,
    quality_grade: int = 7,
    shaft_span_mm: float = 120.0,
    stages: list = None,
) -> dict:
    """Compute all v6.0 engineering modules and return structured sections."""
    mating = SpurGearParameters(
        num_teeth=mating_teeth,
        module=gear.module,
        pressure_angle_deg=gear.pressure_angle_deg,
        face_width=gear.face_width,
        material=gear.material,
    )
    if stages is None:
        stages = [(gear.num_teeth, mating_teeth, gear.module), (18, 42, round(gear.module * 1.2, 2))]

    return {
        "Gear_Summary": gear.summary(torque_nm=torque_nm, rpm=rpm, mating_teeth=mating_teeth),
        "Backlash_Tolerance": backlash_and_tolerance(gear, mating, quality_grade=quality_grade),
        "Shaft_Key_Bearing": shaft_key_bearing_calculator(gear, torque_nm=torque_nm, rpm=rpm, shaft_span_mm=shaft_span_mm),
        "Fatigue_Life": fatigue_life_estimator(gear, mating_teeth=mating_teeth, torque_nm=torque_nm, rpm=rpm),
        "Thermal_Lubrication": thermal_and_lubrication(gear, mating, torque_nm=torque_nm, rpm=rpm),
        "Multistage_Gearbox": multistage_gear_train(stages=stages, input_rpm=rpm, input_torque_nm=torque_nm),
    }


def export_results_to_csv(results: dict, filepath: str = "gear_analysis_results.csv") -> str:
    """Export all sections into a clean flat CSV file."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Section", "Parameter", "Value"])
        for section, data in results.items():
            for k, v in data.items():
                if k == "Stages" and isinstance(v, list):
                    for stg in v:
                        writer.writerow([section, f"Stage_{stg['Stage']}", str(stg)])
                else:
                    writer.writerow([section, k, v])
    return filepath


def export_results_to_excel(results: dict, filepath: str = "gear_analysis_results.xlsx") -> str:
    """Export all sections into a styled multi-sheet Excel (.xlsx) workbook."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    wb = Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="38BDF8")
    alt_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    for sheet_name, data in results.items():
        ws = wb.create_sheet(title=sheet_name[:31])
        ws.append(["Parameter", "Value"])
        for col_idx in (1, 2):
            c = ws.cell(row=1, column=col_idx)
            c.fill = header_fill
            c.font = header_font
            c.alignment = Alignment(horizontal="center")

        row_num = 2
        stages_list = None
        for k, v in data.items():
            if k == "Stages" and isinstance(v, list):
                stages_list = v
                continue
            ws.append([str(k), v if isinstance(v, (int, float)) else str(v)])
            for col_idx in (1, 2):
                cell = ws.cell(row=row_num, column=col_idx)
                cell.border = thin_border
                if row_num % 2 == 1:
                    cell.fill = alt_fill
            row_num += 1

        # If Multistage_Gearbox, add stage breakdown table below summary
        if stages_list:
            row_num += 1
            headers = list(stages_list[0].keys())
            ws.cell(row=row_num, column=1, value="Stage Breakdown").font = Font(bold=True, size=11)
            row_num += 1
            for col_idx, h in enumerate(headers, start=1):
                c = ws.cell(row=row_num, column=col_idx, value=h)
                c.fill = header_fill
                c.font = header_font
            row_num += 1
            for stg in stages_list:
                for col_idx, h in enumerate(headers, start=1):
                    c = ws.cell(row=row_num, column=col_idx, value=stg[h])
                    c.border = thin_border
                row_num += 1

        ws.column_dimensions["A"].width = 36
        ws.column_dimensions["B"].width = 28

    wb.save(filepath)
    return filepath
