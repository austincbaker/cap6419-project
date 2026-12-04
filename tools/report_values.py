#!/usr/bin/env python3
"""Populate the report and slide values directly from the experiment outputs."""

import argparse
import csv
from pathlib import Path
import re


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = {
        row["method"]: row for row in rows(args.results / "summary.csv") if row["split"] == "test"
    }
    fixed, msac, kernel, squared = (
        float(summary[name]["mean_geodesic_deg"])
        for name in ("Fixed calibration", "Five-point MSAC", "TESO kernel", "Squared loss")
    )
    diagnostic = (args.results / "diagnostic.txt").read_text()
    finding = re.search(r"frame (\d+), kernel rotation error ([\d.]+) deg, (\d+)/(\d+)", diagnostic)
    if finding is None:
        raise ValueError("Missing failure-frame diagnostic")
    frame, error, nearby, total = finding.groups()
    info = (args.results / "run_info.txt").read_text()
    updates = re.search(r"Test drive: .*MSAC updates (\d+)/\d+", info)
    if updates is None:
        raise ValueError("Missing recorded MSAC update count")
    values = {
        "fixedMean": f"{fixed:.4f}",
        "msacMean": f"{msac:.4f}",
        "kernelMean": f"{kernel:.4f}",
        "squaredMean": f"{squared:.4f}",
        "kernelGain": f"{100 * (fixed - kernel) / fixed:.1f}",
        "kernelX": f"{float(summary['TESO kernel']['mae_x_deg']):.4f}",
        "kernelY": f"{float(summary['TESO kernel']['mae_y_deg']):.4f}",
        "kernelZ": f"{float(summary['TESO kernel']['mae_z_deg']):.4f}",
        "failureFrame": frame,
        "failureError": f"{float(error):.4f}",
        "nearPairs": nearby,
        "totalPairs": total,
        "msacUpdates": updates[1],
    }
    end_row = chr(92) * 2
    columns = ("mae_x_deg", "mae_y_deg", "mae_z_deg", "mean_geodesic_deg")
    rotation_rows = [
        " & ".join([name, *(f"{float(row[column]):.4f}" for column in columns)]) + end_row
        for name, row in summary.items()
    ]
    dropout_rows = []
    for row in rows(args.results / "dropout_summary.csv"):
        error_cells = [f"{float(row[k]):.4f}" for k in ("peak_gap_error_deg", "mean_recovery_error_deg")]
        method = "MSAC" if row["method"] == "Five-point MSAC" else row["method"]
        dropout_rows.append(
            " & ".join([row["first_missing_frame"], row["duration_frames"], method, *error_cells]) + end_row
        )
    values["rotationRows"] = "\n".join(rotation_rows)
    values["dropoutRows"] = "\n".join(dropout_rows)
    macros = "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in values.items())
    args.output.write_text(macros, encoding="utf-8")


if __name__ == "__main__":
    main()
