from io import BytesIO

import numpy as np
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from .predictor import forecast

HEAD = PatternFill("solid", fgColor="E3EAF3")


def _text(value):
    """Stop a name such as "=cmd()" from being read as a formula."""
    return "'" + value if value[:1] in "=+-@\t\r" else value


def _finish(sheet, widths, header_rows=()):
    for i, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    for row in header_rows:
        for cell in sheet[row]:
            cell.font, cell.fill = Font(bold=True), HEAD


def workbook(patient) -> bytes:
    """Predicted and measured recovery merged into one Excel file."""
    f = forecast(patient, daily=True)
    measured = {o["day"]: o["recovery_index"] for o in f["observations"]}
    errors = [measured[p["day"]] - p["original"] for p in f["trajectory"] if p["day"] in measured]
    book = Workbook()

    summary = book.active
    summary.title = "Summary"
    for row in [
        ["MediDT recovery report", None],
        ["Patient", _text(patient.name)],
        ["Procedure", patient.procedure.replace("_", " ")],
        ["Original forecast (days)", f["original"]["days"]],
        ["Current forecast (days)", f["current"]["days"]],
        ["80% range (days)", f"{f['current']['low']:g} to {f['current']['high']:g}"],
        ["Complication risk", f["risk"]["probability"]],
        ["Readings recorded", len(measured)],
        ["Average error of original curve (points)",
         round(float(np.mean(np.abs(errors))), 1) if errors else "No readings yet"],
        ["Note", "Models trained on synthetic data. Not for clinical use."],
    ]:  # fmt: skip
        summary.append(row)
    summary["B7"].number_format = "0.0%"
    summary["A1"].font = Font(bold=True, size=14)
    _finish(summary, (40, 48))

    sheet = book.create_sheet("Predicted vs measured")
    sheet.append(
        [
            "Day",
            "Original forecast",
            "Current forecast",
            "Low (10%)",
            "High (90%)",
            "Measured",
            "Measured minus original",
        ]
    )
    for p in f["trajectory"]:
        actual = measured.get(p["day"])
        gap = None if actual is None else round(actual - p["original"], 1)
        sheet.append([p["day"], p["original"], p["mid"], p["low"], p["high"], actual, gap])
    _finish(sheet, (8, 18, 18, 12, 12, 12, 24), [1])
    sheet.freeze_panes = "A2"

    chart = ScatterChart()
    chart.title, chart.style, chart.width, chart.height = "Predicted and measured recovery", 2, 22, 11
    chart.x_axis.title, chart.y_axis.title = "Day", "Recovery score"
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.y_axis.scaling.min, chart.y_axis.scaling.max = 0, 100
    days = Reference(sheet, min_col=1, min_row=2, max_row=sheet.max_row)
    for column, color in ((2, "8A94A3"), (3, "2A78D6"), (6, "14213D")):
        series = Series(
            Reference(sheet, min_col=column, min_row=1, max_row=sheet.max_row), days, title_from_data=True
        )
        if column == 6:
            series.marker.symbol, series.marker.size = "circle", 7
            series.marker.graphicalProperties.solidFill = color
            series.graphicalProperties.line.noFill = True
        else:
            series.marker.symbol = "none"
            series.graphicalProperties.line.solidFill = color
        chart.series.append(series)
    sheet.add_chart(chart, "I2")

    buffer = BytesIO()
    book.save(buffer)
    return buffer.getvalue()
