
from io import BytesIO
from datetime import datetime

import pandas as pd

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


def build_prediction_pdf(results, task, title=None):
    """
    Generate a downloadable PDF report.

    Supports pandas DataFrame, dictionary and list of dictionaries.
    Returns a BytesIO object.
    """

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=colors.HexColor("#4338CA"),
        alignment=TA_CENTER,
        spaceAfter=12,
    )

    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#64748B"),
        spaceAfter=15,
    )

    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=7,
        leading=9,
        wordWrap="CJK",
    )

    heading = title or f"{str(task).replace('_', ' ').title()} Analysis Report"

    elements = []

    elements.append(Paragraph(heading, title_style))
    elements.append(
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            subtitle_style,
        )
    )

    # Convert input into a DataFrame
    if isinstance(results, pd.DataFrame):
        df = results.copy()

    elif isinstance(results, dict):
        df = pd.DataFrame([results])

    elif isinstance(results, list):
        df = pd.DataFrame(results)

    else:
        raise TypeError(
            "PDF report expects a DataFrame, dictionary or list of dictionaries."
        )

    if df.empty:
        elements.append(
            Paragraph("No prediction records are available.", styles["Normal"])
        )
    else:
        elements.append(
            Paragraph(
                f"Report type: {str(task).replace('_', ' ').title()}",
                styles["Heading2"],
            )
        )
        elements.append(Spacer(1, 8))

        # Prepare table data
        headers = [str(column) for column in df.columns]

        table_data = [
            [Paragraph(header, cell_style) for header in headers]
        ]

        for _, row in df.iterrows():
            values = []

            for value in row:
                if pd.isna(value):
                    value = "N/A"
                elif isinstance(value, float):
                    value = f"{value:.4f}"

                # Escape special XML characters
                value = (
                    str(value)
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                    .replace("\n", "<br/>")
                )

                values.append(Paragraph(value, cell_style))

            table_data.append(values)

        available_width = landscape(A4)[0] - 30 * mm
        column_width = available_width / max(len(headers), 1)

        report_table = Table(
            table_data,
            colWidths=[column_width] * len(headers),
            repeatRows=1,
            hAlign="LEFT",
        )

        report_table.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4338CA")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    colors.white,
                    colors.HexColor("#F1F5F9"),
                ]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ])
        )

        elements.append(report_table)

    elements.append(Spacer(1, 20))
    elements.append(
        Paragraph(
            "Disclaimer: This report contains machine-learning predictions. "
            "Predictions are not factual verification of news content.",
            styles["Italic"],
        )
    )

    document.build(elements)

    buffer.seek(0)
    return buffer
