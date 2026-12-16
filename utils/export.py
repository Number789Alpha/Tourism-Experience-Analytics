"""
Professional Reporting & Export Engine for Tourism360.
Supports CSV, multi-sheet styled Excel (openpyxl), printable Markdown/HTML,
and multi-section PDF reports (reportlab) stamped with reporting period,
active filters, metric definitions, and data limitations.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


DATA_LIMITATIONS_NOTE = (
    "Data Scope & Limitations: Transactions cover 2013-2022 across 30 core attractions in Bali, Malang, "
    "and Yogyakarta (Indonesia). Exact lat/lon coordinates and monetary spend/CLV are not present in the "
    "source dataset. Item.AttractionCityId {1,2,3} was corrected from raw City.xlsx misalignment. "
    "Updated_Item contains 1,668 additional catalog-only attractions with 0 historical visits."
)


def build_excel_report(
    sheets: Dict[str, pd.DataFrame],
    report_title: str,
    active_filters_desc: str,
    period_label: str,
) -> bytes:
    """Create a multi-sheet formatted Excel workbook in memory."""
    buf = io.BytesIO()
    meta_df = pd.DataFrame(
        [
            {"Field": "Report Title", "Value": report_title},
            {"Field": "Generated At (UTC)", "Value": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")},
            {"Field": "Reporting Period", "Value": period_label},
            {"Field": "Active Filters", "Value": active_filters_desc},
            {"Field": "Notes & Limitations", "Value": DATA_LIMITATIONS_NOTE},
        ]
    )

    all_sheets = {"Report_Metadata": meta_df, **sheets}

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
        header_font = Font(color="F8FAFC", bold=True, size=10)

        for raw_name, df in all_sheets.items():
            sheet_name = raw_name[:31]
            out_df = df if not df.empty else pd.DataFrame([{"Notice": "No records for current filter selection."}])
            out_df.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]

            for col_idx, col_name in enumerate(out_df.columns, start=1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="left", vertical="center")
                # Auto column width bounded cleanly
                max_len = max(
                    [len(str(col_name))] + [len(str(v)) for v in out_df[col_name].head(100).tolist()]
                )
                ws.column_dimensions[cell.column_letter].width = min(max(max_len + 4, 14), 48)

    return buf.getvalue()


def _df_to_rl_table(df: pd.DataFrame, max_rows: int = 25, max_cols: int = 7) -> Table:
    sub = df.iloc[:max_rows, :max_cols].copy()
    data = [list(sub.columns.astype(str))]
    for _, row in sub.iterrows():
        data.append([str(v)[:48] for v in row.tolist()])

    t = Table(data, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return t


def build_pdf_report(
    report_title: str,
    period_label: str,
    active_filters_desc: str,
    summary_bullets: List[str],
    tables: Dict[str, pd.DataFrame],
    metric_definitions: Optional[List[str]] = None,
) -> bytes:
    """Generate a clean landscape PDF executive/analytical report using ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(A4),
        leftMargin=28,
        rightMargin=28,
        topMargin=28,
        bottomMargin=28,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "T360Title", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0F172A"), spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "T360H2", parent=styles["Heading2"], fontSize=11.5, textColor=colors.HexColor("#0284C7"), spaceBefore=10, spaceAfter=4
    )
    body_style = ParagraphStyle(
        "T360Body", parent=styles["Normal"], fontSize=8.5, leading=12, textColor=colors.HexColor("#1E293B")
    )
    muted_style = ParagraphStyle(
        "T360Muted", parent=styles["Normal"], fontSize=7.5, leading=10.5, textColor=colors.HexColor("#475569")
    )

    story: List[Any] = [
        Paragraph(f"Tourism360 — {report_title}", title_style),
        Paragraph(
            f"<b>Generated:</b> {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; "
            f"<b>Period:</b> {period_label} &nbsp;|&nbsp; <b>Filters:</b> {active_filters_desc}",
            muted_style,
        ),
        Spacer(1, 8),
    ]

    if summary_bullets:
        story.append(Paragraph("Executive Summary & Key Findings", h2_style))
        for b in summary_bullets:
            story.append(Paragraph(f"• {b}", body_style))
        story.append(Spacer(1, 6))

    for sec_title, tbl_df in tables.items():
        story.append(Paragraph(sec_title, h2_style))
        if tbl_df.empty:
            story.append(Paragraph("No records available under current filters.", muted_style))
        else:
            story.append(_df_to_rl_table(tbl_df))
        story.append(Spacer(1, 6))

    if metric_definitions:
        story.append(Paragraph("Metric Definitions", h2_style))
        for d in metric_definitions:
            story.append(Paragraph(f"• {d}", muted_style))

    story.append(Spacer(1, 8))
    story.append(Paragraph(DATA_LIMITATIONS_NOTE, muted_style))

    doc.build(story)
    return buf.getvalue()


def build_markdown_summary(
    report_title: str,
    period_label: str,
    active_filters_desc: str,
    kpis: Dict[str, Any],
    insights: List[Dict[str, str]],
) -> str:
    """Build a printable Markdown executive brief."""
    lines = [
        f"# Tourism360 — {report_title}",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Reporting Period:** {period_label}",
        f"- **Active Filters:** {active_filters_desc}",
        "",
        "## Core Performance Snapshot",
        f"- Total Visits: **{kpis.get('total_visits', 0):,}**",
        f"- Unique Tourists: **{kpis.get('unique_tourists', 0):,}**",
        f"- Average Attraction Rating: **{kpis.get('avg_rating', 0):.2f} / 5.00**",
        f"- Satisfaction Rate (4-5★): **{kpis.get('satisfaction_rate_pct', 0):.2f}%**",
        f"- Repeat Visitor Rate: **{kpis.get('repeat_visitor_rate_pct', 0):.2f}%**",
        f"- Most Popular Attraction: **{kpis.get('most_popular_attraction', 'N/A')}**",
        f"- Most Common Visit Mode: **{kpis.get('most_common_visit_mode', 'N/A')}**",
        "",
        "## Key Actionable Insights",
    ]
    for item in insights:
        lines.extend(
            [
                f"### {item['Title']} ({item['Category']})",
                f"- **Observation:** {item['Observation']}",
                f"- **Metric:** {item['Supporting Metric']}",
                f"- **Comparison:** {item['Comparison']}",
                f"- **Action:** {item['Recommended Action']}",
                "",
            ]
        )
    lines.extend(["---", f"*{DATA_LIMITATIONS_NOTE}*"])
    return "\n".join(lines)
