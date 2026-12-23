"""Create the one-page frozen benchmark summary PDF."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("runs/weekend_benchmark_v1/summary.json"))
    parser.add_argument("--public-summary", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/weekend_benchmark_v1/benchmark_sheet_v1.pdf"))
    args = parser.parse_args()
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    public_data = (
        json.loads(args.public_summary.read_text(encoding="utf-8"))
        if args.public_summary and args.public_summary.exists()
        else None
    )
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import landscape, letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except Exception as exc:
        raise SystemExit(
            f"reportlab is required to create the PDF: {type(exc).__name__}: {exc}. "
            "Install benchmark_requirements.txt."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(args.output),
        pagesize=landscape(letter),
        leftMargin=0.28 * inch,
        rightMargin=0.28 * inch,
        topMargin=0.22 * inch,
        bottomMargin=0.22 * inch,
    )
    styles = getSampleStyleSheet()
    styles["Title"].fontSize = 14
    styles["Normal"].fontSize = 7
    story = [
        Paragraph("Frozen evidence-triage benchmark v1", styles["Title"]),
        Paragraph(
            "Research-only scores. Missing provenance is neutral/unknown. "
            "No training or threshold tuning occurred after freeze.",
            styles["Normal"],
        ),
        Spacer(1, 0.08 * inch),
    ]
    table_rows = [["Slice", "Rows", "Labeled", "AUC", "TPR @1% FPR", "TPR @5% FPR", "Content unk.", "Capture unk.", "C2PA unk."]]
    for name, item in data.get("by_slice", {}).items():
        table_rows.append([
            name[:42],
            item.get("rows"),
            item.get("labeled_rows"),
            _fmt(item.get("content_roc_auc")),
            _fmt(item.get("content_tpr_at_1pct_fpr")),
            _fmt(item.get("content_tpr_at_5pct_fpr")),
            _fmt(item.get("content_unknown_rate")),
            _fmt(item.get("capture_unknown_rate")),
            _fmt(item.get("c2pa_unknown_rate")),
        ])
    table = Table(table_rows, repeatRows=1, colWidths=[2.6 * inch, .45 * inch, .55 * inch, .6 * inch, .75 * inch, .75 * inch, .7 * inch, .7 * inch, .65 * inch])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#233044")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), .25, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f6")]),
    ]))
    story.append(table)
    if public_data:
        story.append(Spacer(1, 0.08 * inch))
        story.append(Paragraph("Public comparator on the same frozen manifest", styles["Normal"]))
        public_rows = [["Slice", "Rows", "ROC-AUC", "TPR @1% FPR", "TPR @5% FPR", "Acc. @0.5"]]
        for name, item in public_data.get("by_slice", {}).items():
            public_rows.append([
                name[:52],
                item.get("rows"),
                _fmt(item.get("roc_auc")),
                _fmt(item.get("tpr_at_1pct_fpr")),
                _fmt(item.get("tpr_at_5pct_fpr")),
                _fmt(item.get("accuracy_at_0_5")),
            ])
        public_table = Table(
            public_rows,
            repeatRows=1,
            colWidths=[3.3 * inch, .55 * inch, .8 * inch, .9 * inch, .9 * inch, .7 * inch],
        )
        public_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#416b4c")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 6),
            ("GRID", (0, 0), (-1, -1), .25, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f6")]),
        ]))
        story.append(public_table)
    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph(
        "Limitations: finite source slices; empirical operating points; v5 has no real-device recapture training; "
        "scores do not establish authenticity, provenance, fraud, or claim outcome. Human review remains required.",
        styles["Normal"],
    ))
    document.build(story)
    print(json.dumps({"status": "completed", "output": str(args.output)}))


def _fmt(value: object) -> str:
    return "—" if value is None else f"{float(value):.3f}"


if __name__ == "__main__":
    main()
