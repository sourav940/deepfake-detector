"""
PDF report generator for the Deepfake Detection pipeline.

Takes a completed pipeline result dict (the same shape returned by
GET /status/{job_id}) and renders a self-contained PDF report in memory.
No pipeline logic is reimplemented here -- this module only formats data
that has already been computed by core/pipeline.py and the agents.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend -- safe in worker/API processes
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)

from loguru import logger

# Mirrored from configs/config.yaml (real_threshold / fake_threshold).
# Keep in sync manually -- or pass these in explicitly if this module
# should ever react to a changed threshold without a code edit.
REAL_THRESHOLD = 0.35
FAKE_THRESHOLD = 0.65

VERDICT_COLORS = {
    "REAL": colors.HexColor("#15803d"),        # emerald-700
    "SUSPICIOUS": colors.HexColor("#b45309"),  # amber-700
    "FAKE": colors.HexColor("#b91c1c"),        # rose-700
    "ERROR": colors.HexColor("#6b7280"),       # gray-500
}

AGENT_LABELS = {
    "visual": "Visual Artifacts",
    "temporal": "Temporal Consistency",
    "frequency": "Frequency Spectrum",
    "audio": "Audio-Visual Sync",
    "universal": "Universal Detector",
}


def _verdict_color(verdict: str):
    return VERDICT_COLORS.get(verdict, colors.black)


def _build_timeline_chart(timestamps: list, scores: list):
    """Render the frame-by-frame anomaly timeline as a PNG, in memory."""
    if not timestamps or not scores:
        return None

    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=150)

    # Shaded threshold bands, same cutoffs used by the fusion verdict.
    ax.axhspan(0.0, REAL_THRESHOLD, color="#bbf7d0", alpha=0.5, zorder=0)
    ax.axhspan(REAL_THRESHOLD, FAKE_THRESHOLD, color="#fde68a", alpha=0.5, zorder=0)
    ax.axhspan(FAKE_THRESHOLD, 1.0, color="#fecaca", alpha=0.5, zorder=0)

    ax.plot(timestamps, scores, color="#1d4ed8", linewidth=1.8, zorder=2)
    ax.axhline(REAL_THRESHOLD, color="#15803d", linewidth=0.8, linestyle="--", zorder=1)
    ax.axhline(FAKE_THRESHOLD, color="#b91c1c", linewidth=0.8, linestyle="--", zorder=1)

    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Fused anomaly score", fontsize=8)
    ax.set_title("Frame-by-frame anomaly trajectory", fontsize=9)
    ax.tick_params(labelsize=7)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _build_radar_chart(agent_scores: dict):
    """Render the per-agent anomaly-score radar chart as a PNG, in memory."""
    if not agent_scores:
        return None

    labels = [AGENT_LABELS.get(k, k) for k in agent_scores.keys()]
    values = list(agent_scores.values())

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values_closed = values + values[:1]
    angles_closed = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=150, subplot_kw=dict(polar=True))
    ax.plot(angles_closed, values_closed, color="#1d4ed8", linewidth=1.6)
    ax.fill(angles_closed, values_closed, color="#1d4ed8", alpha=0.25)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_title("Per-agent anomaly scores", fontsize=9, pad=16)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def _agent_table(result: dict) -> Table:
    agent_scores = result.get("agent_scores", {}) or {}
    agent_confidences = result.get("agent_confidences", {}) or {}
    effective_weights = result.get("effective_weights", {}) or {}
    skipped_agents = result.get("skipped_agents", {}) or {}

    header = ["Agent", "Status", "Score", "Confidence", "Effective Weight"]
    rows = [header]

    for key, label in AGENT_LABELS.items():
        if key in skipped_agents:
            rows.append([label, f"Skipped ({skipped_agents[key]})", "-", "-", "0.0%"])
        else:
            score = agent_scores.get(key)
            conf = agent_confidences.get(key)
            weight = effective_weights.get(key)
            rows.append([
                label,
                "Active",
                f"{score:.4f}" if score is not None else "-",
                f"{conf * 100:.1f}%" if conf is not None else "-",
                f"{weight * 100:.1f}%" if weight is not None else "-",
            ])

    table = Table(rows, colWidths=[3.6 * cm, 3.4 * cm, 2.2 * cm, 2.6 * cm, 3.2 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return table


def _metadata_tables(result: dict, styles) -> list:
    """One small key/value table per agent's raw metadata, for the appendix."""
    flow: list = []
    agent_metadata = result.get("agent_metadata", {}) or {}
    for key, label in AGENT_LABELS.items():
        meta = agent_metadata.get(key)
        if not meta:
            continue
        flow.append(Paragraph(label, styles["Heading4"]))
        rows = [[str(k), str(v)] for k, v in meta.items()]
        if not rows:
            continue
        table = Table(rows, colWidths=[5.5 * cm, 9.5 * cm])
        table.setStyle(TableStyle([
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#e2e8f0")),
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ]))
        flow.append(table)
        flow.append(Spacer(1, 0.3 * cm))
    return flow


def generate_report_pdf(result: dict[str, Any]) -> io.BytesIO:
    """
    Render a completed pipeline result (same shape as GET /status/{job_id})
    into a self-contained PDF, returned as an in-memory buffer.

    This function does not touch the pipeline, agents, or fusion logic --
    it only formats data that has already been computed.
    """
    file_name = result.get("file", "unknown")
    logger.info(f"[report] Generating PDF report for file={file_name}")

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        topMargin=1.6 * cm, bottomMargin=1.6 * cm,
        leftMargin=1.8 * cm, rightMargin=1.8 * cm,
    )

    styles = getSampleStyleSheet()
    verdict = result.get("verdict", "ERROR")
    verdict_style = ParagraphStyle(
        "Verdict", parent=styles["Title"], alignment=TA_CENTER, fontSize=28,
        textColor=_verdict_color(verdict),
    )
    subtitle_style = ParagraphStyle(
        "Subtitle", parent=styles["Normal"], alignment=TA_CENTER, fontSize=10,
        textColor=colors.HexColor("#475569"),
    )

    flow: list = []

    # --- Header ---
    flow.append(Paragraph("Deepfake Detection Report", styles["Heading1"]))
    flow.append(Paragraph(
        f"File: {file_name} &nbsp;|&nbsp; "
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        subtitle_style,
    ))
    flow.append(Spacer(1, 0.6 * cm))

    # --- Verdict block ---
    score = result.get("score")
    confidence = result.get("confidence")
    confidence_level = result.get("confidence_level", "-")
    flow.append(Paragraph(verdict, verdict_style))
    flow.append(Paragraph(
        f"Fused score: {score:.4f}" if score is not None else "Fused score: -",
        subtitle_style,
    ))
    flow.append(Paragraph(
        f"Confidence: {confidence_level} ({confidence * 100:.1f}%)"
        if confidence is not None else "Confidence: -",
        subtitle_style,
    ))
    flow.append(Spacer(1, 0.3 * cm))

    # --- Media info ---
    media_line = (
        f"Resolution: {result.get('resolution', '-')} &nbsp;|&nbsp; "
        f"FPS: {result.get('fps', '-')} &nbsp;|&nbsp; "
        f"Duration: {result.get('duration_s', '-')}s &nbsp;|&nbsp; "
        f"Audio: {'Yes' if result.get('has_audio') else 'No'} &nbsp;|&nbsp; "
        f"Analysis time: {result.get('total_time_s', '-')}s"
    )
    flow.append(Paragraph(media_line, subtitle_style))
    flow.append(Spacer(1, 0.5 * cm))

    # --- Error case: stop here with the error detail, nothing else to show ---
    if verdict == "ERROR":
        flow.append(Paragraph(f"Error stage: {result.get('error_stage', '-')}", styles["Normal"]))
        flow.append(Paragraph(f"Error: {result.get('error', '-')}", styles["Normal"]))
        doc.build(flow)
        buffer.seek(0)
        logger.info(f"[report] PDF (error variant) generated | file={file_name}")
        return buffer

    # --- Agent breakdown table ---
    flow.append(Paragraph("Agent Breakdown", styles["Heading2"]))
    flow.append(_agent_table(result))
    flow.append(Spacer(1, 0.5 * cm))

    # --- Radar chart ---
    radar_buf = _build_radar_chart(result.get("agent_scores", {}) or {})
    if radar_buf:
        flow.append(Image(radar_buf, width=8 * cm, height=8 * cm))
        flow.append(Spacer(1, 0.3 * cm))

    # --- Timeline chart ---
    timeline_buf = _build_timeline_chart(
        result.get("timeline_timestamps", []) or [],
        result.get("timeline_scores", []) or [],
    )
    if timeline_buf:
        flow.append(Paragraph("Anomaly Timeline", styles["Heading2"]))
        flow.append(Image(timeline_buf, width=15.5 * cm, height=6.3 * cm))
        flow.append(Spacer(1, 0.4 * cm))

    # --- Flags ---
    flags = result.get("flags", []) or []
    if flags:
        flow.append(Paragraph("Flags", styles["Heading2"]))
        for f in flags:
            flow.append(Paragraph(f"• {f}", styles["Normal"]))
        flow.append(Spacer(1, 0.4 * cm))

    # --- Technical appendix ---
    flow.append(PageBreak())
    flow.append(Paragraph("Technical Appendix — Per-Agent Metadata", styles["Heading2"]))
    flow.extend(_metadata_tables(result, styles))

    # --- Footer info ---
    flow.append(Spacer(1, 0.3 * cm))
    flow.append(Paragraph(
        f"Weight profile: {result.get('weight_profile', '-')} &nbsp;|&nbsp; "
        f"Cross-agent disagreement (std): {result.get('disagreement_std', '-')}",
        subtitle_style,
    ))

    doc.build(flow)
    buffer.seek(0)
    logger.info(
        f"[report] PDF report generated | file={file_name} | "
        f"bytes={buffer.getbuffer().nbytes}"
    )
    return buffer
