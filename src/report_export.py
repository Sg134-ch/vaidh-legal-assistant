"""Generate a downloadable, client-scoped PDF Review Brief using ReportLab."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.dependability import answer_matter_invoice_query, resolve_versioned_citation
from src.evidence_review import compare_two_accounts, extract_payment_fields_from_pdf


def _esc(text: Any) -> str:
    s = str(text or "")
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def generate_client_brief_pdf(
    matter_id: str,
    active_response_version: str = "v1",
    minutes_path: Optional[Path] = None,
    claim_results: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    """Build an in-memory PDF brief strictly scoped to `matter_id`.
    Client A includes dynamic comparison, claim checks, and Client A minutes.
    Client B includes ONLY Client B's private documents (never Client A records/meetings)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=1.6*cm, rightMargin=1.6*cm, topMargin=1.5*cm, bottomMargin=1.5*cm,
    )
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("BT", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#7f1d1d"), spaceAfter=4)
    h2_s = ParagraphStyle("BH2", parent=styles["Heading2"], fontSize=10.5, textColor=colors.HexColor("#1e293b"), spaceBefore=9, spaceAfter=3)
    body_s = ParagraphStyle("BB", parent=styles["Normal"], fontSize=8.5, leading=11.5, spaceAfter=3)
    small_s = ParagraphStyle("BS", parent=styles["Normal"], fontSize=7.4, leading=9.8, textColor=colors.HexColor("#475569"))

    def make_table(rows, widths):
        tbl = Table(rows, colWidths=widths, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7f1d1d")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.6),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return tbl

    story = []
    story.append(Paragraph(f"Vaidh Client Evidence Brief — {_esc(matter_id)}", title_s))
    story.append(Paragraph(
        f"Scope: {_esc(config.MATTER_LABELS.get(matter_id, matter_id))} | Active reply version: {_esc(active_response_version)}<br/>"
        "All values are extracted dynamically from the selected client PDFs. Party statements are assertions, not court findings.",
        small_s,
    ))
    story.append(Spacer(1, 6))

    if matter_id == "matter-a":
        pet_p = config.PACK_ROOT / "data/matters/matter-a/petition.pdf"
        resp_p = config.PACK_ROOT / f"data/matters/matter-a/response_{active_response_version}.pdf"
        pet = extract_payment_fields_from_pdf(pet_p, "matter-a-petition", "v1", "petitioner")
        resp = extract_payment_fields_from_pdf(resp_p, "matter-a-response", active_response_version, "respondent")
        cmp = compare_two_accounts(pet, resp)

        story.append(Paragraph(f"1. Payment Account Comparison (Invoice: {_esc(cmp.get('invoice_id') or 'unknown')})", h2_s))
        if active_response_version == "v2":
            cite_v1 = resolve_versioned_citation("matter-a-response", "v1", "v2")
            story.append(Paragraph(f"<b>Revision notice:</b> {_esc(cite_v1['banner'])}", body_s))

        rows = [["Field", "Petition (v1)", f"Response ({active_response_version})", "Comparison"]]
        for r in cmp["rows"]:
            rows.append([
                _esc(r["field"]),
                _esc(r["petition_value"]),
                _esc(r["response_value"]),
                _esc(r["comparison"].replace("_", " ")),
            ])
        story.append(make_table(rows, [3.0*cm, 3.6*cm, 3.6*cm, 7.2*cm]))
        story.append(Spacer(1, 5))

        story.append(Paragraph("Supporting Source Quotes (Party Assertions)", h2_s))
        for r in cmp["rows"]:
            pe = r["petition_evidence"] or {}
            re_ev = r["response_evidence"] or {}
            story.append(Paragraph(
                f"<b>{_esc(r['field'])}</b> — Petition [{pe.get('offset_start')}:{pe.get('offset_end')}]: "
                f"\"{_esc(pe.get('exact_text', '').replace(chr(10), ' '))}\" | "
                f"Response {active_response_version} [{re_ev.get('offset_start')}:{re_ev.get('offset_end')}]: "
                f"\"{_esc(re_ev.get('exact_text', '').replace(chr(10), ' '))}\"",
                small_s,
            ))

        # Optional claim check summary (Client A claims only)
        if claim_results:
            story.append(Paragraph("2. Claim Verification Summary (C01-C09)", h2_s))
            c_rows = [["ID", "Claim", "Predicted", "Expected", "Stage"]]
            for c in claim_results:
                c_rows.append([
                    _esc(c["claim_id"]),
                    Paragraph(_esc(c["claim"][:95]), small_s),
                    _esc(c["predicted_decision"]),
                    _esc(c["reference_binary"]),
                    _esc(c["check_stage"]),
                ])
            story.append(make_table(c_rows, [1.1*cm, 8.2*cm, 2.3*cm, 2.2*cm, 3.6*cm]))

        # Client A structured meeting minutes (strictly Client A only!)
        m_path = minutes_path or (config.ARTIFACTS_DIR / "task4_client_a_minutes.json")
        if m_path.exists():
            mins = json.loads(m_path.read_text(encoding="utf-8"))
            story.append(Paragraph("3. Structured Meeting Minutes (from Predicted Roles)", h2_s))
            story.append(Paragraph("<b>Decisions</b>", body_s))
            for d in mins.get("decisions", []):
                story.append(Paragraph(
                    f"- [{_esc(d['span_id'])}/{_esc(d['turn_id'])}] <i>{_esc(d['decision_status'])}</i> — "
                    f"{_esc(d['speaker'])}: \"{_esc(d['quote'])}\"",
                    small_s,
                ))
            story.append(Spacer(1, 3))
            story.append(Paragraph("<b>Pending Actions</b>", body_s))
            for a in mins.get("pending_actions", []):
                story.append(Paragraph(
                    f"- [{_esc(a['span_id'])}/{_esc(a['turn_id'])}] ({_esc(a['status'])}) \"{_esc(a['quote'])}\" "
                    f"| Assignee: <b>{_esc(a['assignee'])}</b> | Deadline: <b>{_esc(a['deadline'])}</b>",
                    small_s,
                ))
            story.append(Spacer(1, 3))
            story.append(Paragraph("<b>Tentative Suggestions (not converted to active tasks)</b>", body_s))
            for t in mins.get("tentative_suggestions", []):
                story.append(Paragraph(
                    f"- [{_esc(t['span_id'])}/{_esc(t['turn_id'])}] {_esc(t['speaker'])}: \"{_esc(t['quote'])}\"",
                    small_s,
                ))
            story.append(Spacer(1, 3))
            story.append(Paragraph(_esc(mins.get("disclaimer", "")), small_s))

    elif matter_id == "matter-b":
        b_info = answer_matter_invoice_query("matter-b")
        story.append(Paragraph("1. Private Invoice Summary (Client B Only)", h2_s))
        story.append(Paragraph(_esc(b_info["summary"]), body_s))
        rows = [
            ["Field", "Client B Note (v1)", "Respondent (v1)"],
            ["Invoice ID", _esc(b_info["invoice_id"]), _esc(b_info["invoice_id"])],
            ["Amount Paid", _esc(b_info["client_note_amount"]), _esc(b_info["response_amount"])],
            ["Payment Date", _esc(b_info["client_note_date"]), _esc(b_info["response_date"])],
            ["Internal Ref", _esc(b_info["internal_ref_detected"]), _esc(b_info["internal_ref_detected"])],
        ]
        story.append(make_table(rows, [3.6*cm, 6.8*cm, 6.8*cm]))
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            "Isolation notice: Client A documents, meeting transcripts, generated minutes, and cached outputs are excluded from this brief.",
            small_s,
        ))
    else:
        raise ValueError(f"Unknown matter_id: {matter_id}")

    doc.build(story)
    return buf.getvalue()
