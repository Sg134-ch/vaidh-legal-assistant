"""Render TECHNICAL_REPORT.md summary into a clean <=2-page TECHNICAL_REPORT.pdf using reportlab."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def build_pdf(out_path: Path) -> None:
    t1 = json.loads((config.ARTIFACTS_DIR / "task1_results.json").read_text(encoding="utf-8"))
    t2 = json.loads((config.ARTIFACTS_DIR / "task2_results.json").read_text(encoding="utf-8"))
    t3 = json.loads((config.ARTIFACTS_DIR / "task3_results.json").read_text(encoding="utf-8"))
    t4 = json.loads((config.ARTIFACTS_DIR / "task4_results.json").read_text(encoding="utf-8"))
    t5 = json.loads((config.ARTIFACTS_DIR / "task5_results.json").read_text(encoding="utf-8"))
    audit = json.loads((config.ARTIFACTS_DIR / "task3_pair_audit.json").read_text(encoding="utf-8"))

    doc = SimpleDocTemplate(
        str(out_path), pagesize=A4,
        leftMargin=1.5*cm, rightMargin=1.5*cm, topMargin=1.4*cm, bottomMargin=1.4*cm,
    )
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=styles["Heading1"], fontSize=14, textColor=colors.HexColor("#7f1d1d"), spaceAfter=4)
    h2_s = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=10.5, textColor=colors.HexColor("#1e293b"), spaceBefore=7, spaceAfter=2)
    body_s = ParagraphStyle("B", parent=styles["Normal"], fontSize=8.3, leading=11, spaceAfter=3)
    small_s = ParagraphStyle("S", parent=styles["Normal"], fontSize=7.4, leading=9.5, textColor=colors.HexColor("#475569"))

    def mk_table(data, col_widths=None):
        tbl = Table(data, colWidths=col_widths, hAlign="LEFT")
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7f1d1d")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.4),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return tbl

    story = []
    story.append(Paragraph("Vaidh: Applied AI Legal Assistant — Technical Report", title_s))
    story.append(Paragraph("Exploration Lab, IIT Kanpur · Applied AI Developer Assignment · Local CPU Pipeline (No Paid APIs)", small_s))
    story.append(Spacer(1, 4))

    # 1. Architecture & Task 1
    story.append(Paragraph("1. System Overview & Task 1 (Document Processing, OCR, NER & Chunking)", h2_s))
    en_ocr = next(r for r in t1["ocr_evaluation"] if r["document_id"] == "controlled-ocr-en")
    hi_ocr = next(r for r in t1["ocr_evaluation"] if r["document_id"] == "controlled-ocr-hi")
    ne = t1["ner_evaluation"]
    dup = t1["duplicate_check"]
    t4_nli_path = config.ARTIFACTS_DIR / "task4_nli_comparison.json"
    t4_nli = json.loads(t4_nli_path.read_text(encoding="utf-8")) if t4_nli_path.exists() else None

    story.append(Paragraph(
        f"Vaidh is a single modular Streamlit application backed by reproducible scripts in <i>vaidh_app/</i>. "
        f"Task 1 processes only the four required public PDF pages and five one-page client PDFs (plus a live drag-and-drop uploader) using PyMuPDF native extraction, "
        f"Unicode NFKC ligature normalization (preserving offsets and negation words like 'not'), Devanagari matra-order corruption detection, "
        f"and two-stage local OCR fallback (Windows WinRT OCR first, then EasyOCR <i>hi,en</i>). "
        f"The Hindi Contract Act PDF (page 2) was flagged corrupted (6.6% leading-matra words) and recovered cleanly by EasyOCR (2,783 chars). "
        f"The English synthetic scan achieved <b>{en_ocr['whitespace_nfkc']['cer_pct']}%</b> WS+NFKC CER ({en_ocr['exact']['cer_pct']}% exact, negations &amp; numbers preserved). "
        f"The Hindi synthetic scan achieved <b>{hi_ocr['whitespace_nfkc']['cer_pct']}%</b> raw WS+NFKC CER ({hi_ocr['exact']['cer_pct']}% exact, 4/4 Hindi negations preserved). "
        f"Adding Devanagari→ASCII digit normalization (<i>0-9</i>) lowered CER to <b>{hi_ocr.get('whitespace_nfkc_digits', hi_ocr['whitespace_nfkc'])['cer_pct']}%</b> (3/4 numbers matched; "
        f"<i>numbers_preserved</i> remains <i>False</i> honestly because EasyOCR read '0' as 'O' in <i>2O26</i>). "
        f"Duplicate detection confirmed exact byte identity ({dup['size_a_bytes']:,} B, SHA-256 {dup['sha256_a'][:12]}...) as <b>{dup['decision']}</b>.",
        body_s,
    ))
    story.append(Paragraph(
        f"Hybrid rule NER scored P={ne['precision']:.4f}, R={ne['recall']:.4f}, F1={ne['f1']:.4f} on {ne['sample_documents']} checked pages ({ne['total_gold_entities']} entities; missed Act 6 of 1899 and Government of India on Contract Act p31). "
        f"All <b>{t1['chunk_stats']['source_records']} records / {t1['chunk_stats']['source_words']:,} words</b> were chunked into <b>{t1['chunk_stats']['total_chunks']:,} passages</b> (180 words, 40 overlap) with verified Unicode offsets.",
        body_s,
    ))

    # 2. Task 2
    story.append(Paragraph("2. Task 2 (Full-Corpus Search, Cited QA & GraphRAG)", h2_s))
    s2 = t2["summary_table"]
    g_sum = t2["graph_summary"]
    g_avg = t2["graph_avg"]
    t2_rows = [["Method (10 queries, 244 docs / 1M words)", "Doc R@5", "Doc MRR@5", "Pass R@5", "Pass MRR@5"]]
    for m in ("sparse", "dense", "hybrid"):
        r = s2[m]
        t2_rows.append([m.upper(), f"{r['doc_recall_at_5']:.4f}", f"{r['doc_mrr_at_5']:.4f}", f"{r['passage_recall_at_5']:.4f}", f"{r['passage_mrr_at_5']:.4f}"])
    story.append(mk_table(t2_rows, [7.2*cm, 2.5*cm, 2.6*cm, 2.5*cm, 2.6*cm]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"Sparse (inverted-index BM25, k1=1.5, b=0.75) and Dense (<i>all-MiniLM-L6-v2</i>, 384-d) each index all 7,193 chunks; "
        f"Hybrid fuses them via Reciprocal Rank Fusion (k=60). Matching rule: doc-level deduplicates <i>document_id</i> before top-5; "
        f"passage-level requires same doc + SHA-256 and ≥25% reference span overlap. Q10 is dynamically derived from Client A's petition.pdf without typing. "
        f"A reusable NetworkX subgraph of <b>{g_sum['selected_record_count']} public records</b> ({g_sum['node_count']} nodes, {g_sum['edge_count']} source-backed edges, {g_sum['ambiguous_edge_count']} ambiguous bare-section links flagged) "
        f"was tested on Q01, Q03, and Q09 obeying all filters: Graph OFF → ON Doc MRR@5 = {g_avg['graph_off']['doc_mrr_at_5']:.4f} → {g_avg['graph_on']['doc_mrr_at_5']:.4f}, "
        f"Pass MRR@5 = {g_avg['graph_off']['passage_mrr_at_5']:.4f} → {g_avg['graph_on']['passage_mrr_at_5']:.4f}.",
        body_s,
    ))

    # 3. Task 3
    story.append(Paragraph("3. Task 3 (Trained Passage Reranker & Single-Choice Ablation)", h2_s))
    s3 = t3["public_eval_summary"]
    t3_rows = [["Model (Same 20-cand Hybrid Pool, Q01–Q10)", "Doc R@5", "Doc MRR@5", "Pass R@5", "Pass MRR@5"]]
    for m in ("hybrid", "pointwise_bce", "pairwise_ranknet"):
        r = s3[m]
        tag = " *" if m == t3["validation_selected_model"] else ""
        t3_rows.append([m + tag, f"{r['doc_recall_at_5']:.4f}", f"{r['doc_mrr_at_5']:.4f}", f"{r['passage_recall_at_5']:.4f}", f"{r['passage_mrr_at_5']:.4f}"])
    story.append(mk_table(t3_rows, [7.2*cm, 2.5*cm, 2.6*cm, 2.5*cm, 2.6*cm]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"We curated <b>{audit['total_rows']} verified pairs</b> ({audit['train_rows']} train / {audit['val_rows']} val across {len(audit['train_case_families'])} / {len(audit['val_case_families'])} disjoint <i>train</i> case families, "
        f"0 duplicates, 0 leakage violations, 0 public-ref 8-gram overlaps). Both configs use 10 frozen-embedding + lexical/phrase/section-match features "
        f"and differ <b>only</b> in training objective: <i>pointwise_bce</i> vs <i>pairwise_ranknet</i> (Burges et al., ICML 2005). "
        f"Validation MRR@5 selected <b>{t3['validation_selected_model']}</b> (*); both models were then retrained on all 80 pairs and frozen before public evaluation. "
        f"<b>Limitation:</b> small N (80 pairs) from non-Contract-Act families limits fine-grained statutory re-ordering.",
        body_s,
    ))

    # 4. Task 4
    story.append(Paragraph("4. Task 4 (Evidence Review, Claim Verification & Meeting Role Classifier)", h2_s))
    cc = t4["part1_evidence_review"]["claim_checks_evaluation"]
    p2 = t4["part2_meeting_classifier"]
    nli_line = ""
    if t4_nli:
        rn = t4_nli["rule_plus_nli"]
        rp = t4_nli.get("rule_plus_nli_prefixed")
        ro = t4_nli["rule_only"]
        pref_part = (
            f" After adding manifest-metadata context prefixing (citing only PDF title/filename, never claim text) to resolve 'It states...' anaphora, "
            f"Rule+NLI rose from <b>{rn['accuracy_pct']}% → {rp['accuracy_pct']}% ({rp['correct_count']}/9, FAR={rp['false_acceptance_rate_pct']}%, needs review={rp['decision_counts'].get('needs review', 0)})</b>."
            if rp else ""
        )
        nli_line = (
            f" Optional <i>nli-deberta-v3-small</i> ablation: Rule-only {ro['accuracy_pct']}% ({ro['elapsed_ms']} ms) vs "
            f"earlier isolated Rule+NLI {rn['accuracy_pct']}% (FAR={rn['false_acceptance_rate_pct']}%, needs review={rn['decision_counts'].get('needs review', 0)} on C03/C06)."
            f"{pref_part}"
        )
    story.append(Paragraph(
        f"<b>Part 1 — Dynamic Comparison &amp; Claims:</b> All three payment fields are extracted dynamically from selected PDFs (never hardcoded or populated from reference files). "
        f"Petition receipt date stays <i>missing</i>; switching response v1→v2 updates 28 March→30 March 2026 while preserving v1 citations with a superseded banner. "
        f"A one-click ReportLab button exports a client-scoped PDF Evidence Brief. "
        f"On C01–C09 (with <i>reference_status</i> used strictly for scoring): <b>Accuracy = {cc['accuracy_pct']}% ({cc['correct_count']}/{cc['total_claims']})</b>, "
        f"<b>False Acceptance Rate = {cc['false_acceptance_rate_pct']}%</b>, supported accepted = {cc['supported_accepted']}, needs review = {cc['decision_counts'].get('needs review', 0)}. "
        f"Counterfactual C03→C04 flipped <i>supported → unsupported</i>; C07 was rejected without exposing Client B text.{nli_line}",
        body_s,
    ))
    story.append(PageBreak())
    story.append(Paragraph(
        f"<b>Task 4, Part 2 — Contextual Meeting Role Classifier:</b> Frozen 6-layer <i>all-MiniLM-L6-v2</i> encoder producing separate "
        f"[<i>h<sub>target</sub>, h<sub>prev</sub>, h<sub>next</sub></i>] embeddings (1152-d) into a trainable residual bottleneck adapter (1152→256→1152) + 12-class head "
        f"({p2['trainable_params']:,}/{p2['total_params']:,} params trainable, 2.33 MiB checkpoint). "
        f"Identical labels, supplied spans, and [Prev | Next] context rules before/after training. Trained on 80 train meetings (3,893 spans) with inverse-sqrt class weights; "
        f"best epoch ({p2['best_epoch']}) chosen strictly on dev macro-F1 ({p2['best_dev_macro_f1']*100:.2f}%). "
        f"On 10 held-out <i>public_eval</i> meetings (337 spans): <b>Macro-F1 improved from {p2['initial_public_eval']['macro_f1_pct']}% → {p2['finetuned_public_eval']['macro_f1_pct']}% (+{p2['macro_f1_delta_pts']} pts)</b>, "
        f"accuracy {p2['initial_public_eval']['accuracy']*100:.1f}% → {p2['finetuned_public_eval']['accuracy']*100:.1f}%. "
        f"On Client A's unseen hand-authored meeting (45 spans): 48.9% acc / 29.8% macro-F1 (template gap). "
        f"Client A minutes are built purely from predicted roles beside Client A's documents, preserving 'not stated' assignees/deadlines, tagging S044 as a missing-deadline note, and keeping tentative proposals separate from active actions.",
        body_s,
    ))

    # Per-class compact table (clean non-overlapping labels, full A4 width = 18.0 cm)
    short_map = {
        "LEGAL_REFERENCE": "LEGAL_REF",
        "LEGAL_INTERPRETATION": "LEGAL_INTERP",
        "DOCUMENT_STATUS": "DOC_STATUS",
        "RECOMMENDATION": "RECOMMEND",
        "SCHEDULED_EVENT": "SCHED_EVENT",
        "OPEN_QUESTION": "OPEN_QUESTION",
    }
    init_pc = {r["label"]: r for r in p2["initial_public_eval"]["per_class"]}
    pc_rows = [["Role", "N", "Init", "P", "R", "F1", "Role", "N", "Init", "P", "R", "F1"]]
    pcs = p2["finetuned_public_eval"]["per_class"]
    for i in range(6):
        a, b = pcs[i], pcs[i + 6]
        pc_rows.append([
            short_map.get(a["label"], a["label"]), str(a["support"]), f"{init_pc[a['label']]['f1']:.2f}", f"{a['precision']:.2f}", f"{a['recall']:.2f}", f"{a['f1']:.2f}",
            short_map.get(b["label"], b["label"]), str(b["support"]), f"{init_pc[b['label']]['f1']:.2f}", f"{b['precision']:.2f}", f"{b['recall']:.2f}", f"{b['f1']:.2f}",
        ])
    story.append(mk_table(pc_rows, [3.2*cm, 0.85*cm, 1.05*cm, 1.25*cm, 1.25*cm, 1.25*cm, 3.2*cm, 0.85*cm, 1.05*cm, 1.25*cm, 1.25*cm, 1.25*cm]))
    story.append(Spacer(1, 6))

    # 5. Task 5
    story.append(Paragraph("5. Task 5 (Dependability, Client Isolation, Benchmarks & Scaling)", h2_s))
    b = t5["optimization_benchmark"]
    bef, aft = b["before_naive_bm25"], b["after_inverted_index_bm25"]
    t5_rows = [
        ["Config (10 public cases, 1M words)", "Runs/Q", "Cache", "Mean (ms)", "Med (ms)", "Peak Alloc", "Doc MRR@5"],
        ["BEFORE: Naive BM25 (unfiltered)", str(bef["runs_per_query"]), "No", f"{bef['mean_ms']:.2f}", f"{bef['median_ms']:.2f}", f"{bef['python_peak_alloc_mib']:.2f} MiB", f"{bef['doc_mrr_at_5']:.4f}"],
        ["AFTER: Inverted BM25 (unfiltered)", str(aft["runs_per_query"]), "No", f"{aft['mean_ms']:.2f}", f"{aft['median_ms']:.2f}", f"{aft['python_peak_alloc_mib']:.2f} MiB", f"{aft['doc_mrr_at_5']:.4f}"],
        ["Hybrid RRF (filtered, cold)", "1", "No", f"{b['hybrid_rrf_10_cases']['cold_mean_ms']:.2f}", f"{b['hybrid_rrf_10_cases']['cold_median_ms']:.2f}", "—", f"{s2['hybrid']['doc_mrr_at_5']:.4f}"],
        ["Hybrid RRF (matter-scoped cache)", "4", "Yes", f"{b['hybrid_rrf_10_cases']['cached_mean_ms']:.4f}", f"{b['hybrid_rrf_10_cases']['cached_median_ms']:.4f}", "—", f"{s2['hybrid']['doc_mrr_at_5']:.4f}"],
    ]
    story.append(mk_table(t5_rows, [5.6*cm, 1.3*cm, 1.2*cm, 2.0*cm, 2.0*cm, 2.3*cm, 2.0*cm]))
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"Replacing naive per-query BM25 scanning with a precomputed NumPy inverted index yielded a <b>{b['speedup_factor_mean']}x speedup</b> with exact identical retrieval quality "
        f"(preserved={b['quality_preserved']}). Client isolation strictly scopes documents, meetings, minutes, and LRU cache keys by <i>(matter_id, doc_version, config, query)</i>: "
        f"switching to Client B never leaks <i>A-CEDAR-741</i> or Client A's <i>public_eval</i> meeting. Structured error handlers return JSON trace IDs for corrupted PDFs and missing checkpoints. "
        f"<b>Scaling:</b> at 10–100× corpus size, offline dense encoding and exact float32 matmul slow first; GPU helps offline encoding/training, while ANN (FAISS HNSW) + float16 ({b['dense_matrix_storage']['storage_savings_pct']}% storage saved) best address online query latency. "
        f"<b>Disclosures:</b> built locally using PyMuPDF, WinRT OCR, EasyOCR (Hindi fallback), scikit-learn/NumPy, PyTorch, HuggingFace Transformers, Sentence-Transformers, NetworkX, Streamlit, Plotly, ReportLab, and AI coding assistance; no paid APIs used.",
        body_s,
    ))

    doc.build(story)
    print("Generated PDF:", out_path)


if __name__ == "__main__":
    build_pdf(config.BASE_DIR / "TECHNICAL_REPORT.pdf")
