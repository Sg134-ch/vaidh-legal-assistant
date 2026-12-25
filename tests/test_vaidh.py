"""Verification tests for Vaidh Tasks 1-5."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import config
from src.dependability import (
    ClientIsolationError,
    MatterScopedCache,
    answer_matter_invoice_query,
    check_matter_access,
    get_allowed_documents_for_matter,
    resolve_versioned_citation,
    simulate_unavailable_model_failure,
    simulate_unreadable_pdf_failure,
)
from src.evidence_review import (
    compare_two_accounts,
    evaluate_all_claim_checks,
    extract_payment_fields_from_pdf,
    verify_claim_against_evidence,
)
from src.pdf_pipeline import check_duplicate_files, detect_text_corruption
from src.reranker import audit_training_pairs_leakage


def test_task1_duplicate_hindi_pdf():
    dup = check_duplicate_files(
        config.PACK_ROOT / "data/raw_pdfs/statute_contract_source_hi.pdf",
        config.PACK_ROOT / "data/raw_pdfs/statute_contract_source_hi_duplicate.pdf",
    )
    assert dup["identical_bytes"] is True
    assert dup["decision"] == "DUPLICATE_ALIAS"
    assert dup["sha256_a"] == dup["sha256_b"]


def test_task1_corpus_chunks_cover_244_records_and_1m_words():
    chunks_path = config.INDEX_DIR / "corpus_chunks.jsonl"
    assert chunks_path.exists()
    doc_ids = set()
    n_chunks = 0
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            doc_ids.add(c["document_id"])
            n_chunks += 1
    assert len(doc_ids) == 244
    assert n_chunks > 5000
    t1 = json.loads((config.ARTIFACTS_DIR / "task1_results.json").read_text(encoding="utf-8"))
    assert t1["chunk_stats"]["source_words"] == 1_000_000


def test_task1_hindi_corruption_detected():
    t1 = json.loads((config.ARTIFACTS_DIR / "task1_results.json").read_text(encoding="utf-8"))
    hi_pdf = next(r for r in t1["public_pdf_pages"] if r["document_id"] == "statute-contract-source-hi")
    assert hi_pdf["native_corruption_check"]["corrupted"] is True


def test_task1_english_ocr_cer_and_negation():
    t1 = json.loads((config.ARTIFACTS_DIR / "task1_results.json").read_text(encoding="utf-8"))
    en_ocr = next(r for r in t1["ocr_evaluation"] if r["document_id"] == "controlled-ocr-en")
    assert en_ocr["whitespace_nfkc"]["cer"] == 0.0
    assert en_ocr["whitespace_nfkc"]["negation_preserved"] is True
    assert en_ocr["whitespace_nfkc"]["numbers_preserved"] is True


def test_task3_checked_pairs_leakage_free():
    pairs_path = config.ARTIFACTS_DIR / "task3_checked_pairs.jsonl"
    assert pairs_path.exists()
    with open(pairs_path, "r", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    audit = audit_training_pairs_leakage(pairs)
    assert audit["passed"] is True, audit["violations"]
    assert audit["total_rows"] >= 60
    assert audit["distinct_questions"] >= 10
    assert audit["distinct_question_case_families"] >= 5
    assert audit["duplicate_rows"] == 0


def test_task4_dynamic_extraction_matches_reference_without_hardcoding():
    pet = extract_payment_fields_from_pdf(config.PACK_ROOT / "data/matters/matter-a/petition.pdf", "matter-a-petition", "v1", "petitioner")
    v1 = extract_payment_fields_from_pdf(config.PACK_ROOT / "data/matters/matter-a/response_v1.pdf", "matter-a-response", "v1", "respondent")
    v2 = extract_payment_fields_from_pdf(config.PACK_ROOT / "data/matters/matter-a/response_v2.pdf", "matter-a-response", "v2", "respondent")
    assert pet["payment_status"]["value"] == "partial_payment_asserted"
    assert pet["amount_paid"]["value"] == 80000
    assert pet["payment_date"]["value"] is None
    assert pet["payment_date"]["status"] == "missing"
    assert v1["payment_status"]["value"] == "full_payment_asserted"
    assert v1["amount_paid"]["value"] == 480000
    assert v1["payment_date"]["value"] == "2026-03-28"
    assert v2["payment_date"]["value"] == "2026-03-30"


def test_task4_claim_checks_counterfactual_and_isolation():
    res = evaluate_all_claim_checks(use_nli=False)
    by_id = {r["claim_id"]: r for r in res["results"]}
    assert by_id["C03"]["predicted_decision"] == "supported"
    assert by_id["C04"]["predicted_decision"] == "unsupported"
    assert by_id["C06"]["predicted_decision"] == "supported"
    assert by_id["C07"]["predicted_decision"] == "unsupported"
    assert "REDACTED" in by_id["C07"]["cited_evidence"]["exact_text"]
    assert res["accuracy"] == 1.0
    assert res["false_acceptance_rate"] == 0.0


def test_task5_client_isolation_and_revision_lineage():
    b_ans = answer_matter_invoice_query("matter-b")
    assert "A-CEDAR-741" not in json.dumps(b_ans)
    assert "B-LOTUS-963" in json.dumps(b_ans)
    assert b_ans["private_meeting_accessible"] is False

    b_allowed = get_allowed_documents_for_matter("matter-b")
    assert len(b_allowed["private_meetings"]) == 0
    assert all(d["matter_id"] == "matter-b" for d in b_allowed["private_documents"])

    with pytest.raises(ClientIsolationError):
        check_matter_access("matter-b", "matter-a", "matter-a-meeting")

    # Old citation still opens v1 and flags v2 exists
    cite = resolve_versioned_citation("matter-a-response", cited_version_id="v1", active_version_id="v2")
    assert cite["opened_version_id"] == "v1"
    assert cite["is_superseded"] is True
    assert "v2" in cite["newer_versions_available"]

    # Cache keys separate clients and versions
    c = MatterScopedCache()
    c.put("matter-a", "v1", "invoice date", "cfg1", {"date": "2026-03-28"})
    assert c.get("matter-a", "v2", "invoice date", "cfg1") is None
    assert c.get("matter-b", "v1", "invoice date", "cfg1") is None
    assert c.get("matter-a", "v1", "invoice date", "cfg1") == {"date": "2026-03-28"}


def test_task5_structured_failure_diagnostics():
    f_pdf = simulate_unreadable_pdf_failure()
    assert f_pdf["ok"] is False
    assert f_pdf["failed_step"] == "task1_pdf_ingestion"
    assert f_pdf["trace_id"].startswith("TRACE-")
    assert not (config.ARTIFACTS_DIR / "_simulated_corrupt.pdf").exists()

    f_mod = simulate_unavailable_model_failure()
    assert f_mod["ok"] is False
    assert f_mod["failed_step"] == "model_loading"
    assert f_mod["trace_id"].startswith("TRACE-")


def test_audit_regression_fixes():
    # 1. AMOUNT regex no longer captures trailing comma on statute page 31
    t1 = json.loads((config.ARTIFACTS_DIR / "task1_results.json").read_text(encoding="utf-8"))
    st_page = next(r for r in t1["public_pdf_pages"] if r["document_id"] == "statute-contract-extract-source")
    for ent in st_page["entities"]:
        if ent["label"] == "AMOUNT":
            assert not ent["text"].endswith(","), f"Trailing comma in {ent['text']}"
    assert t1["ner_evaluation"]["sample_documents"] == 5

    # 2. Statute Section 74 graph snippet starts cleanly at heading
    gdata = json.loads((config.ARTIFACTS_DIR / "task2_graph.json").read_text(encoding="utf-8"))
    s74_edges = [e for e in gdata["edges"] if e["target"] == "STATUTE_SEC:ICA_1872#S74" and e["relation"] == "defines_section"]
    assert s74_edges and s74_edges[0]["supporting_passage"].startswith("74. Compensation")

    # 3. Client A minutes tags S044 missing-deadline note honestly
    mins = json.loads((config.ARTIFACTS_DIR / "task4_client_a_minutes.json").read_text(encoding="utf-8"))
    s044 = [d for d in mins["decisions"] if d["span_id"] == "S044"]
    assert s044 and s044[0]["decision_status"] == "missing_deadline_or_assignee_note"


def test_task2_and_task3_artifacts_if_built():
    t2_path = config.ARTIFACTS_DIR / "task2_results.json"
    if t2_path.exists():
        t2 = json.loads(t2_path.read_text(encoding="utf-8"))
        assert t2["coverage"]["source_records"] == 244
        assert t2["coverage"]["source_words"] == 1_000_000
        assert 10 <= t2["graph_summary"]["selected_record_count"] <= 15
    t3_path = config.ARTIFACTS_DIR / "task3_results.json"
    if t3_path.exists():
        t3 = json.loads(t3_path.read_text(encoding="utf-8"))
        assert len(t3["public_eval_per_query"]["hybrid"]) == 10
        assert len(t3["public_eval_per_query"]["pairwise_ranknet"]) == 10
        assert len(t3["public_eval_per_query"]["pointwise_bce"]) == 10


def test_client_brief_pdf_export_and_isolation():
    import pymupdf
    from src.report_export import generate_client_brief_pdf

    pdf_a = generate_client_brief_pdf("matter-a", "v2")
    assert pdf_a.startswith(b"%PDF-") and len(pdf_a) > 1500
    doc_a = pymupdf.open(stream=pdf_a, filetype="pdf")
    txt_a = "\n".join(p.get_text("text") for p in doc_a)
    doc_a.close()
    assert "2026-03-30" in txt_a and "missing" in txt_a

    pdf_b = generate_client_brief_pdf("matter-b", "v1")
    assert pdf_b.startswith(b"%PDF-") and len(pdf_b) > 1000
    doc_b = pymupdf.open(stream=pdf_b, filetype="pdf")
    txt_b = "\n".join(p.get_text("text") for p in doc_b)
    doc_b.close()
    assert "B-LOTUS-963" in txt_b and "A-CEDAR-741" not in txt_b
    assert "Nisha" not in txt_b and "Arjun" not in txt_b


def test_task4_nli_comparison_artifact():
    p = config.ARTIFACTS_DIR / "task4_nli_comparison.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["rule_only"]["correct_count"] == 9
    assert data["rule_plus_nli"]["correct_count"] == 7
    assert data["rule_plus_nli"]["false_acceptance_rate_pct"] == 0.0
    assert "needs review" in data["rule_plus_nli"]["decision_counts"]
    assert data["rule_plus_nli_prefixed"]["correct_count"] == 9
    assert data["rule_plus_nli_prefixed"]["false_acceptance_rate_pct"] == 0.0


def test_devanagari_digit_normalization_and_nli_prefix_no_leak():
    from src.evidence_review import _build_evidence_premise
    from src.pdf_pipeline import normalize_devanagari_digits

    assert normalize_devanagari_digits("४,८०,००० / ८०,००० / 2O२६") == "4,80,000 / 80,000 / 2O26"
    t1 = json.loads((config.ARTIFACTS_DIR / "task1_results.json").read_text(encoding="utf-8"))
    hi_ocr = next(r for r in t1["ocr_evaluation"] if r["document_id"] == "controlled-ocr-hi")
    assert hi_ocr["whitespace_nfkc_digits"]["cer_pct"] < hi_ocr["whitespace_nfkc"]["cer_pct"]
    assert "4,80,000" in hi_ocr["whitespace_nfkc_digits"]["numbers_hyp"]
    assert "80,000" in hi_ocr["whitespace_nfkc_digits"]["numbers_hyp"]
    assert "004" in hi_ocr["whitespace_nfkc_digits"]["numbers_hyp"]
    assert hi_ocr["whitespace_nfkc_digits"]["numbers_preserved"] is False  # honest: 2O26 still has letter O

    premise = _build_evidence_premise("matter-a-response", "v1", "It states that INR 480,000 was paid on 28 March 2026.")
    assert "HORIZON ASSEMBLIES - RESPONSE V1" in premise
    assert "response_v1.pdf" in premise
    assert "It states that INR 480,000" in premise
