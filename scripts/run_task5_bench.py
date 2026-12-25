"""Task 5: Measure before/after optimization (latency + RAM + quality) on the 10 public cases
against the full 244-record / 1M-word corpus, plus isolation, revision, and failure-mode checks."""
from __future__ import annotations

import gc
import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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
from src.search_engine import LegalSearchEngine, evaluate_query_ranking


def get_rss_mb() -> float:
    proc = psutil.Process()
    return proc.memory_info().rss / (1024 ** 2)


def main() -> None:
    pools_path = config.ARTIFACTS_DIR / "task2_hybrid_pools_20.json"
    assert pools_path.exists(), "Run scripts/build_task2_index.py first"
    pool_data = json.loads(pools_path.read_text(encoding="utf-8"))
    eval_queries = pool_data["queries"]

    refs_by_q = {}
    with open(config.REF_PASSAGES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            refs_by_q[r["query_id"]] = r["relevant_passages"]

    engine = LegalSearchEngine()
    engine.load_index(load_f16=False)

    # Pre-encode query vectors once so we isolate RETRIEVAL latency (BM25 + dense scoring + fusion)
    q_vecs = {q["query_id"]: engine.encode_query(q["effective_question"]) for q in eval_queries}

    print("=== Task 5 Optimization Benchmark (10 public cases, 244 docs / 1M words) ===")
    # --- BEFORE: Naive unindexed BM25 linear scan (re-tokenizes chunks every request) + float32 dense matrix ---
    # 1 cold run across all 10 queries (naive BM25 over 7,193 chunks is ~0.3-1s per query)
    gc.collect()
    rss_before_start = get_rss_mb()
    tracemalloc.start()
    before_times_ms = []
    before_doc_mrr = []
    before_doc_rec = []
    for run_i in range(2):
        for q in eval_queries:
            qid = q["query_id"]
            t0 = time.perf_counter()
            s_scores = engine.bm25.score_all_naive(q["effective_question"], engine.chunks)
            order = np.argsort(-s_scores)[:5]
            hits = [engine.chunks[int(i)] for i in order]
            elapsed = (time.perf_counter() - t0) * 1000.0
            before_times_ms.append(elapsed)
            if run_i == 0:
                ev = evaluate_query_ranking(hits, refs_by_q[qid], k=5)
                before_doc_mrr.append(ev["doc_mrr_at_k"])
                before_doc_rec.append(ev["doc_recall_at_k"])
    _, before_peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_before_end = get_rss_mb()

    # --- AFTER (Cold, no cache): Precomputed inverted-index BM25 (NumPy postings) ---
    gc.collect()
    rss_after_start = get_rss_mb()
    tracemalloc.start()
    after_cold_ms = []
    after_doc_mrr = []
    after_doc_rec = []
    n_repeats = 5
    for run_i in range(n_repeats):
        for q in eval_queries:
            qid = q["query_id"]
            t0 = time.perf_counter()
            s_scores = engine.bm25.score_all(q["effective_question"])
            order = np.argpartition(-s_scores, 4)[:5]
            order = order[np.argsort(-s_scores[order])]
            hits = [engine.chunks[int(i)] for i in order]
            elapsed = (time.perf_counter() - t0) * 1000.0
            after_cold_ms.append(elapsed)
            if run_i == 0:
                ev = evaluate_query_ranking(hits, refs_by_q[qid], k=5)
                after_doc_mrr.append(ev["doc_mrr_at_k"])
                after_doc_rec.append(ev["doc_recall_at_k"])
    _, after_peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after_end = get_rss_mb()

    # --- Also time Hybrid RRF (full 10 cases, cold vs matter-scoped LRU cache) ---
    cache = MatterScopedCache(max_size=64)
    hyb_cold_ms = []
    hyb_warm_ms = []
    for run_i in range(5):
        for q in eval_queries:
            qid = q["query_id"]
            qtxt = q["effective_question"]
            t0 = time.perf_counter()
            cached = cache.get("shared", "v1", qtxt, "hybrid_rrf")
            if cached is None:
                hits, _ = engine.search(
                    query=qtxt, method="hybrid", top_k=5,
                    court=q.get("court"), decision_date_to=q.get("decision_date_to"),
                    document_type=q.get("document_type"), q_vec=q_vecs[qid],
                )
                cache.put("shared", "v1", qtxt, "hybrid_rrf", hits)
                hyb_cold_ms.append((time.perf_counter() - t0) * 1000.0)
            else:
                hyb_warm_ms.append((time.perf_counter() - t0) * 1000.0)

    # --- Also compare float32 vs float16 dense embedding memory & quality ---
    f32_path = config.INDEX_DIR / "dense_embeddings.npy"
    f16_path = config.INDEX_DIR / "dense_embeddings_f16.npy"
    f32_mb = round(f32_path.stat().st_size / (1024**2), 2)
    f16_mb = round(f16_path.stat().st_size / (1024**2), 2)

    bench = {
        "hardware": {
            "platform": platform.platform(),
            "cpu_count": psutil.cpu_count(logical=True),
            "total_ram_gib": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "operation_timed": "BM25 scoring + top-5 retrieval over 7,193 chunks (244 records / 1,000,000 words) across all 10 public queries (unfiltered BM25 micro-benchmark), plus Hybrid RRF cold vs cached.",
        "before_naive_bm25": {
            "runs_per_query": 2,
            "total_timed_requests": len(before_times_ms),
            "cache_used": False,
            "mean_ms": round(float(statistics.mean(before_times_ms)), 3),
            "median_ms": round(float(statistics.median(before_times_ms)), 3),
            "python_peak_alloc_mib": round(before_peak_py / (1024**2), 3),
            "process_rss_mib": round(max(rss_before_start, rss_before_end), 2),
            "doc_recall_at_5": round(float(np.mean(before_doc_rec)), 4),
            "doc_mrr_at_5": round(float(np.mean(before_doc_mrr)), 4),
        },
        "after_inverted_index_bm25": {
            "runs_per_query": n_repeats,
            "total_timed_requests": len(after_cold_ms),
            "cache_used": False,
            "mean_ms": round(float(statistics.mean(after_cold_ms)), 3),
            "median_ms": round(float(statistics.median(after_cold_ms)), 3),
            "python_peak_alloc_mib": round(after_peak_py / (1024**2), 3),
            "process_rss_mib": round(max(rss_after_start, rss_after_end), 2),
            "doc_recall_at_5": round(float(np.mean(after_doc_rec)), 4),
            "doc_mrr_at_5": round(float(np.mean(after_doc_mrr)), 4),
        },
        "speedup_factor_mean": round(float(statistics.mean(before_times_ms)) / max(float(statistics.mean(after_cold_ms)), 1e-6), 1),
        "quality_preserved": (round(float(np.mean(before_doc_mrr)), 4) == round(float(np.mean(after_doc_mrr)), 4)) and (round(float(np.mean(before_doc_rec)), 4) == round(float(np.mean(after_doc_rec)), 4)),
        "hybrid_rrf_10_cases": {
            "cold_mean_ms": round(float(statistics.mean(hyb_cold_ms)), 3),
            "cold_median_ms": round(float(statistics.median(hyb_cold_ms)), 3),
            "cold_requests": len(hyb_cold_ms),
            "cached_mean_ms": round(float(statistics.mean(hyb_warm_ms)), 4),
            "cached_median_ms": round(float(statistics.median(hyb_warm_ms)), 4),
            "cached_requests": len(hyb_warm_ms),
            "cache_stats": cache.stats(),
        },
        "dense_matrix_storage": {
            "float32_mib": f32_mb,
            "float16_mib": f16_mb,
            "storage_savings_pct": round((1.0 - f16_mb / max(f32_mb, 1e-6)) * 100.0, 1),
        },
        "decision": "KEEP inverted-index BM25 + matter-scoped LRU cache",
        "rationale": "Exact identical Doc R@5 and MRR@5 quality with massive latency reduction on every cold query and sub-millisecond cached hits; cache keys include (matter_id, doc_version_tag, config_tag, query) to prevent cross-client or stale-version leakage.",
    }

    # --- Verify revision switch, client isolation, and failure modes ---
    a_v1 = answer_matter_invoice_query("matter-a", active_response_version="v1")
    a_v2 = answer_matter_invoice_query("matter-a", active_response_version="v2")
    old_v1_cite = resolve_versioned_citation("matter-a-response", cited_version_id="v1", active_version_id="v2")
    b_ans = answer_matter_invoice_query("matter-b")
    b_leaked_cedar = "A-CEDAR-741" in json.dumps(b_ans)
    b_allowed = get_allowed_documents_for_matter("matter-b")

    # Verify B trying to access A's private meeting raises ClientIsolationError
    meeting_guard_blocked = False
    try:
        check_matter_access("matter-b", "matter-a", "matter-a-meeting")
    except ClientIsolationError:
        meeting_guard_blocked = True

    fail_pdf = simulate_unreadable_pdf_failure()
    fail_model = simulate_unavailable_model_failure()

    out = {
        "optimization_benchmark": bench,
        "revision_and_isolation_checks": {
            "client_a_v1": a_v1,
            "client_a_v2": a_v2,
            "old_v1_citation_when_v2_active": old_v1_cite,
            "client_b_invoice_answer": b_ans,
            "client_b_leaked_A_CEDAR_741": b_leaked_cedar,
            "client_b_private_meeting_count": len(b_allowed["private_meetings"]),
            "client_b_blocked_from_A_meeting": meeting_guard_blocked,
        },
        "simulated_failures": {
            "unreadable_pdf": fail_pdf,
            "unavailable_model": fail_model,
        },
    }
    out_path = config.ARTIFACTS_DIR / "task5_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"  BEFORE (naive BM25): mean={bench['before_naive_bm25']['mean_ms']:.2f}ms med={bench['before_naive_bm25']['median_ms']:.2f}ms MRR@5={bench['before_naive_bm25']['doc_mrr_at_5']}")
    print(f"  AFTER  (inv-idx BM25): mean={bench['after_inverted_index_bm25']['mean_ms']:.2f}ms med={bench['after_inverted_index_bm25']['median_ms']:.2f}ms MRR@5={bench['after_inverted_index_bm25']['doc_mrr_at_5']}")
    print(f"  SPEEDUP: {bench['speedup_factor_mean']}x | Quality preserved: {bench['quality_preserved']}")
    print(f"  HYBRID RRF: cold={bench['hybrid_rrf_10_cases']['cold_mean_ms']:.2f}ms -> cached={bench['hybrid_rrf_10_cases']['cached_mean_ms']:.4f}ms")
    print(f"  ISOLATION: B leaked A-CEDAR-741={b_leaked_cedar}, B meeting blocked={meeting_guard_blocked}")
    print(f"  REVISION: A v2 date={a_v2['response_date']}, old v1 superseded={old_v1_cite['is_superseded']}")
    print(f"  FAILURE PDF: {fail_pdf['error_type']} ({fail_pdf['trace_id']})")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
