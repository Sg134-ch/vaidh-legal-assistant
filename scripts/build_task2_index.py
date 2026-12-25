"""Build full 244-record / 1M-word Sparse BM25 & Dense MiniLM indexes + run Task 2 & GraphRAG evaluations."""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.graph_rag import build_legal_subgraph, expand_with_graph, serialize_graph
from src.search_engine import (
    BM25Index,
    LegalSearchEngine,
    derive_petition_question,
    evaluate_query_ranking,
    generate_extractive_answer,
)


def main() -> None:
    chunks_path = config.INDEX_DIR / "corpus_chunks.jsonl"
    assert chunks_path.exists(), "Run scripts/run_task1.py first to create corpus_chunks.jsonl"

    # Load all chunks
    chunks = []
    chunks_by_doc = defaultdict(list)
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            ch = json.loads(line)
            chunks.append(ch)
            chunks_by_doc[ch["document_id"]].append(ch)

    # Load raw docs for graph & verification
    docs_by_id = {}
    total_words = 0
    with open(config.CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            docs_by_id[d["document_id"]] = d
            total_words += len(d["text"].split())

    print(f"Loaded {len(docs_by_id)} docs / {total_words} words / {len(chunks)} chunks")
    assert len(docs_by_id) == 244 and total_words == 1_000_000

    # 1. Build BM25 inverted index
    t0 = time.perf_counter()
    bm25 = BM25Index(k1=1.5, b=0.75).fit([c["text"] for c in chunks])
    bm25.save(config.INDEX_DIR / "bm25_index.pkl")
    bm25_build_s = round(time.perf_counter() - t0, 2)
    print(f"Built BM25 index in {bm25_build_s}s (vocab={len(bm25.idf)}, docs={bm25.n_docs})")

    # 2. Build Dense embeddings (all-MiniLM-L6-v2, L2-normalized)
    emb_path = config.INDEX_DIR / "dense_embeddings.npy"
    emb_f16_path = config.INDEX_DIR / "dense_embeddings_f16.npy"
    dense_build_s = 0.0
    if emb_path.exists():
        embs = np.load(str(emb_path))
        if embs.shape[0] != len(chunks):
            emb_path.unlink()
    if not emb_path.exists():
        t1 = time.perf_counter()
        from sentence_transformers import SentenceTransformer
        model = config.load_sentence_transformer(config.EMBEDDING_MODEL_NAME, device="cpu")
        texts = [c["text"] for c in chunks]
        # Compact batch size to stay well within low free RAM
        embs = model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        np.save(str(emb_path), embs)
        np.save(str(emb_f16_path), embs.astype(np.float16))
        dense_build_s = round(time.perf_counter() - t1, 2)
        print(f"Built Dense index in {dense_build_s}s shape={embs.shape} dtype={embs.dtype}")
    else:
        print(f"Reused Dense index shape={embs.shape}")
        if not emb_f16_path.exists():
            np.save(str(emb_f16_path), embs.astype(np.float16))

    # Save coverage record
    coverage = {
        "source_records": len(docs_by_id),
        "source_words": total_words,
        "total_chunks": len(chunks),
        "bm25_vocab_size": len(bm25.idf),
        "bm25_build_seconds": bm25_build_s,
        "dense_model": config.EMBEDDING_MODEL_NAME,
        "dense_embedding_dim": int(embs.shape[1]),
        "dense_build_seconds": dense_build_s,
        "dense_f32_mb": round(embs.nbytes / (1024**2), 2),
        "dense_f16_mb": round(embs.astype(np.float16).nbytes / (1024**2), 2),
        "hybrid_fusion": f"Reciprocal Rank Fusion (k={config.RRF_K})",
        "eval_matching_rule": {
            "top_k": config.EVAL_TOP_K,
            "document_level": "Exact document_id match; deduplicate preserving rank order before top-5.",
            "passage_level": f"Same document_id and text_sha256 with >= {int(config.PASSAGE_OVERLAP_THRESHOLD*100)}% of reference span chars overlapped; count each reference once.",
        },
    }
    (config.INDEX_DIR / "index_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    # 3. Load engine and evaluate Sparse, Dense, Hybrid on Q01-Q10
    engine = LegalSearchEngine()
    engine.load_index()

    with open(config.QUERIES_PATH, "r", encoding="utf-8") as f:
        queries = [json.loads(line) for line in f]
    refs_by_q = {}
    with open(config.REF_PASSAGES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            refs_by_q[r["query_id"]] = r["relevant_passages"]

    # Derive Q10 dynamically from Client A petition.pdf
    q10_derived = derive_petition_question()
    print("\nQ10 derived question:", q10_derived["derived_question"])

    eval_queries = []
    for q in queries:
        item = dict(q)
        if q["input_type"] == "petition":
            item["effective_question"] = q10_derived["derived_question"]
            item["petition_derivation"] = q10_derived
        else:
            item["effective_question"] = q["question"]
        eval_queries.append(item)

    method_results = {"sparse": [], "dense": [], "hybrid": []}
    hybrid_pools = {}
    sample_answers = {}

    for q in eval_queries:
        qid = q["query_id"]
        qtxt = q["effective_question"]
        court = q.get("court")
        date_to = q.get("decision_date_to")
        doc_type = q.get("document_type")
        q_vec = engine.encode_query(qtxt)
        refs = refs_by_q[qid]

        for method in ("sparse", "dense", "hybrid"):
            hits, meta = engine.search(
                query=qtxt,
                method=method,
                top_k=config.HYBRID_POOL_SIZE,
                court=court,
                decision_date_to=date_to,
                document_type=doc_type,
                q_vec=q_vec,
            )
            scores = evaluate_query_ranking(hits, refs, k=config.EVAL_TOP_K)
            method_results[method].append({
                "query_id": qid,
                "question": qtxt,
                "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
                "meta": meta,
                "metrics": scores,
                "top5": [
                    {
                        "rank": h["rank"],
                        "chunk_id": h["chunk_id"],
                        "document_id": h["document_id"],
                        "title": h["title"],
                        "score": round(h["score"], 5),
                        "decision_date": h["decision_date"],
                        "pdf_page": h["pdf_page"],
                    }
                    for h in hits[:5]
                ],
            })
            if method == "hybrid":
                hybrid_pools[qid] = hits
                if qid in ("Q01", "Q03", "Q09", "Q10"):
                    sample_answers[qid] = generate_extractive_answer(qtxt, hits)

    summary_table = {}
    print("\n=== Task 2 Retrieval Summary (10 queries, full 244 docs / 1M words) ===")
    for method in ("sparse", "dense", "hybrid"):
        rows = method_results[method]
        d_rec = float(np.mean([r["metrics"]["doc_recall_at_k"] for r in rows]))
        d_mrr = float(np.mean([r["metrics"]["doc_mrr_at_k"] for r in rows]))
        p_rec = float(np.mean([r["metrics"]["passage_recall_at_k"] for r in rows]))
        p_mrr = float(np.mean([r["metrics"]["passage_mrr_at_k"] for r in rows]))
        summary_table[method] = {
            "doc_recall_at_5": round(d_rec, 4),
            "doc_mrr_at_5": round(d_mrr, 4),
            "passage_recall_at_5": round(p_rec, 4),
            "passage_mrr_at_5": round(p_mrr, 4),
        }
        print(f"  {method:7s}: Doc R@5={d_rec:.4f} MRR@5={d_mrr:.4f} | Pass R@5={p_rec:.4f} MRR@5={p_mrr:.4f}")

    # Save 20-candidate Hybrid pools for Task 3 frozen reranker comparison!
    pools_path = config.ARTIFACTS_DIR / "task2_hybrid_pools_20.json"
    pools_path.write_text(json.dumps({
        "max_pool_size": config.HYBRID_POOL_SIZE,
        "queries": eval_queries,
        "pools": hybrid_pools,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. Build reusable 13-record GraphRAG subgraph & evaluate Graph Off vs On on 3 cases (Q01, Q03, Q09)
    # Include the 3 statutory extracts + core reference judgments + related judgments citing Section 73/74
    seed_ids = [
        "statute-contract-extract",
        "statute-arbitration-extract",
        "statute-limitation-extract",
        "sc-796c056cd27c4167",  # Fateh Chand (Q01)
        "sc-7e4e483983b04ca5",  # Maula Bux (Q02)
        "sc-2438a5933b0f5db1",  # ONGC v Saw Pipes (Q03)
        "sc-a2ed0c333c005b26",  # Kailash Nath (cites Fateh Chand, Maula Bux, Saw Pipes, s.74)
        "sc-74f1b1c23655d62b",  # Gujarat vs Saw Pipes
        "sc-efbf193a24e75f12",  # R.L. Kalathia (Q04/Q10)
        "sc-ab2a746e4d3deaf9",  # Boghara Polyfab (Q10)
        "sc-8fcec41b4f558d04",  # Satyabrata Ghose (Q07)
        "sc-cda23a965265eca6",  # K.K. Modi (Q08)
        "sc-abaf0e20b5b849c1",  # BSNL v Nortel (Q06)
    ]
    graph, g_summary = build_legal_subgraph(docs_by_id, seed_ids, chunks_by_doc)
    serialize_graph(graph, g_summary, config.ARTIFACTS_DIR / "task2_graph.json")
    print(f"\nBuilt GraphRAG subgraph: {g_summary['selected_record_count']} records, {g_summary['node_count']} nodes, {g_summary['edge_count']} edges (ambiguous={g_summary['ambiguous_edge_count']})")

    graph_test_ids = ["Q01", "Q03", "Q09"]
    graph_eval = []
    for q in eval_queries:
        if q["query_id"] not in graph_test_ids:
            continue
        qid = q["query_id"]
        qtxt = q["effective_question"]
        court = q.get("court")
        date_to = q.get("decision_date_to")
        doc_type = q.get("document_type")
        base_hits = hybrid_pools[qid]
        refs = refs_by_q[qid]

        off_scores = evaluate_query_ranking(base_hits, refs, k=config.EVAL_TOP_K)
        off_answer = generate_extractive_answer(qtxt, base_hits[:5])

        on_hits, trace = expand_with_graph(
            query=qtxt,
            base_hits=base_hits,
            graph=graph,
            chunks_by_doc=chunks_by_doc,
            docs_by_id=docs_by_id,
            court=court,
            decision_date_to=date_to,
            document_type=doc_type,
            max_added=2,
            top_k=5,
        )
        on_scores = evaluate_query_ranking(on_hits, refs, k=config.EVAL_TOP_K)
        on_answer = generate_extractive_answer(qtxt, on_hits[:5])

        graph_eval.append({
            "query_id": qid,
            "question": qtxt,
            "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
            "graph_off_metrics": off_scores,
            "graph_on_metrics": on_scores,
            "graph_off_answer": off_answer,
            "graph_on_answer": on_answer,
            "graph_trace": trace,
        })
        print(f"  [GRAPH {qid}] Doc MRR@5: {off_scores['doc_mrr_at_k']:.4f} -> {on_scores['doc_mrr_at_k']:.4f} | Pass MRR@5: {off_scores['passage_mrr_at_k']:.4f} -> {on_scores['passage_mrr_at_k']:.4f} | injected={len(trace['injected_passages'])} blocked={len(trace['skipped_by_filter'])}")

    g_avg = {
        "graph_off": {
            "doc_recall_at_5": round(float(np.mean([r["graph_off_metrics"]["doc_recall_at_k"] for r in graph_eval])), 4),
            "doc_mrr_at_5": round(float(np.mean([r["graph_off_metrics"]["doc_mrr_at_k"] for r in graph_eval])), 4),
            "passage_recall_at_5": round(float(np.mean([r["graph_off_metrics"]["passage_recall_at_k"] for r in graph_eval])), 4),
            "passage_mrr_at_5": round(float(np.mean([r["graph_off_metrics"]["passage_mrr_at_k"] for r in graph_eval])), 4),
        },
        "graph_on": {
            "doc_recall_at_5": round(float(np.mean([r["graph_on_metrics"]["doc_recall_at_k"] for r in graph_eval])), 4),
            "doc_mrr_at_5": round(float(np.mean([r["graph_on_metrics"]["doc_mrr_at_k"] for r in graph_eval])), 4),
            "passage_recall_at_5": round(float(np.mean([r["graph_on_metrics"]["passage_recall_at_k"] for r in graph_eval])), 4),
            "passage_mrr_at_5": round(float(np.mean([r["graph_on_metrics"]["passage_mrr_at_k"] for r in graph_eval])), 4),
        },
    }
    print("  [GRAPH AVG]", g_avg)

    out = {
        "coverage": coverage,
        "q10_derivation": q10_derived,
        "summary_table": summary_table,
        "per_query": method_results,
        "sample_answers": sample_answers,
        "graph_summary": {k: v for k, v in g_summary.items() if k != "edges"},
        "graph_eval_3_cases": graph_eval,
        "graph_avg": g_avg,
    }
    out_path = config.ARTIFACTS_DIR / "task2_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
