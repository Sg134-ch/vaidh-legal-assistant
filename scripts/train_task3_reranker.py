"""Task 3: Train reranker, run single-choice ablation (Pointwise BCE vs Pairwise RankNet),
select winner on held-out validation MRR@5, retrain both on all 80 train pairs, freeze,
and evaluate Hybrid vs both frozen models on the exact same 20-candidate pool for Q01-Q10."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.reranker import (
    FEATURE_NAMES,
    eval_validation_mrr_at_5,
    extract_pair_features,
    save_reranker,
    score_with_reranker,
    train_linear_reranker,
)
from src.search_engine import BM25Index, evaluate_query_ranking


def main() -> None:
    pairs_path = config.ARTIFACTS_DIR / "task3_checked_pairs.jsonl"
    pools_path = config.ARTIFACTS_DIR / "task2_hybrid_pools_20.json"
    assert pairs_path.exists(), "Run scripts/build_task3_pairs.py first"
    assert pools_path.exists(), "Run scripts/build_task2_index.py first"

    with open(pairs_path, "r", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]

    # Load frozen embedding model once (all-MiniLM-L6-v2) + BM25 index for feature computation
    embed_model = config.load_sentence_transformer(config.EMBEDDING_MODEL_NAME, device="cpu")
    bm25 = BM25Index.load(config.INDEX_DIR / "bm25_index.pkl")

    # Precompute unique question & passage embeddings
    unique_qs = sorted({p["question"] for p in pairs})
    unique_ps = list(dict.fromkeys(p["passage"] for p in pairs))
    q_embs = dict(zip(unique_qs, embed_model.encode(unique_qs, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)))
    p_embs = dict(zip(unique_ps, embed_model.encode(unique_ps, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)))

    # Map chunk_id -> corpus index for exact BM25 score lookup
    chunk_id_to_idx = {}
    with open(config.INDEX_DIR / "corpus_chunks.jsonl", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            chunk_id_to_idx[json.loads(line)["chunk_id"]] = idx

    bm25_cache = {q: bm25.score_all(q) for q in unique_qs}

    # Build feature matrices for train & val splits
    X_all, y_all, qids_all, roles_all = [], [], [], []
    for p in pairs:
        qtxt = p["question"]
        ptxt = p["passage"]
        cidx = chunk_id_to_idx.get(p["chunk_id"], None)
        bms = float(bm25_cache[qtxt][cidx]) if cidx is not None else 0.0
        feats = extract_pair_features(qtxt, ptxt, q_embs[qtxt], p_embs[ptxt], bm25_score=bms)
        X_all.append(feats)
        y_all.append(float(p["label"]))
        qids_all.append(p["question_id"])
        roles_all.append(p["split_role"])

    X_all = np.vstack(X_all)
    y_all = np.array(y_all, dtype=np.float64)

    tr_mask = np.array([r == "train" for r in roles_all])
    va_mask = np.array([r == "val" for r in roles_all])

    X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
    qids_tr = [q for q, m in zip(qids_all, tr_mask) if m]
    X_va, y_va = X_all[va_mask], y_all[va_mask]
    qids_va = [q for q, m in zip(qids_all, va_mask) if m]

    print(f"Features built: X_tr={X_tr.shape}, X_va={X_va.shape}")

    # 1. Validation ablation: single change = TRAINING OBJECTIVE ('pointwise_bce' vs 'pairwise_ranknet')
    # Light L2 sweep on validation MRR@5 (same grid for both configs!)
    l2_grid = [0.01, 0.05, 0.2, 1.0]
    val_logs = {}
    best_by_obj = {}

    for obj in ("pointwise_bce", "pairwise_ranknet"):
        candidates = []
        for l2 in l2_grid:
            m = train_linear_reranker(X_tr, y_tr, qids_tr, objective=obj, lr=0.1, l2_reg=l2, epochs=300, seed=config.RANDOM_SEED)
            val_res = eval_validation_mrr_at_5(m, X_va, y_va, qids_va)
            candidates.append({
                "l2_reg": l2,
                "val_mrr_at_5": val_res["mean_mrr_at_5"],
                "val_recall_at_5": val_res["mean_recall_at_5"],
                "final_train_loss": m["loss_history"][-1]["loss"],
                "per_question": val_res["per_question"],
            })
        # Pick best L2 by validation MRR@5 (tie-break by Recall@5 then higher L2 for regularization)
        candidates.sort(key=lambda c: (c["val_mrr_at_5"], c["val_recall_at_5"], c["l2_reg"]), reverse=True)
        val_logs[obj] = candidates
        best_by_obj[obj] = candidates[0]
        print(f"[VAL] {obj:17s} best l2={candidates[0]['l2_reg']} -> MRR@5={candidates[0]['val_mrr_at_5']:.4f} R@5={candidates[0]['val_recall_at_5']:.4f}")

    # Choose preferred configuration strictly on validation MRR@5!
    chosen_obj = max(
        ("pairwise_ranknet", "pointwise_bce"),
        key=lambda o: (best_by_obj[o]["val_mrr_at_5"], best_by_obj[o]["val_recall_at_5"]),
    )
    print(f"--> Validation-selected preferred configuration: {chosen_obj}")

    # 2. Retrain BOTH configurations on ALL 80 training pairs with their validation-chosen settings, then FREEZE!
    frozen_models = {}
    for obj in ("pointwise_bce", "pairwise_ranknet"):
        chosen_l2 = best_by_obj[obj]["l2_reg"]
        m_full = train_linear_reranker(
            X_all, y_all, qids_all, objective=obj, lr=0.1, l2_reg=chosen_l2, epochs=300, seed=config.RANDOM_SEED
        )
        m_full["validation_selection"] = best_by_obj[obj]
        m_full["is_preferred_on_validation"] = (obj == chosen_obj)
        ckpt_path = config.MODELS_DIR / f"reranker_{obj}.json"
        save_reranker(m_full, ckpt_path)
        frozen_models[obj] = m_full
        print(f"[FROZEN] Saved {ckpt_path.name} (final_loss={m_full['loss_history'][-1]['loss']}, weights={np.round(m_full['weights'], 3).tolist()})")

    # 3. Evaluate Hybrid baseline vs frozen Config A vs frozen Config B on the EXACT same 20-candidate pools (Q01-Q10)
    pool_data = json.loads(pools_path.read_text(encoding="utf-8"))
    eval_queries = pool_data["queries"]
    hybrid_pools = pool_data["pools"]

    refs_by_q = {}
    with open(config.REF_PASSAGES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            refs_by_q[r["query_id"]] = r["relevant_passages"]

    pub_results = {"hybrid": [], "pointwise_bce": [], "pairwise_ranknet": []}
    reranked_top5_all = {}

    for q in eval_queries:
        qid = q["query_id"]
        qtxt = q["effective_question"]
        pool = hybrid_pools[qid]  # exact same pool (<=20 candidates), NEVER add missing positives!
        refs = refs_by_q[qid]

        # Hybrid original order
        hyb_metrics = evaluate_query_ranking(pool, refs, k=config.EVAL_TOP_K)
        pub_results["hybrid"].append({
            "query_id": qid,
            "pool_size": len(pool),
            "metrics": hyb_metrics,
            "top5_docs": [h["document_id"] for h in pool[:5]],
        })

        # Compute features for every candidate in the pool once
        q_emb = embed_model.encode([qtxt], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)[0]
        p_texts = [h["text"] for h in pool]
        p_emb_mat = embed_model.encode(p_texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        bm25_q = bm25.score_all(qtxt)
        X_pool = np.vstack([
            extract_pair_features(
                qtxt, h["text"], q_emb, p_emb_mat[i],
                bm25_score=float(bm25_q[chunk_id_to_idx[h["chunk_id"]]]) if h["chunk_id"] in chunk_id_to_idx else float(h.get("bm25_score", 0.0)),
            )
            for i, h in enumerate(pool)
        ])

        reranked_top5_all[qid] = {}
        for obj in ("pointwise_bce", "pairwise_ranknet"):
            scores = score_with_reranker(frozen_models[obj], X_pool)
            order = np.argsort(-scores)
            reranked = []
            for new_r, old_i in enumerate(order.tolist(), 1):
                item = dict(pool[old_i])
                item["hybrid_rank"] = item["rank"]
                item["rank"] = new_r
                item["reranker_score"] = round(float(scores[old_i]), 4)
                item["reranker_model"] = obj
                reranked.append(item)

            m_scores = evaluate_query_ranking(reranked, refs, k=config.EVAL_TOP_K)
            pub_results[obj].append({
                "query_id": qid,
                "pool_size": len(pool),
                "metrics": m_scores,
                "top5_docs": [h["document_id"] for h in reranked[:5]],
                "top5_scores": [h["reranker_score"] for h in reranked[:5]],
            })
            reranked_top5_all[qid][obj] = [
                {
                    "rank": h["rank"],
                    "hybrid_rank": h["hybrid_rank"],
                    "reranker_score": h["reranker_score"],
                    "chunk_id": h["chunk_id"],
                    "document_id": h["document_id"],
                    "title": h["title"],
                    "decision_date": h["decision_date"],
                    "pdf_page": h["pdf_page"],
                    "offset_start": h["offset_start"],
                    "offset_end": h["offset_end"],
                    "text": h["text"][:320],
                }
                for h in reranked[:5]
            ]

    summary = {}
    print("\n=== Task 3 Public Eval (10 queries, SAME 20-candidate Hybrid pool) ===")
    for name in ("hybrid", "pointwise_bce", "pairwise_ranknet"):
        rows = pub_results[name]
        s = {
            "doc_recall_at_5": round(float(np.mean([r["metrics"]["doc_recall_at_k"] for r in rows])), 4),
            "doc_mrr_at_5": round(float(np.mean([r["metrics"]["doc_mrr_at_k"] for r in rows])), 4),
            "passage_recall_at_5": round(float(np.mean([r["metrics"]["passage_recall_at_k"] for r in rows])), 4),
            "passage_mrr_at_5": round(float(np.mean([r["metrics"]["passage_mrr_at_k"] for r in rows])), 4),
        }
        summary[name] = s
        tag = " [PREFERRED ON VAL]" if name == chosen_obj else ""
        print(f"  {name:17s}: Doc R@5={s['doc_recall_at_5']:.4f} MRR@5={s['doc_mrr_at_5']:.4f} | Pass R@5={s['passage_recall_at_5']:.4f} MRR@5={s['passage_mrr_at_5']:.4f}{tag}")

    out = {
        "method_reference": "Burges et al. (2005), Learning to Rank using Gradient Descent (RankNet), ICML; compared against pointwise Binary Cross-Entropy (BCE).",
        "ablation_single_change": "Training objective: pointwise_bce vs pairwise_ranknet (identical 10 features, 80 checked pairs, 12/4 family split, optimizer, lr=0.1, epochs=300, seed=42).",
        "feature_names": FEATURE_NAMES,
        "validation_logs": val_logs,
        "validation_selected_model": chosen_obj,
        "public_eval_summary": summary,
        "public_eval_per_query": pub_results,
        "reranked_top5_preview": reranked_top5_all,
        "frozen_model_weights": {
            obj: {
                "l2_reg": frozen_models[obj]["hyperparameters"]["l2_reg"],
                "weights": dict(zip(FEATURE_NAMES, [round(w, 4) for w in frozen_models[obj]["weights"]])),
                "final_train_loss": frozen_models[obj]["loss_history"][-1]["loss"],
            }
            for obj in ("pointwise_bce", "pairwise_ranknet")
        },
        "limitation": "Trained on 80 checked pairs from 16 non-Contract-Act train families (to prevent leakage). Small N means weights strongly rely on general signals (dense cosine, lexical overlap, bigram match, section match); performance on nuanced statutory exceptions may remain bounded.",
    }
    out_path = config.ARTIFACTS_DIR / "task3_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
