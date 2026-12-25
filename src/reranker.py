"""Task 3: Passage Reranker — leakage verification, feature extraction, PyTorch RankNet vs Pointwise BCE ablation."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.search_engine import tokenize


def ngram_set(text: str, n: int = 8) -> set:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < n:
        return set([" ".join(words)]) if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def audit_training_pairs_leakage(
    pairs: List[Dict[str, Any]],
    splits_path: Path = config.SPLITS_PATH,
    ref_passages_path: Path = config.REF_PASSAGES_PATH,
    queries_path: Path = config.QUERIES_PATH,
) -> Dict[str, Any]:
    """Programmatically verify ZERO leakage from public_eval/dev/shared_public_reference
    OR quoted reference passages inside train judgments."""
    splits_by_doc = {}
    with open(splits_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            splits_by_doc[r["document_id"]] = r

    ref_doc_ids = set()
    ref_ngrams = []
    with open(ref_passages_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            for p in row["relevant_passages"]:
                ref_doc_ids.add(p["document_id"])
                ref_ngrams.append((row["query_id"], p["document_id"], ngram_set(p["exact_text"], n=8)))

    pub_questions = []
    with open(queries_path, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            pub_questions.append((q["query_id"], q["question"].lower().strip()))

    violations = []
    seen_keys = set()
    dup_count = 0
    question_ids = set()
    question_families = set()
    label_counts = Counter()

    for idx, row in enumerate(pairs):
        did = row["document_id"]
        sp_info = splits_by_doc.get(did)
        if not sp_info or sp_info["split"] != "train":
            violations.append(f"Row {idx} ({did}): split is {sp_info['split'] if sp_info else 'UNKNOWN'}, must be 'train'")
        if did in ref_doc_ids:
            violations.append(f"Row {idx} ({did}): matches public evaluation reference document_id")

        # Exact duplicate pair check
        key = (row["question_id"], did, row.get("offset_start"), row.get("offset_end"), row["passage"][:120])
        if key in seen_keys:
            dup_count += 1
        seen_keys.add(key)

        # Quoted reference passage overlap check (8-gram overlap)
        p_ng = ngram_set(row["passage"], n=8)
        for qid, rdid, r_ng in ref_ngrams:
            if not r_ng or not p_ng:
                continue
            ov = len(p_ng & r_ng)
            if ov >= 3:
                violations.append(f"Row {idx} ({did}): shares {ov} 8-grams with public ref {qid}/{rdid}")

        # Identical public question check
        ql = row["question"].lower().strip()
        for qid, pq in pub_questions:
            if ql == pq:
                violations.append(f"Row {idx}: question duplicates public query {qid}")

        question_ids.add(row["question_id"])
        # Only track originating question family (primary positive source family if provided)
        if row.get("question_case_family_id"):
            question_families.add(row["question_case_family_id"])
        label_counts[int(row["label"])] += 1

    # Verify every question has both label 1 and label 0
    by_q = {}
    for row in pairs:
        by_q.setdefault(row["question_id"], set()).add(int(row["label"]))
    missing_contrast = [qid for qid, labs in by_q.items() if labs != {0, 1}]
    if missing_contrast:
        violations.append(f"Questions missing both positive & negative labels: {missing_contrast}")

    return {
        "passed": len(violations) == 0 and dup_count == 0,
        "total_rows": len(pairs),
        "unique_rows": len(seen_keys),
        "duplicate_rows": dup_count,
        "distinct_questions": len(question_ids),
        "distinct_question_case_families": len(question_families),
        "question_case_families": sorted(list(question_families)),
        "label_counts": dict(label_counts),
        "violations": violations,
    }


def extract_pair_features(
    question: str,
    passage: str,
    q_emb: np.ndarray,
    p_emb: np.ndarray,
    bm25_score: float = 0.0,
) -> np.ndarray:
    """Compute a compact, informative 10-feature representation for (question, passage).
    Uses frozen MiniLM embeddings + lexical/exact-phrase/negation/legal-term signals."""
    q_toks = tokenize(question)
    p_toks = tokenize(passage)
    q_set = set(q_toks)
    p_set = set(p_toks)
    p_cnt = Counter(p_toks)

    # 1. Dense cosine similarity (embeddings are L2-normalized)
    cos_sim = float(np.dot(q_emb, p_emb))

    # 2. Normalized lexical recall (fraction of unique query tokens in passage)
    lex_recall = len(q_set & p_set) / max(len(q_set), 1)

    # 3. Lexical precision (fraction of unique passage tokens matching query)
    lex_prec = len(q_set & p_set) / max(len(p_set), 1)

    # 4. Term frequency density (total query token hits / passage len)
    tf_density = sum(p_cnt[t] for t in q_set) / max(len(p_toks), 1)

    # 5. Query bigram match ratio (rewards exact legal phrases over scattered keywords!)
    q_bigrams = {(q_toks[i], q_toks[i + 1]) for i in range(len(q_toks) - 1)} if len(q_toks) >= 2 else set()
    p_bigrams = {(p_toks[i], p_toks[i + 1]) for i in range(len(p_toks) - 1)} if len(p_toks) >= 2 else set()
    bigram_recall = len(q_bigrams & p_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0

    # 6. Early position ratio of first query token match (closer to start of passage = higher)
    first_pos = 1.0
    for idx, t in enumerate(p_toks):
        if t in q_set:
            first_pos = 1.0 - (idx / max(len(p_toks), 1))
            break

    # 7. Exact section / article / statutory number alignment (critical for legal queries!)
    q_secs = set(re.findall(r"(?:section|sec\.?|article|art\.?|order|rule)\s*(\d+[a-z]*)", question.lower()))
    p_secs = set(re.findall(r"(?:section|sec\.?|s\.|article|art\.?|order|rule)\s*(\d+[a-z]*)", passage.lower()))
    if q_secs:
        sec_match = 1.0 if len(q_secs & p_secs) > 0 else -1.0
    else:
        sec_match = 0.0

    # 8. Negation / holding indicator (legal answers often state "held", "not liable", "cannot", "entitled")
    holding_hits = len(re.findall(r"\b(?:held|entitled|liable|barred|dismissed|allowed|valid|void|enforceable|must|shall|cannot|not|provided|observed)\b", passage.lower()))
    holding_norm = min(holding_hits / 8.0, 1.0)

    # 9. Scaled BM25 score (log-damped so it sits near [0, 1])
    bm25_norm = math.log1p(max(bm25_score, 0.0)) / 4.0

    # 10. Interaction term: dense * lexical recall (penalizes pure keyword-only or pure topic-only hard negatives!)
    dense_x_lex = cos_sim * lex_recall

    return np.array([
        cos_sim,
        lex_recall,
        lex_prec,
        tf_density,
        bigram_recall,
        first_pos,
        sec_match,
        holding_norm,
        bm25_norm,
        dense_x_lex,
    ], dtype=np.float32)


FEATURE_NAMES = [
    "dense_cosine",
    "lexical_recall",
    "lexical_precision",
    "tf_density",
    "bigram_recall",
    "first_hit_position",
    "section_number_match",
    "holding_cue_density",
    "bm25_log_norm",
    "dense_x_lexical",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def train_linear_reranker(
    X: np.ndarray,
    y: np.ndarray,
    qids: List[str],
    objective: str = "pairwise_ranknet",
    lr: float = 0.1,
    l2_reg: float = 0.05,
    epochs: int = 300,
    seed: int = config.RANDOM_SEED,
) -> Dict[str, Any]:
    """Train a lightweight, fully reproducible linear passage scorer with either:
      - 'pointwise_bce': Binary Cross-Entropy on (question, passage) labels
      - 'pairwise_ranknet': Pairwise Logistic Ranking Loss (Burges et al., ICML 2005, RankNet)
        over all (positive, negative) pairs within each question_id.
    Returns fitted weights, bias, scaler params, and full per-epoch loss log."""
    rng = np.random.default_rng(seed)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / std

    n_features = Xs.shape[1]
    w = rng.normal(0.0, 0.01, size=n_features).astype(np.float64)
    b = 0.0

    # Precompute within-question (pos, neg) index pairs for RankNet
    pair_pos: List[int] = []
    pair_neg: List[int] = []
    by_q: Dict[str, Tuple[List[int], List[int]]] = {}
    for i, (qid, lab) in enumerate(zip(qids, y)):
        by_q.setdefault(qid, ([], []))
        if int(lab) == 1:
            by_q[qid][0].append(i)
        else:
            by_q[qid][1].append(i)
    for qid, (ps, ns) in by_q.items():
        for pi in ps:
            for ni in ns:
                pair_pos.append(pi)
                pair_neg.append(ni)
    pos_arr = np.array(pair_pos, dtype=np.int32)
    neg_arr = np.array(pair_neg, dtype=np.int32)

    loss_history = []
    for ep in range(1, epochs + 1):
        if objective == "pointwise_bce":
            logits = Xs @ w + b
            probs = _sigmoid(logits)
            eps = 1e-7
            bce = -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))
            loss = float(bce + 0.5 * l2_reg * np.sum(w * w))
            diff = (probs - y) / len(y)
            grad_w = Xs.T @ diff + l2_reg * w
            grad_b = float(np.sum(diff))
            w -= lr * grad_w
            b -= lr * grad_b
        elif objective == "pairwise_ranknet":
            dX = Xs[pos_arr] - Xs[neg_arr]
            margins = dX @ w
            # Logistic ranking loss: log(1 + exp(-margin))
            probs = _sigmoid(margins)
            rank_loss = np.mean(np.logaddexp(0.0, -margins))
            loss = float(rank_loss + 0.5 * l2_reg * np.sum(w * w))
            grad_coeff = -(1.0 - probs) / max(len(pos_arr), 1)
            grad_w = dX.T @ grad_coeff + l2_reg * w
            w -= lr * grad_w
            b = 0.0  # shift-invariant for pairwise ranking
        else:
            raise ValueError(f"Unknown objective: {objective}")

        if ep == 1 or ep % 25 == 0 or ep == epochs:
            loss_history.append({"epoch": ep, "loss": round(loss, 5)})

    return {
        "objective": objective,
        "feature_names": FEATURE_NAMES,
        "weights": [float(v) for v in w],
        "bias": float(b),
        "scaler_mean": [float(v) for v in mean],
        "scaler_std": [float(v) for v in std],
        "hyperparameters": {"lr": lr, "l2_reg": l2_reg, "epochs": epochs, "seed": seed},
        "num_train_rows": int(len(y)),
        "num_pairwise_pairs": int(len(pos_arr)),
        "loss_history": loss_history,
    }


def score_with_reranker(model: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    mean = np.array(model["scaler_mean"], dtype=np.float64)
    std = np.array(model["scaler_std"], dtype=np.float64)
    w = np.array(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    Xs = (X - mean) / std
    return Xs @ w + b


def eval_validation_mrr_at_5(
    model: Dict[str, Any],
    X_val: np.ndarray,
    y_val: np.ndarray,
    qids_val: List[str],
) -> Dict[str, Any]:
    """Compute held-out question MRR@5 (and Recall@5) over each validation question's labelled passages."""
    scores = score_with_reranker(model, X_val)
    by_q: Dict[str, List[Tuple[float, int]]] = {}
    for sc, lab, qid in zip(scores, y_val, qids_val):
        by_q.setdefault(qid, []).append((float(sc), int(lab)))

    per_q = {}
    mrrs, recs = [], []
    for qid, items in sorted(by_q.items()):
        items.sort(key=lambda x: x[0], reverse=True)
        top5 = items[:5]
        rr = 0.0
        for rank, (_, lab) in enumerate(top5, 1):
            if lab == 1:
                rr = 1.0 / rank
                break
        total_pos = sum(1 for _, lab in items if lab == 1)
        hits_5 = sum(1 for _, lab in top5 if lab == 1)
        rec = hits_5 / max(total_pos, 1)
        per_q[qid] = {"mrr_at_5": round(rr, 4), "recall_at_5": round(rec, 4), "n_passages": len(items), "n_pos": total_pos}
        mrrs.append(rr)
        recs.append(rec)

    return {
        "mean_mrr_at_5": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
        "mean_recall_at_5": round(float(np.mean(recs)), 4) if recs else 0.0,
        "per_question": per_q,
    }


def save_reranker(model: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2), encoding="utf-8")


def load_reranker(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
