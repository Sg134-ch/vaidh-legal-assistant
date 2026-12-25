"""Task 2 Part 1: Full-corpus Sparse (BM25), Dense (MiniLM), and Hybrid (RRF) search + cited extractive QA."""
from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

_STOPWORDS = frozenset({
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from",
    "as", "is", "was", "are", "were", "be", "been", "being", "that", "this",
    "these", "those", "it", "its", "or", "and", "if", "then", "than", "into",
    "about", "does", "do", "did", "can", "could", "would", "should", "may",
    "might", "must", "have", "has", "had", "what", "when", "where", "which",
    "who", "whom", "how", "why", "there", "their", "they", "them", "he", "she",
    "him", "her", "we", "us", "our", "you", "your",
})

_LIMITING_CUES = (
    "however", "nevertheless", "notwithstanding", "except", "unless", "whereas",
    "free choice", "no coercion", "no threat", "binding and valid", "cannot be any",
    "barred", "not barred", "refuse", "dismissed", "ex facie", "timebarred", "time-barred",
    "merely", "mere failure", "does not", "not entitled", "not liable", "on the other hand",
    "limiting", "against", "contrary", "dispute", "distinguish",
)


def tokenize(text: str, remove_stopwords: bool = True) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if remove_stopwords:
        return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    return [t for t in tokens if len(t) > 1]


def passes_filters(
    meta: Dict[str, Any],
    court: Optional[str] = None,
    decision_date_to: Optional[str] = None,
    document_type: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    """Apply explicit search restrictions; null means NO filter.
    Missing court/date metadata never excludes a record when that filter is null."""
    if document_type is not None:
        if meta.get("document_type") != document_type:
            return False, "document_type_mismatch"
    if court is not None:
        doc_court = meta.get("court")
        if doc_court is None:
            return False, "missing_court_metadata"
        if doc_court.strip().lower() != court.strip().lower():
            return False, "court_mismatch"
    if decision_date_to is not None:
        doc_date = meta.get("decision_date")
        if doc_date is None:
            return False, "missing_date_metadata"
        if str(doc_date) > str(decision_date_to):
            return False, "after_decision_date_to"
    return True, None


class BM25Index:
    """Fast inverted-index BM25Okapi over all corpus chunks (k1=1.5, b=0.75)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = 0
        self.avgdl = 0.0
        self.doc_lens: np.ndarray = np.array([], dtype=np.float32)
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.idf: Dict[str, float] = {}

    def fit(self, texts: List[str]) -> "BM25Index":
        self.n_docs = len(texts)
        lens = np.zeros(self.n_docs, dtype=np.float32)
        tmp_docs: Dict[str, List[int]] = defaultdict(list)
        tmp_tfs: Dict[str, List[int]] = defaultdict(list)

        for i, txt in enumerate(texts):
            toks = tokenize(txt)
            lens[i] = len(toks)
            cnt = Counter(toks)
            for term, tf in cnt.items():
                tmp_docs[term].append(i)
                tmp_tfs[term].append(tf)

        self.doc_lens = lens
        self.avgdl = float(lens.mean()) if self.n_docs > 0 else 1.0
        self.postings = {}
        self.idf = {}
        for term, dlist in tmp_docs.items():
            df = len(dlist)
            self.idf[term] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            self.postings[term] = (
                np.array(dlist, dtype=np.int32),
                np.array(tmp_tfs[term], dtype=np.float32),
            )
        return self

    def score_all(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        q_toks = tokenize(query)
        norm_base = self.k1 * (1.0 - self.b + self.b * (self.doc_lens / max(self.avgdl, 1e-6)))
        for term in set(q_toks):
            if term not in self.postings:
                continue
            d_ids, tfs = self.postings[term]
            denom = tfs + norm_base[d_ids]
            scores[d_ids] += self.idf[term] * ((tfs * (self.k1 + 1.0)) / denom)
        return scores

    def score_all_naive(self, query: str, chunks: List[Dict[str, Any]]) -> np.ndarray:
        """Unindexed naive BM25 baseline (re-tokenizes chunks on the fly) used ONLY for Task 5 timing."""
        q_terms = set(tokenize(query))
        scores = np.zeros(len(chunks), dtype=np.float32)
        for i, ch in enumerate(chunks):
            toks = tokenize(ch["text"])
            dl = len(toks)
            if dl == 0:
                continue
            cnt = Counter(toks)
            norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-6)))
            s = 0.0
            for t in q_terms:
                tf = cnt.get(t, 0)
                if tf > 0 and t in self.idf:
                    s += self.idf[t] * ((tf * (self.k1 + 1.0)) / (tf + norm))
            scores[i] = s
        return scores

    def save(self, path: Path) -> None:
        import pickle
        with open(path, "wb") as f:
            pickle.dump({
                "k1": self.k1, "b": self.b, "n_docs": self.n_docs,
                "avgdl": self.avgdl, "doc_lens": self.doc_lens,
                "postings": self.postings, "idf": self.idf,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(k1=data["k1"], b=data["b"])
        obj.n_docs = data["n_docs"]
        obj.avgdl = data["avgdl"]
        obj.doc_lens = data["doc_lens"]
        obj.postings = data["postings"]
        obj.idf = data["idf"]
        return obj


def derive_petition_question(petition_pdf_path: Optional[Path] = None) -> Dict[str, Any]:
    """Dynamically read Client A's petition.pdf and derive the Q10 search question without typing."""
    import pymupdf
    if petition_pdf_path is None:
        petition_pdf_path = config.PACK_ROOT / "data" / "matters" / "matter-a" / "petition.pdf"

    doc = pymupdf.open(str(petition_pdf_path))
    try:
        raw_text = doc[0].get_text("text")
    finally:
        doc.close()

    import unicodedata
    norm_text = unicodedata.normalize("NFKC", raw_text)
    flat = re.sub(r"\s+", " ", norm_text).strip()

    # Extract explicit research request sentence (e.g., "The petitioner requests research on ...")
    m = re.search(r"(?:requests?\s+research\s+on\s+)([^.]+\.)", flat, flags=re.IGNORECASE)
    extracted_issue = m.group(1).strip() if m else ""
    dispute_note = ""
    m_disp = re.search(r"(disputes\s+that[^.]+\.)", flat, flags=re.IGNORECASE)
    if m_disp:
        dispute_note = m_disp.group(1).strip()

    if extracted_issue:
        q = f"What does Indian law state about {extracted_issue[:-1]}, including material supporting and limiting further claims?"
    else:
        q = "Can a party raise further payment or arbitration claims after disputing a signed no-dues certificate?"

    return {
        "source_file": str(petition_pdf_path.relative_to(config.PACK_ROOT) if petition_pdf_path.is_relative_to(config.PACK_ROOT) else petition_pdf_path),
        "derived_question": q,
        "extracted_issue_clause": extracted_issue,
        "extracted_dispute_clause": dispute_note,
    }


def _split_sentences(text: str) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z(\"\d])", clean)
    return [s.strip() for s in sents if len(s.strip()) >= 25]


def generate_extractive_answer(
    question: str,
    ranked_results: List[Dict[str, Any]],
    min_sentences: int = 3,
    max_sentences: int = 5,
    min_top_score: float = 0.01,
) -> Dict[str, Any]:
    """Produce a grounded 3–5 sentence cited answer from top retrieved passages,
    explicitly including limiting/opposing evidence and flagging insufficient sources."""
    if not ranked_results:
        return {
            "sufficient_evidence": False,
            "answer_text": "The supplied sources returned no passages matching the question and active filters, so this question cannot be answered from the library.",
            "sentences": [],
            "limiting_evidence_included": False,
            "method": "extractive_cited_qa_v1",
        }

    q_toks = set(tokenize(question))
    top_score = float(ranked_results[0].get("score", 0.0))
    if top_score < min_top_score:
        return {
            "sufficient_evidence": False,
            "answer_text": "The retrieved passages have low relevance to the question; the supplied sources appear insufficient to answer reliably.",
            "sentences": [],
            "limiting_evidence_included": False,
            "method": "extractive_cited_qa_v1",
        }

    # Score candidate sentences from top 6 results
    candidates = []
    for rank_idx, r in enumerate(ranked_results[:6]):
        sents = _split_sentences(r["text"])
        for s_idx, s in enumerate(sents):
            s_toks = set(tokenize(s))
            if not s_toks:
                continue
            overlap = len(q_toks & s_toks) / max(len(q_toks), 1)
            sl = s.lower()
            is_limiting = any(cue in sl for cue in _LIMITING_CUES)
            # Prefer sentences with strong query overlap, top-ranked passages, clean length
            len_bonus = 0.1 if 50 <= len(s) <= 320 else 0.0
            rank_bonus = 0.18 / (1.0 + rank_idx * 0.5)
            limit_bonus = 0.06 if is_limiting else 0.0
            sc = overlap + len_bonus + rank_bonus + limit_bonus
            candidates.append({
                "text": s,
                "score": round(sc, 4),
                "query_overlap": round(overlap, 4),
                "is_limiting_or_qualifying": is_limiting,
                "rank": rank_idx + 1,
                "chunk_id": r["chunk_id"],
                "document_id": r["document_id"],
                "title": r.get("title"),
                "decision_date": r.get("decision_date"),
                "offset_start": r["offset_start"],
                "offset_end": r["offset_end"],
                "pdf_page": r.get("pdf_page"),
                "source_via": r.get("source_via", "search"),
                "s_toks": s_toks,
            })

    if not candidates:
        return {
            "sufficient_evidence": False,
            "answer_text": "No complete citable sentences could be extracted from the retrieved passages.",
            "sentences": [],
            "limiting_evidence_included": False,
            "method": "extractive_cited_qa_v1",
        }

    # Check whether query has any meaningful lexical grounding at all
    max_ov = max(c["query_overlap"] for c in candidates)
    if max_ov == 0.0 and top_score < 0.25:
        return {
            "sufficient_evidence": False,
            "answer_text": "The supplied library passages do not appear to address the question terms directly; insufficient evidence to answer.",
            "sentences": [],
            "limiting_evidence_included": False,
            "method": "extractive_cited_qa_v1",
        }

    candidates.sort(key=lambda c: c["score"], reverse=True)
    selected: List[Dict[str, Any]] = []
    used_docs: Counter = Counter()

    # First pass: select top diverse sentences (max 2 per doc initially)
    for c in candidates:
        if len(selected) >= max_sentences:
            break
        if any(len(c["s_toks"] & s["s_toks"]) / max(len(c["s_toks"] | s["s_toks"]), 1) > 0.65 for s in selected):
            continue
        if used_docs[c["document_id"]] >= 2 and len(selected) < max_sentences - 1:
            continue
        selected.append(c)
        used_docs[c["document_id"]] += 1

    # Ensure at least one limiting/opposing sentence if available among candidates
    if not any(s["is_limiting_or_qualifying"] for s in selected):
        lim_cands = [c for c in candidates if c["is_limiting_or_qualifying"] and c not in selected]
        if lim_cands:
            if len(selected) < max_sentences:
                selected.append(lim_cands[0])
            else:
                selected[-1] = lim_cands[0]

    # Clean internal set field
    clean_sents = []
    for i, s in enumerate(selected, 1):
        d = {k: v for k, v in s.items() if k != "s_toks"}
        d["citation_label"] = f"[{i}]"
        clean_sents.append(d)

    answer_parts = [f"{s['text']} {s['citation_label']}" for s in clean_sents]
    if len(clean_sents) < min_sentences:
        answer_parts.append("(Limited directly matching evidence found in the supplied sources.)")

    return {
        "sufficient_evidence": True,
        "answer_text": " ".join(answer_parts),
        "sentences": clean_sents,
        "limiting_evidence_included": any(s["is_limiting_or_qualifying"] for s in clean_sents),
        "method": "extractive_cited_qa_v1",
    }


class LegalSearchEngine:
    """Full-corpus Sparse + Dense + Hybrid (RRF) search engine over all 244 records / 1M words."""

    def __init__(self, index_dir: Path = config.INDEX_DIR):
        self.index_dir = index_dir
        self.chunks: List[Dict[str, Any]] = []
        self.bm25: Optional[BM25Index] = None
        self.dense_embs: Optional[np.ndarray] = None  # L2-normalized float32 (N, 384)
        self.dense_embs_f16: Optional[np.ndarray] = None  # optional compact view
        self.embed_model = None
        self.coverage: Dict[str, Any] = {}
        self.use_float16 = False

    def load_index(self, load_f16: bool = False) -> None:
        chunks_path = self.index_dir / "corpus_chunks.jsonl"
        bm25_path = self.index_dir / "bm25_index.pkl"
        emb_path = self.index_dir / "dense_embeddings.npy"
        cov_path = self.index_dir / "index_coverage.json"

        self.chunks = []
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                self.chunks.append(json.loads(line))
        self.bm25 = BM25Index.load(bm25_path)
        if load_f16 and (self.index_dir / "dense_embeddings_f16.npy").exists():
            self.dense_embs_f16 = np.load(str(self.index_dir / "dense_embeddings_f16.npy"))
            self.use_float16 = True
        else:
            self.dense_embs = np.load(str(emb_path))
            self.use_float16 = False
        if cov_path.exists():
            self.coverage = json.loads(cov_path.read_text(encoding="utf-8"))

    def _get_embed_model(self):
        if self.embed_model is None:
            self.embed_model = config.load_sentence_transformer(config.EMBEDDING_MODEL_NAME, device="cpu")
        return self.embed_model

    def encode_query(self, query: str) -> np.ndarray:
        model = self._get_embed_model()
        vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return vec[0].astype(np.float32)

    def _filter_mask(
        self,
        court: Optional[str] = None,
        decision_date_to: Optional[str] = None,
        document_type: Optional[str] = None,
    ) -> Tuple[np.ndarray, Dict[str, int]]:
        mask = np.ones(len(self.chunks), dtype=bool)
        excluded_reasons: Counter = Counter()
        for i, ch in enumerate(self.chunks):
            ok, reason = passes_filters(ch, court=court, decision_date_to=decision_date_to, document_type=document_type)
            if not ok:
                mask[i] = False
                if reason:
                    excluded_reasons[reason] += 1
        return mask, dict(excluded_reasons)

    def _format_hits(self, indices: List[int], scores: List[float], method: str, extra: Optional[Dict[int, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        results = []
        for rank, (idx, sc) in enumerate(zip(indices, scores), 1):
            ch = self.chunks[int(idx)]
            item = {
                "rank": rank,
                "score": float(sc),
                "method": method,
                "chunk_id": ch["chunk_id"],
                "document_id": ch["document_id"],
                "case_family_id": ch.get("case_family_id"),
                "document_type": ch.get("document_type"),
                "title": ch.get("title"),
                "court": ch.get("court"),
                "decision_date": ch.get("decision_date"),
                "offset_start": ch["offset_start"],
                "offset_end": ch["offset_end"],
                "word_count": ch["word_count"],
                "pdf_page": ch.get("pdf_page"),
                "original_pdf": ch.get("original_pdf"),
                "text_sha256": ch.get("text_sha256"),
                "text": ch["text"],
                "source_via": method,
            }
            if extra and int(idx) in extra:
                item.update(extra[int(idx)])
            results.append(item)
        return results

    def search(
        self,
        query: str,
        method: str = "hybrid",
        top_k: int = 20,
        court: Optional[str] = None,
        decision_date_to: Optional[str] = None,
        document_type: Optional[str] = None,
        q_vec: Optional[np.ndarray] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        t0 = time.perf_counter()
        mask, excluded = self._filter_mask(court=court, decision_date_to=decision_date_to, document_type=document_type)
        eligible = int(mask.sum())
        if eligible == 0:
            return [], {"method": method, "eligible_chunks": 0, "excluded_reasons": excluded, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2)}

        if method == "sparse":
            s_scores = self.bm25.score_all(query)
            s_scores = np.where(mask, s_scores, -1e9)
            k = min(top_k, eligible)
            top_idx = np.argpartition(-s_scores, k - 1)[:k]
            top_idx = top_idx[np.argsort(-s_scores[top_idx])]
            hits = self._format_hits(top_idx.tolist(), [float(s_scores[i]) for i in top_idx], "sparse")

        elif method == "dense":
            if q_vec is None:
                q_vec = self.encode_query(query)
            if self.use_float16 and self.dense_embs_f16 is not None:
                d_scores = self.dense_embs_f16.astype(np.float32) @ q_vec
            else:
                d_scores = self.dense_embs @ q_vec
            d_scores = np.where(mask, d_scores, -1e9)
            k = min(top_k, eligible)
            top_idx = np.argpartition(-d_scores, k - 1)[:k]
            top_idx = top_idx[np.argsort(-d_scores[top_idx])]
            hits = self._format_hits(top_idx.tolist(), [float(d_scores[i]) for i in top_idx], "dense")

        elif method == "hybrid":
            pool_depth = min(max(top_k * 5, 100), eligible)
            s_scores = np.where(mask, self.bm25.score_all(query), -1e9)
            if q_vec is None:
                q_vec = self.encode_query(query)
            if self.use_float16 and self.dense_embs_f16 is not None:
                d_scores = np.where(mask, self.dense_embs_f16.astype(np.float32) @ q_vec, -1e9)
            else:
                d_scores = np.where(mask, self.dense_embs @ q_vec, -1e9)

            s_top = np.argpartition(-s_scores, pool_depth - 1)[:pool_depth]
            s_top = s_top[np.argsort(-s_scores[s_top])]
            d_top = np.argpartition(-d_scores, pool_depth - 1)[:pool_depth]
            d_top = d_top[np.argsort(-d_scores[d_top])]

            rrf: Dict[int, float] = defaultdict(float)
            s_rank_map: Dict[int, int] = {}
            d_rank_map: Dict[int, int] = {}
            for r, idx in enumerate(s_top.tolist(), 1):
                if s_scores[idx] > 0:
                    rrf[idx] += 1.0 / (config.RRF_K + r)
                    s_rank_map[idx] = r
            for r, idx in enumerate(d_top.tolist(), 1):
                rrf[idx] += 1.0 / (config.RRF_K + r)
                d_rank_map[idx] = r

            ordered = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            indices = [idx for idx, _ in ordered]
            scores = [sc for _, sc in ordered]
            extra = {
                idx: {
                    "sparse_rank": s_rank_map.get(idx),
                    "dense_rank": d_rank_map.get(idx),
                    "bm25_score": round(float(s_scores[idx]), 4) if s_scores[idx] > -1e8 else 0.0,
                    "dense_score": round(float(d_scores[idx]), 4) if d_scores[idx] > -1e8 else 0.0,
                }
                for idx in indices
            }
            hits = self._format_hits(indices, scores, "hybrid", extra=extra)
        else:
            raise ValueError(f"Unknown search method: {method}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "method": method,
            "eligible_chunks": eligible,
            "excluded_reasons": excluded,
            "elapsed_ms": round(elapsed_ms, 2),
        }
        return hits, meta


# Fixed Evaluation Metrics (Recall@5 & MRR@5) — declared BEFORE comparison
def passage_overlaps_ref(hit: Dict[str, Any], ref: Dict[str, Any], min_overlap_frac: float = config.PASSAGE_OVERLAP_THRESHOLD) -> bool:
    """Same document_id + same text_sha256 (version) + >= min_overlap_frac of reference span covered."""
    if hit.get("document_id") != ref.get("document_id"):
        return False
    if ref.get("text_sha256") and hit.get("text_sha256") and hit.get("text_sha256") != ref.get("text_sha256"):
        return False
    r_start = int(ref["offset_start"])
    r_end = int(ref["offset_end"])
    r_len = max(r_end - r_start, 1)
    h_start = int(hit["offset_start"])
    h_end = int(hit["offset_end"])
    overlap = max(0, min(h_end, r_end) - max(h_start, r_start))
    return (overlap / r_len) >= min_overlap_frac


def evaluate_query_ranking(
    hits: List[Dict[str, Any]],
    ref_passages: List[Dict[str, Any]],
    k: int = config.EVAL_TOP_K,
    overlap_frac: float = config.PASSAGE_OVERLAP_THRESHOLD,
) -> Dict[str, Any]:
    """Compute BOTH document-level (deduplicated top-k) and passage-level Recall@k & MRR@k."""
    # 1. Document-level: deduplicate document_id preserving rank order, then take top k
    seen_docs = set()
    top_docs: List[str] = []
    for h in hits:
        did = h["document_id"]
        if did not in seen_docs:
            seen_docs.add(did)
            top_docs.append(did)
        if len(top_docs) >= k:
            break
    ref_docs = list(dict.fromkeys(r["document_id"] for r in ref_passages))
    doc_hits = sum(1 for rd in ref_docs if rd in top_docs)
    doc_recall = doc_hits / max(len(ref_docs), 1)
    doc_mrr = 0.0
    for rank, did in enumerate(top_docs, 1):
        if did in ref_docs:
            doc_mrr = 1.0 / rank
            break

    # 2. Passage-level: top k passages, count each reference once
    top_k_hits = hits[:k]
    matched_refs = set()
    first_match_rank = None
    for rank, h in enumerate(top_k_hits, 1):
        for r_idx, ref in enumerate(ref_passages):
            if r_idx not in matched_refs and passage_overlaps_ref(h, ref, overlap_frac):
                matched_refs.add(r_idx)
                if first_match_rank is None:
                    first_match_rank = rank
    pass_recall = len(matched_refs) / max(len(ref_passages), 1)
    pass_mrr = (1.0 / first_match_rank) if first_match_rank is not None else 0.0

    return {
        "k": k,
        "overlap_threshold": overlap_frac,
        "doc_top_k_ids": top_docs,
        "doc_ref_ids": ref_docs,
        "doc_recall_at_k": round(doc_recall, 4),
        "doc_mrr_at_k": round(doc_mrr, 4),
        "passage_matched_refs": len(matched_refs),
        "passage_total_refs": len(ref_passages),
        "passage_first_hit_rank": first_match_rank,
        "passage_recall_at_k": round(pass_recall, 4),
        "passage_mrr_at_k": round(pass_mrr, 4),
    }
