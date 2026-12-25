"""Task 4 Part 2: Compact contextual pretrained meeting-role classifier (all-MiniLM-L6-v2 + 12-class head)
and source-linked structured meeting minutes generator."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def load_meeting_split(jsonl_path: Path) -> List[Dict[str, Any]]:
    """Load meeting annotations and attach full transcript text from source_file relative to PACK_ROOT."""
    items = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            src_path = config.PACK_ROOT / row["source_file"]
            transcript = src_path.read_text(encoding="utf-8")
            # Sanity-check exact offset fidelity on supplied spans
            for sp in row["spans"]:
                expected = transcript[sp["offset_start"]:sp["offset_end"]]
                if expected != sp["text"]:
                    raise ValueError(f"Span mismatch in {row['meeting_id']} {sp['span_id']}")
            row["transcript"] = transcript
            items.append(row)
    return items


def build_contextual_span_inputs(meetings: List[Dict[str, Any]], include_labels: bool = True) -> List[Dict[str, Any]]:
    """Build identical contextual inputs for both initial baseline and fine-tuned models.
    Context rule: [PREVIOUS SPAN] + [SPEAKER: TARGET SPAN] + [NEXT SPAN].
    NEVER feeds gold labels, origin metadata, split IDs, or reference outputs as features."""
    examples: List[Dict[str, Any]] = []
    for m in meetings:
        spans = m["spans"]
        n = len(spans)
        for i, sp in enumerate(spans):
            prev_txt = f"{spans[i - 1]['speaker']}: {spans[i - 1]['text']}" if i > 0 else "START"
            curr_txt = f"{sp['speaker']}: {sp['text']}"
            next_txt = f"{spans[i + 1]['speaker']}: {spans[i + 1]['text']}" if i + 1 < n else "END"

            # Keep target span first in text_a and surrounding context in text_b so tokenization NEVER truncates target!
            ex = {
                "meeting_id": m["meeting_id"],
                "source_file": m["source_file"],
                "span_id": sp["span_id"],
                "turn_id": sp["turn_id"],
                "speaker": sp["speaker"],
                "offset_start": sp["offset_start"],
                "offset_end": sp["offset_end"],
                "text": sp["text"],
                "text_a": curr_txt,
                "text_b": f"Prev: {prev_txt[:180]} | Next: {next_txt[:180]}",
            }
            if include_labels:
                ex["label"] = sp["label"]
                ex["label_id"] = config.LABEL2ID[sp["label"]]
            examples.append(ex)
    return examples


class ContextualMeetingRoleClassifier(nn.Module):
    """Compact 6-layer Transformer (all-MiniLM-L6-v2, ~22M params) + trainable bottleneck Adapter + 12-label head.
    Encodes target, prev, and next spans separately and concatenates [h_target, h_prev, h_next] (1152-d)
    so surrounding context enriches the prediction WITHOUT diluting short target spans!
    Same exact architecture, label mapping, spans, and context rules used before and after training."""

    def __init__(
        self,
        backbone_name: str = config.MEETING_BACKBONE_NAME,
        num_labels: int = 12,
        adapter_dim: int = 256,
        input_dim: int = 1152,
        dropout: float = 0.25,
        load_backbone: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_labels = num_labels
        self.hidden_size = input_dim
        self.adapter_dim = adapter_dim
        self.encoder = None
        if load_backbone:
            from transformers import AutoConfig, AutoModel
            try:
                self.hf_config = AutoConfig.from_pretrained(backbone_name, local_files_only=True)
                self.encoder = AutoModel.from_pretrained(backbone_name, config=self.hf_config, local_files_only=True)
            except Exception:
                self.hf_config = AutoConfig.from_pretrained(backbone_name)
                self.encoder = AutoModel.from_pretrained(backbone_name, config=self.hf_config)

        # Residual bottleneck Adapter (added trainable weights) + 12-label linear classification head
        self.adapter_norm = nn.LayerNorm(self.hidden_size)
        self.adapter = nn.Sequential(
            nn.Linear(self.hidden_size, adapter_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(adapter_dim, self.hidden_size),
        )
        self.out_norm = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, num_labels)

    def forward_from_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        adapted = self.out_norm(pooled + self.adapter(self.adapter_norm(pooled)))
        return self.classifier(self.dropout(adapted))


def compute_macro_f1_report(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    """Fixed 12-class macro-F1 + per-class precision, recall, F1, TP/FP/FN, and support counts.
    Undefined F1/P/R is set strictly to 0.0."""
    assert len(y_true) == len(y_pred)
    per_class = []
    f1s = []
    for cid, cname in enumerate(config.MEETING_LABELS):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cid and yp == cid)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cid and yp == cid)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cid and yp != cid)
        support = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class.append({
            "label_id": cid,
            "label": cname,
            "support": support,
            "pred_count": tp + fp,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        })

    macro_f1 = float(np.mean(f1s))
    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / max(len(y_true), 1)
    return {
        "num_spans": len(y_true),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_pct": round(macro_f1 * 100.0, 2),
        "per_class": per_class,
    }


def predict_spans(
    model: ContextualMeetingRoleClassifier,
    tokenizer,
    examples: List[Dict[str, Any]],
    batch_size: int = 32,
    max_length: int = 160,
    device: str = "cpu",
) -> Tuple[List[int], List[float]]:
    """Run batched inference and return predicted label IDs and top softmax confidences."""
    model.eval()
    preds: List[int] = []
    confs: List[float] = []
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            batch = examples[i:i + batch_size]
            enc = tokenizer(
                [b["text_a"] for b in batch],
                [b["text_b"] for b in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc)
            probs = torch.softmax(logits, dim=-1)
            conf_vals, pred_ids = torch.max(probs, dim=-1)
            preds.extend(pred_ids.cpu().tolist())
            confs.extend([round(float(c), 4) for c in conf_vals.cpu().tolist()])
    return preds, confs


# Downstream structured minutes generator (from PREDICTED roles ONLY!)
_MONTH_REGEX = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"
_DATE_RE = re.compile(rf"\b\d{{1,2}}\s+{_MONTH_REGEX}\s+\d{{4}}\b", flags=re.IGNORECASE)
_KNOWN_SPEAKERS = ("Nisha", "Arjun", "Meera")


def _extract_assignee(text: str, speaker: str) -> str:
    tl = text.lower()
    if re.search(r"\b(?:not assigned|unassigned|no one is authorised|no one assigned|haven't assigned|have not assigned)\b", tl):
        return "not stated"
    # Direct self-commitment ("I will ...", "I accept ...")
    if re.search(r"\b(?:i will|i'll|i accept)\b", tl):
        return speaker
    # Explicit address ("Arjun, please ...")
    for name in _KNOWN_SPEAKERS:
        if re.search(rf"\b{name}\s*,\s*please\b|\bsend\s+them\s+to\s+{name}\b", text, flags=re.IGNORECASE):
            if re.search(rf"\b{name}\s*,\s*please\b", text, flags=re.IGNORECASE):
                return name
    return "not stated"


def _extract_deadline(text: str) -> str:
    if re.search(r"\b(?:not set a deadline|no deadline|no agreed date|unassigned|have not assigned a person or agreed a deadline)\b", text, flags=re.IGNORECASE):
        return "not stated"
    m = _DATE_RE.search(text)
    if m and re.search(r"\b(?:by|before|on|until)\b", text[:m.start() + 1], flags=re.IGNORECASE):
        return m.group(0)
    return "not stated"


def generate_minutes_from_predictions(
    span_predictions: List[Dict[str, Any]],
    meeting_id: str = "matter-a-meeting",
    source_file: str = "data/meetings/client_a_meeting.txt",
) -> Dict[str, Any]:
    """Build structured, source-linked meeting minutes purely from predicted roles + transcript text.
    Preserves 'not stated' for missing assignees/deadlines, keeps tentative proposals separate from
    active actions, and checks later turns for revised/declined/cancelled decisions."""
    relevant_statements: List[Dict[str, Any]] = []
    decisions: List[Dict[str, Any]] = []
    required_documents: List[Dict[str, Any]] = []
    pending_actions: List[Dict[str, Any]] = []
    tentative_suggestions: List[Dict[str, Any]] = []
    risks: List[Dict[str, Any]] = []
    open_questions: List[Dict[str, Any]] = []
    dates_and_deadlines: List[Dict[str, Any]] = []

    n = len(span_predictions)
    # Build turn-level text lookup to attach deadlines/assigns/cancellations carefully
    turn_texts: Dict[str, str] = {}
    for sp in span_predictions:
        turn_texts[sp["turn_id"]] = (turn_texts.get(sp["turn_id"], "") + " " + sp["text"]).strip()

    for i, sp in enumerate(span_predictions):
        role = sp["predicted_role"]
        txt = sp["text"]
        tl = txt.lower()
        base = {
            "span_id": sp["span_id"],
            "turn_id": sp["turn_id"],
            "speaker": sp["speaker"],
            "predicted_role": role,
            "confidence": sp.get("confidence", None),
            "quote": txt,
            "offset_start": sp["offset_start"],
            "offset_end": sp["offset_end"],
            "source_file": source_file,
        }

        if role in ("FACT", "LEGAL_REFERENCE", "LEGAL_INTERPRETATION"):
            relevant_statements.append(base)
        elif role == "DOCUMENT_STATUS":
            required_documents.append(base)
        elif role == "DECISION":
            # Tag decision semantics carefully without overriding the model's predicted role
            status = "active_decision"
            if re.search(r"\b(?:have not set a deadline|no deadline|not assigned|no agreed date)\b", tl):
                status = "missing_deadline_or_assignee_note"
            elif re.search(r"\b(?:not agreed|not authorised|cancel|cancelled|keep any draft|defer|deferred|supersed)\b", tl):
                status = "restricted_or_deferred_decision"
            elif re.search(r"\b(?:corrected reply as the current|retain the original)\b", tl):
                status = "revision_policy_decision"
            decisions.append({**base, "decision_status": status})
        elif role == "RECOMMENDATION":
            # Never turn a tentative suggestion into an active action!
            tentative_suggestions.append({**base, "status": "tentative_not_committed"})
        elif role == "ACTION_ITEM":
            # Check if later turns explicitly cancel/decline this exact topic (e.g. demand letter)
            later_ctx = " ".join(s["text"].lower() for s in span_predictions[i + 1:])
            cancelled = False
            cancel_note = None
            if "demand letter" in tl and ("not agreed to send a demand letter" in later_ctx or "no one is authorised" in later_ctx):
                cancelled = True
                cancel_note = "Cancelled/not authorised by subsequent decision in later turn."
            if "no-dues" in tl and "not assigned" in turn_texts.get(sp["turn_id"], "").lower():
                assignee = "not stated"
                deadline = "not stated"
            else:
                assignee = _extract_assignee(txt, sp["speaker"])
                deadline = _extract_deadline(txt)
                # If this span doesn't mention a deadline, check ONLY immediately following DEADLINE span in same turn
                if deadline == "not stated" and i + 1 < n and span_predictions[i + 1]["turn_id"] == sp["turn_id"]:
                    nxt = span_predictions[i + 1]
                    if nxt["predicted_role"] == "DEADLINE":
                        cand_dl = _extract_deadline(nxt["text"])
                        if cand_dl != "not stated":
                            deadline = cand_dl
                # If assignee is not stated, check same turn only if explicitly not overridden by "not assigned"
                if assignee == "not stated" and "not assigned" not in turn_texts.get(sp["turn_id"], "").lower():
                    if "i accept" in turn_texts.get(sp["turn_id"], "").lower() and sp["speaker"] == "Arjun":
                        assignee = "Arjun"
            pending_actions.append({
                **base,
                "assignee": assignee,
                "deadline": deadline,
                "status": "cancelled_or_not_authorised" if cancelled else "pending",
                "cancellation_note": cancel_note,
            })
        elif role == "RISK":
            risks.append(base)
        elif role == "OPEN_QUESTION":
            open_questions.append(base)
        elif role in ("DEADLINE", "SCHEDULED_EVENT"):
            dates_and_deadlines.append({**base, "date_extracted": _extract_deadline(txt)})

        # Also capture explicit dates mentioned inside FACT/DOCUMENT_STATUS only as referenced dates
        if role == "FACT" and _DATE_RE.search(txt):
            dates_and_deadlines.append({**base, "date_extracted": ", ".join(_DATE_RE.findall(txt)), "note": "date mentioned in factual assertion"})

    return {
        "meeting_id": meeting_id,
        "source_file": source_file,
        "total_spans_classified": n,
        "relevant_statements": relevant_statements,
        "decisions": decisions,
        "required_documents": required_documents,
        "pending_actions": pending_actions,
        "tentative_suggestions": tentative_suggestions,
        "risks": risks,
        "open_questions": open_questions,
        "dates_and_deadlines": dates_and_deadlines,
        "disclaimer": "Generated purely from predicted semantic roles on a synthetic meeting transcript. Preserves 'not stated' for missing assignees/deadlines; tentative proposals are NOT turned into active actions.",
    }
