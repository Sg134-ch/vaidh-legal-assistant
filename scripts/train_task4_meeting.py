"""Task 4: Run Part 1 (dynamic comparison + C01-C09 claim checks) and Part 2 (initial vs trained
contextual Transformer adapter classifier + Client A structured minutes)."""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.evidence_review import (
    compare_two_accounts,
    evaluate_all_claim_checks,
    extract_payment_fields_from_pdf,
)
from src.meeting_classifier import (
    ContextualMeetingRoleClassifier,
    build_contextual_span_inputs,
    compute_macro_f1_report,
    generate_minutes_from_predictions,
    load_meeting_split,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode_split_pooled(meetings, batch_size: int = 128) -> torch.Tensor:
    """Encode each unique span ONCE with all-MiniLM-L6-v2 and assemble [h_target, h_prev, h_next] (1152-d)!
    Zero dilution of short target spans (like 'Agreed.' or 'by 10 April 2026'), AND ~3x faster encoding."""
    st_model = config.load_sentence_transformer(config.MEETING_BACKBONE_NAME, device="cpu")
    # Collect all span strings once per meeting (preserving speaker prefix)
    all_texts = []
    idx_map = []
    for m in meetings:
        sps = m["spans"]
        base = len(all_texts)
        for sp in sps:
            all_texts.append(f"{sp['speaker']}: {sp['text']}")
        idx_map.append((base, len(sps)))

    vecs = st_model.encode(all_texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    dim = vecs.shape[1]
    zero = np.zeros(dim, dtype=np.float32)

    out_rows = []
    for base, n in idx_map:
        for i in range(n):
            h_t = vecs[base + i]
            h_p = vecs[base + i - 1] if i > 0 else zero
            h_n = vecs[base + i + 1] if i + 1 < n else zero
            out_rows.append(np.concatenate([h_t, h_p, h_n], axis=0))
    return torch.tensor(np.vstack(out_rows), dtype=torch.float32)


def predict_from_pooled(model: ContextualMeetingRoleClassifier, H: torch.Tensor):
    model.eval()
    with torch.no_grad():
        logits = model.forward_from_pooled(H)
        probs = torch.softmax(logits, dim=-1)
        confs, preds = torch.max(probs, dim=-1)
    return preds.cpu().tolist(), [round(float(c), 4) for c in confs.cpu().tolist()]


def run_part1() -> dict:
    print("=== Task 4 Part 1: Dynamic Extraction, Comparison & Claim Checks ===", flush=True)
    pet_path = config.PACK_ROOT / "data" / "matters" / "matter-a" / "petition.pdf"
    v1_path = config.PACK_ROOT / "data" / "matters" / "matter-a" / "response_v1.pdf"
    v2_path = config.PACK_ROOT / "data" / "matters" / "matter-a" / "response_v2.pdf"

    pet = extract_payment_fields_from_pdf(pet_path, "matter-a-petition", "v1", "petitioner")
    r_v1 = extract_payment_fields_from_pdf(v1_path, "matter-a-response", "v1", "respondent")
    r_v2 = extract_payment_fields_from_pdf(v2_path, "matter-a-response", "v2", "respondent")

    cmp_v1 = compare_two_accounts(pet, r_v1)
    cmp_v2 = compare_two_accounts(pet, r_v2)

    ref_ex = json.loads(config.REVIEW_EXAMPLE_PATH.read_text(encoding="utf-8"))
    ref_check = {
        "payment_status_pet_match": pet["payment_status"]["value"] == ref_ex["fields"][0]["petition"]["value"],
        "payment_status_v1_match": r_v1["payment_status"]["value"] == ref_ex["fields"][0]["response_v1"]["value"],
        "amount_pet_match": pet["amount_paid"]["value"] == ref_ex["fields"][1]["petition"]["value"],
        "amount_v1_match": r_v1["amount_paid"]["value"] == ref_ex["fields"][1]["response_v1"]["value"],
        "date_pet_missing_match": (pet["payment_date"]["value"] is None) and (ref_ex["fields"][2]["petition"]["status"] == "missing"),
        "date_v1_match": r_v1["payment_date"]["value"] == ref_ex["fields"][2]["response_v1"]["value"],
        "date_v2_match": r_v2["payment_date"]["value"] == ref_ex["revision_check"]["changed_asserted_payment_date"],
    }
    print("  Comparison vs review_example.json:", ref_check, flush=True)

    claim_eval = evaluate_all_claim_checks(use_nli=False)
    print(f"  Claim checks (C01-C09): accuracy={claim_eval['accuracy_pct']}% ({claim_eval['correct_count']}/9), FAR={claim_eval['false_acceptance_rate_pct']}%, supported_accepted={claim_eval['supported_accepted']}, counts={claim_eval['decision_counts']}", flush=True)

    return {
        "petition_extracted": {k: v for k, v in pet.items() if k != "raw_text"},
        "response_v1_extracted": {k: v for k, v in r_v1.items() if k != "raw_text"},
        "response_v2_extracted": {k: v for k, v in r_v2.items() if k != "raw_text"},
        "comparison_v1": cmp_v1,
        "comparison_v2": cmp_v2,
        "reference_verification_only": ref_check,
        "claim_checks_evaluation": claim_eval,
    }


def run_part2() -> dict:
    print("\n=== Task 4 Part 2: Contextual Meeting Role Classifier (MiniLM + Residual Adapter) ===", flush=True)
    from transformers import AutoTokenizer

    set_seed(config.RANDOM_SEED)
    torch.set_num_threads(4)

    train_meetings = load_meeting_split(config.MEETING_TRAIN_PATH)
    dev_meetings = load_meeting_split(config.MEETING_DEV_PATH)
    eval_meetings = load_meeting_split(config.MEETING_EVAL_PATH)

    # Anti-leakage verification
    train_ids = {m["meeting_id"] for m in train_meetings}
    dev_ids = {m["meeting_id"] for m in dev_meetings}
    eval_ids = {m["meeting_id"] for m in eval_meetings}
    assert train_ids.isdisjoint(dev_ids) and train_ids.isdisjoint(eval_ids) and dev_ids.isdisjoint(eval_ids)
    assert "matter-a-meeting" in eval_ids and "matter-a-meeting" not in train_ids and "matter-a-meeting" not in dev_ids

    train_ex = build_contextual_span_inputs(train_meetings)
    dev_ex = build_contextual_span_inputs(dev_meetings)
    eval_ex = build_contextual_span_inputs(eval_meetings)
    y_train = torch.tensor([e["label_id"] for e in train_ex], dtype=torch.long)
    y_dev = [e["label_id"] for e in dev_ex]
    y_eval = [e["label_id"] for e in eval_ex]
    print(f"  Spans loaded: train={len(train_ex)} ({len(train_meetings)} mtgs), dev={len(dev_ex)} ({len(dev_meetings)} mtgs), public_eval={len(eval_ex)} ({len(eval_meetings)} mtgs)", flush=True)

    set_seed(config.RANDOM_SEED)
    model = ContextualMeetingRoleClassifier(config.MEETING_BACKBONE_NAME, num_labels=12, adapter_dim=256, input_dim=1152, dropout=0.3, load_backbone=False)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = 22_713_216 + trainable_params
    print(f"  Trainable adapter+head params: {trainable_params:,} / {total_params:,} ({trainable_params/total_params:.2%}) [1152-d concat context]", flush=True)

    # Compute exact un-diluted [h_target, h_prev, h_next] contextual vectors ONCE (super fast!)
    t_enc = time.perf_counter()
    print("  Encoding train / dev / public_eval contextual spans [target, prev, next]...", flush=True)
    H_train = encode_split_pooled(train_meetings, batch_size=64)
    H_dev = encode_split_pooled(dev_meetings, batch_size=64)
    H_eval = encode_split_pooled(eval_meetings, batch_size=64)
    print(f"  Contextual encoding finished in {time.perf_counter() - t_enc:.1f}s (shapes: {tuple(H_train.shape)}, {tuple(H_dev.shape)}, {tuple(H_eval.shape)})", flush=True)

    # 1. INITIAL BASELINE: exact same architecture, freshly initialized adapter + 12-label head (seed=42, ZERO updates!)
    init_eval_preds, init_eval_confs = predict_from_pooled(model, H_eval)
    init_report = compute_macro_f1_report(y_eval, init_eval_preds)
    print(f"  [INITIAL BASELINE] public_eval macro-F1={init_report['macro_f1_pct']}% acc={init_report['accuracy']*100:.2f}%", flush=True)

    # 2. TRAIN ADAPTER + HEAD (inverse-sqrt class-weighted CrossEntropyLoss for macro-F1, AdamW + CosineLR)
    cnt = Counter(e["label_id"] for e in train_ex)
    raw_w = np.array([1.0 / np.sqrt(max(cnt.get(i, 1), 1)) for i in range(12)], dtype=np.float32)
    class_weights = torch.tensor(raw_w / raw_w.mean(), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.03)

    adapter_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(adapter_params, lr=1.5e-3, weight_decay=0.03)
    epochs = 25
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_loader = DataLoader(TensorDataset(H_train, y_train), batch_size=64, shuffle=True)

    best_dev_f1 = -1.0
    best_epoch = 0
    best_state = None
    training_log = []

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for h_b, y_b in train_loader:
            optimizer.zero_grad()
            logits = model.forward_from_pooled(h_b)
            loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter_params, 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(y_b)
        scheduler.step()
        avg_loss = total_loss / len(train_ex)

        # Tune / select strictly on dev split macro-F1!
        dev_preds, _ = predict_from_pooled(model, H_dev)
        dev_report = compute_macro_f1_report(y_dev, dev_preds)
        if ep == 1 or ep % 5 == 0 or dev_report["macro_f1"] > best_dev_f1:
            print(f"  Epoch {ep:2d}/{epochs}: loss={avg_loss:.4f} | dev macro-F1={dev_report['macro_f1_pct']}% | acc={dev_report['accuracy']*100:.2f}%", flush=True)
        training_log.append({
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "dev_macro_f1": dev_report["macro_f1"],
            "dev_macro_f1_pct": dev_report["macro_f1_pct"],
            "dev_accuracy": dev_report["accuracy"],
        })
        if dev_report["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_report["macro_f1"]
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Save compact trained adapter checkpoint!
    ckpt_path = config.MODELS_DIR / "meeting_role_classifier.pt"
    torch.save({
        "backbone_name": config.MEETING_BACKBONE_NAME,
        "architecture": "MiniLM-L6-v2 (frozen, [h_target, h_prev, h_next] 1152-d) + Residual Bottleneck Adapter (1152->256->1152) + 12-label head",
        "labels": config.MEETING_LABELS,
        "input_dim": 1152,
        "adapter_dim": 256,
        "dropout": 0.3,
        "best_epoch": best_epoch,
        "best_dev_macro_f1": best_dev_f1,
        "state_dict": best_state,
    }, ckpt_path)
    print(f"  [SAVED] {ckpt_path.name} ({ckpt_path.stat().st_size / (1024**2):.2f} MiB), best_epoch={best_epoch}, best_dev_macro_f1={best_dev_f1*100:.2f}%", flush=True)

    # Reload best checkpoint and evaluate on IDENTICAL public_eval spans
    model.load_state_dict(best_state)
    ft_eval_preds, ft_eval_confs = predict_from_pooled(model, H_eval)
    ft_report = compute_macro_f1_report(y_eval, ft_eval_preds)
    print(f"  [FINE-TUNED ADAPTER] public_eval macro-F1={ft_report['macro_f1_pct']}% acc={ft_report['accuracy']*100:.2f}% (delta=+{round(ft_report['macro_f1_pct']-init_report['macro_f1_pct'], 2)} pts)", flush=True)

    # Save per-span public_eval predictions (initial vs fine-tuned)
    pred_rows = []
    client_a_span_preds = []
    error_examples = []
    for ex, p_init, c_init, p_ft, c_ft in zip(eval_ex, init_eval_preds, init_eval_confs, ft_eval_preds, ft_eval_confs):
        row = {
            "meeting_id": ex["meeting_id"],
            "source_file": ex["source_file"],
            "span_id": ex["span_id"],
            "turn_id": ex["turn_id"],
            "speaker": ex["speaker"],
            "offset_start": ex["offset_start"],
            "offset_end": ex["offset_end"],
            "text": ex["text"],
            "gold_role": ex["label"],
            "initial_pred_role": config.ID2LABEL[p_init],
            "initial_confidence": c_init,
            "predicted_role": config.ID2LABEL[p_ft],
            "confidence": c_ft,
            "correct_ft": (ex["label_id"] == p_ft),
        }
        pred_rows.append(row)
        if ex["meeting_id"] == "matter-a-meeting":
            client_a_span_preds.append(row)
        if not row["correct_ft"] and len(error_examples) < 12:
            error_examples.append(row)

    preds_path = config.ARTIFACTS_DIR / "task4_meeting_public_eval_predictions.jsonl"
    with open(preds_path, "w", encoding="utf-8") as f:
        for r in pred_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Generate Client A structured minutes from PREDICTED roles ONLY!
    client_a_minutes = generate_minutes_from_predictions(
        client_a_span_preds,
        meeting_id="matter-a-meeting",
        source_file="data/meetings/client_a_meeting.txt",
    )
    minutes_path = config.ARTIFACTS_DIR / "task4_client_a_minutes.json"
    minutes_path.write_text(json.dumps(client_a_minutes, ensure_ascii=False, indent=2), encoding="utf-8")

    ca_gold = [config.LABEL2ID[r["gold_role"]] for r in client_a_span_preds]
    ca_pred = [config.LABEL2ID[r["predicted_role"]] for r in client_a_span_preds]
    ca_report = compute_macro_f1_report(ca_gold, ca_pred)
    print(f"  [CLIENT A ONLY] spans={len(client_a_span_preds)} macro-F1={ca_report['macro_f1_pct']}% acc={ca_report['accuracy']*100:.2f}%", flush=True)

    return {
        "backbone": config.MEETING_BACKBONE_NAME,
        "initial_baseline_explanation": (
            "Uses the pretrained sentence-transformers/all-MiniLM-L6-v2 encoder to embed [target, prev, next] spans "
            "separately (1152-d concatenated representation) plus a freshly initialized residual bottleneck Adapter "
            "(1152->256->1152) and 12-label linear classification head (seed=42, zero gradient updates). "
            "Architecture, label schema (IDs 0..11), supplied span boundaries, and surrounding-span context rules "
            "are identical before and after training."
        ),
        "fine_tuning_strategy": (
            "Trained a residual bottleneck Adapter (LayerNorm -> Linear(1152,256) -> GELU -> Dropout(0.30) -> Linear(256,1152) "
            "+ residual skip + LayerNorm) and 12-label linear head on top of frozen all-MiniLM-L6-v2 un-diluted "
            "[h_target, h_prev, h_next] contextual span embeddings; inverse-sqrt class-weighted CrossEntropyLoss "
            "(label_smoothing=0.03), AdamW (lr=1.5e-3, wd=0.03), CosineAnnealingLR (25 epochs); best epoch selected strictly on dev macro-F1."
        ),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "best_epoch": best_epoch,
        "best_dev_macro_f1": round(best_dev_f1, 4),
        "training_log": training_log,
        "initial_public_eval": init_report,
        "finetuned_public_eval": ft_report,
        "macro_f1_delta_pts": round(ft_report["macro_f1_pct"] - init_report["macro_f1_pct"], 2),
        "client_a_public_eval_subset": ca_report,
        "sample_errors": error_examples,
        "checkpoint_path": str(ckpt_path.relative_to(config.BASE_DIR)),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024**2), 2),
        "limitation": "Synthetic meetings share recurring phrase templates and provisional labels; macro-F1 on real-world noisy transcripts with ASR errors and implicit roles would be lower. Adapter training keeps the MiniLM backbone frozen to stay fast and low-RAM on CPU.",
    }


def main() -> None:
    p1 = run_part1()
    p2 = run_part2()
    out = {"part1_evidence_review": p1, "part2_meeting_classifier": p2}
    out_path = config.ARTIFACTS_DIR / "task4_results.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSaved:", out_path, flush=True)


if __name__ == "__main__":
    main()
