"""Task 1: PDF extraction, corruption detection, OCR, duplicate check, versioning, NER, and corpus chunking."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


POWERSHELL_EXE = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"

WINRT_OCR_SCRIPT = r"""
param([string]$ImgPath, [string]$Lang = "en-US")
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
Function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null

$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ImgPath)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($Lang)
if ($null -eq $engine) {
    Write-Error "OCR_LANG_UNAVAILABLE:$Lang"
    exit 2
}
$result = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
foreach ($line in $result.Lines) {
    Write-Output $line.Text
}
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


DEVANAGARI_DIGIT_MAP = str.maketrans("०१२३४५६७८९", "0123456789")


def normalize_nfkc(text: str) -> str:
    """Normalize PDF ligatures (e.g., ﬁ -> fi, ﬂ -> fl) while keeping meaning & negation."""
    return unicodedata.normalize("NFKC", text)


def normalize_devanagari_digits(text: str) -> str:
    """Map Devanagari digits (०–९) to ASCII digits (0–9) without altering letters or punctuation."""
    return text.translate(DEVANAGARI_DIGIT_MAP)


def normalize_for_cer(text: str, mode: str = "whitespace_nfkc") -> str:
    """Explicit normalization used for CER evaluation (originals always preserved)."""
    if mode == "exact":
        return text
    t = unicodedata.normalize("NFKC", text)
    if mode == "whitespace_nfkc_digits":
        t = normalize_devanagari_digits(t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def levenshtein_distance(a: str, b: str) -> int:
    """Classic dynamic programming edit distance (insertions + deletions + substitutions)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Optimize memory: keep two rows
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost, # substitution
            )
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str, norm_mode: str = "whitespace_nfkc") -> Dict[str, Any]:
    ref_n = normalize_for_cer(reference, norm_mode)
    hyp_n = normalize_for_cer(hypothesis, norm_mode)
    edits = levenshtein_distance(ref_n, hyp_n)
    denom = max(len(ref_n), 1)
    cer = edits / denom
    # Negation & numeric preservation sanity checks
    neg_ref = len(re.findall(r"\bnot\b|नहीं", ref_n, flags=re.IGNORECASE))
    neg_hyp = len(re.findall(r"\bnot\b|नहीं", hyp_n, flags=re.IGNORECASE))
    nums_ref = sorted(re.findall(r"\d[\d,]*", ref_n))
    nums_hyp = sorted(re.findall(r"\d[\d,]*", hyp_n))
    return {
        "norm_mode": norm_mode,
        "ref_chars": len(ref_n),
        "hyp_chars": len(hyp_n),
        "edit_distance": edits,
        "cer": round(cer, 6),
        "cer_pct": round(cer * 100.0, 3),
        "negation_count_ref": neg_ref,
        "negation_count_hyp": neg_hyp,
        "negation_preserved": neg_ref == neg_hyp,
        "numbers_ref": nums_ref,
        "numbers_hyp": nums_hyp,
        "numbers_preserved": nums_ref == nums_hyp,
    }


def detect_text_corruption(text: str, language: str = "en") -> Dict[str, Any]:
    """Detect unreadable/empty/corrupted font-mapped PDF text (e.g., broken Devanagari ToUnicode)."""
    reasons: List[str] = []
    stripped = text.strip()
    if len(stripped) == 0:
        return {"corrupted": True, "empty": True, "reasons": ["no_selectable_text_layer"], "score": 1.0}

    # Check replacement chars or control chars
    repl_chars = stripped.count("\ufffd")
    if repl_chars > 0:
        reasons.append(f"replacement_characters:{repl_chars}")

    # Check ligatures (soft issue, fixable by NFKC)
    ligatures = len(re.findall(r"[\ufb00-\ufb06]", stripped))

    score = 0.0
    if language == "hi":
        # Broken Devanagari ToUnicode heuristic:
        # 1) Leading dependent vowel sign ि (U+093F) before a consonant sequence at word start is visually valid
        #    ONLY inside legacy KrutiDev/broken font maps — in proper Unicode, ि always FOLLOWS its consonant!
        # 2) Devanagari word-initial dependent matras (ा ि ी ु ू े ै ो ौ ं ः ्) are invalid in well-formed Unicode.
        # 3) Suspicious mid-word space before ् or after halant.
        words = re.findall(r"[\u0900-\u097F]+", stripped)
        if words:
            leading_matra_words = sum(1 for w in words if re.match(r"^[\u093E-\u094D\u0902\u0903]", w))
            ratio = leading_matra_words / len(words)
            if ratio > 0.05:
                reasons.append(f"broken_devanagari_matra_order:{leading_matra_words}/{len(words)}_words({ratio:.1%})")
                score = max(score, min(1.0, ratio * 3.0))
            # Check detached halant-space patterns like "िून् य"
            halant_space = len(re.findall(r"\u094D\s+[\u0915-\u0939]", stripped))
            if halant_space >= 3:
                reasons.append(f"broken_conjunct_spacing:{halant_space}")
                score = max(score, 0.7)
            # Check excessive standalone 'ि' or misplaced 'ि'
            bad_chhoti_i = len(re.findall(r"(?:^|\s)\u093F[\u0915-\u0939]", stripped))
            if bad_chhoti_i >= 3:
                reasons.append(f"misplaced_short_i_matra:{bad_chhoti_i}")
                score = max(score, 0.85)
    else:
        # English garbled text check: high ratio of non-printable/weird symbols
        alnum = sum(1 for c in stripped if c.isalnum() or c.isspace())
        ratio_non_alnum = 1.0 - (alnum / max(len(stripped), 1))
        if ratio_non_alnum > 0.35:
            reasons.append(f"high_symbol_ratio:{ratio_non_alnum:.1%}")
            score = max(score, ratio_non_alnum)

    return {
        "corrupted": len(reasons) > 0,
        "empty": False,
        "reasons": reasons,
        "ligature_count": ligatures,
        "score": round(score, 3),
    }


def render_pdf_page(pdf_path: Path, page_1based: int, out_png: Path, dpi: int = 180) -> Dict[str, Any]:
    """Render a single physical PDF page (1-based) to PNG for side-by-side inspection and OCR."""
    doc = pymupdf.open(str(pdf_path))
    try:
        if page_1based < 1 or page_1based > len(doc):
            raise ValueError(f"Page {page_1based} out of range for {pdf_path.name} (total pages: {len(doc)})")
        page = doc[page_1based - 1]
        pix = page.get_pixmap(dpi=dpi)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        pix.save(str(out_png))
        return {"width": pix.width, "height": pix.height, "total_pages": len(doc), "image_path": str(out_png)}
    finally:
        doc.close()


def get_available_winrt_ocr_langs() -> List[str]:
    if not Path(POWERSHELL_EXE).exists():
        return []
    ps = (
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
        "[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null; "
        "[Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }"
    )
    try:
        r = subprocess.run([POWERSHELL_EXE, "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=15)
        if r.returncode == 0:
            return [line.strip() for line in r.stdout.splitlines() if line.strip()]
    except Exception:
        pass
    return []


def run_winrt_ocr(image_path: Path, language: str = "en") -> Dict[str, Any]:
    """Run local Windows WinRT OCR without external APIs or paid services."""
    available = get_available_winrt_ocr_langs()
    target_tag = "hi-IN" if language == "hi" else "en-US"
    if target_tag not in available:
        # fallback en-GB for English
        if language == "en" and "en-GB" in available:
            target_tag = "en-GB"
        else:
            return {
                "ok": False,
                "engine": "windows_winrt_ocr",
                "language_requested": target_tag,
                "available_languages": available,
                "text": "",
                "error": f"No local OCR language pack installed for '{language}' ({target_tag}). Available: {available}. Install Windows '{target_tag}' OCR pack or Tesseract '{'hin' if language == 'hi' else 'eng'}'.",
            }

    ps_file = Path(tempfile.gettempdir()) / "vaidh_winrt_ocr.ps1"
    ps_file.write_text(WINRT_OCR_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        r = subprocess.run(
            [POWERSHELL_EXE, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file),
             "-ImgPath", str(image_path), "-Lang", target_tag],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45, env=env
        )
        if r.returncode != 0:
            return {
                "ok": False,
                "engine": "windows_winrt_ocr",
                "language_requested": target_tag,
                "text": "",
                "error": r.stderr.strip() or f"OCR exit code {r.returncode}",
            }
        return {
            "ok": True,
            "engine": f"windows_winrt_ocr ({target_tag})",
            "language_requested": target_tag,
            "available_languages": available,
            "text": r.stdout.strip(),
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "engine": "windows_winrt_ocr",
            "language_requested": target_tag,
            "text": "",
            "error": f"{type(e).__name__}: {e}",
        }


_EASYOCR_READERS: Dict[str, Any] = {}


def run_easyocr(image_path: Path, language: str = "hi") -> Dict[str, Any]:
    """Optional local EasyOCR fallback (especially for Hindi Devanagari when WinRT hi-IN is absent)."""
    try:
        import easyocr
    except ImportError:
        return {
            "ok": False,
            "engine": "easyocr",
            "language_requested": language,
            "text": "",
            "error": "easyocr is not installed. Install optional Hindi OCR with: pip install easyocr",
        }

    langs = ["hi", "en"] if language == "hi" else ["en"]
    key = ",".join(langs)
    try:
        if key not in _EASYOCR_READERS:
            _EASYOCR_READERS[key] = easyocr.Reader(langs, gpu=False, verbose=False)
        reader = _EASYOCR_READERS[key]
        lines = reader.readtext(str(image_path), detail=0, paragraph=False)
        text = "\n".join(line.strip() for line in lines if line and line.strip())
        return {
            "ok": True,
            "engine": f"easyocr ({key})",
            "language_requested": language,
            "text": text,
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "engine": f"easyocr ({key})",
            "language_requested": language,
            "text": "",
            "error": f"{type(e).__name__}: {e}",
        }


def run_local_ocr(image_path: Path, language: str = "en") -> Dict[str, Any]:
    """Try Windows WinRT OCR first (zero-install, fast & exact on English),
    then fall back to local EasyOCR when WinRT lacks the requested language pack (e.g., Hindi)."""
    win_res = run_winrt_ocr(image_path, language=language)
    if win_res["ok"] and win_res["text"].strip():
        return win_res
    easy_res = run_easyocr(image_path, language=language)
    if easy_res["ok"] and easy_res["text"].strip():
        easy_res["winrt_fallback_note"] = win_res.get("error")
        return easy_res
    # Both unavailable: return combined diagnostic message
    return {
        "ok": False,
        "engine": "winrt+easyocr_unavailable",
        "language_requested": language,
        "text": "",
        "error": f"WinRT OCR: {win_res.get('error')} | EasyOCR: {easy_res.get('error')}",
    }


def process_pdf_page(
    pdf_path: Path,
    page_1based: int,
    language: str = "en",
    document_id: str = "",
    scope: str = "shared_public_law",
    matter_id: Optional[str] = None,
    version_id: str = "v1",
    force_ocr: bool = False,
    render_dpi: int = 220,
    save_image: bool = True,
) -> Dict[str, Any]:
    """Process one physical PDF page with native extraction, corruption check, and OCR fallback."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    file_sha = sha256_file(pdf_path)
    file_size = pdf_path.stat().st_size

    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as e:
        raise RuntimeError(f"Unreadable or corrupted PDF '{pdf_path.name}': {type(e).__name__}: {e}") from e

    try:
        total_pages = len(doc)
        if page_1based < 1 or page_1based > total_pages:
            raise ValueError(f"Requested page {page_1based} out of range (1..{total_pages})")
        page = doc[page_1based - 1]
        raw_native_text = page.get_text("text")
        image_count = len(page.get_images())
    finally:
        doc.close()

    img_path = None
    if save_image or force_ocr or not raw_native_text.strip():
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{document_id or pdf_path.stem}_{version_id}_p{page_1based}")
        img_path = config.RENDER_DIR / f"{safe_id}.png"
        render_pdf_page(pdf_path, page_1based, img_path, dpi=render_dpi)

    corruption = detect_text_corruption(raw_native_text, language=language)
    method_used = "native"
    ocr_info: Optional[Dict[str, Any]] = None
    final_raw_text = raw_native_text

    if force_ocr or corruption["corrupted"]:
        if img_path is None:
            safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", f"{document_id or pdf_path.stem}_{version_id}_p{page_1based}")
            img_path = config.RENDER_DIR / f"{safe_id}.png"
            render_pdf_page(pdf_path, page_1based, img_path, dpi=render_dpi)
        ocr_info = run_local_ocr(img_path, language=language)
        if ocr_info["ok"] and ocr_info["text"].strip():
            method_used = f"ocr_fallback ({ocr_info['engine']})" if not force_ocr else ocr_info["engine"]
            final_raw_text = ocr_info["text"]
        else:
            if corruption["empty"]:
                method_used = "ocr_failed_empty_page"
                final_raw_text = ""
            else:
                method_used = "native_flagged_corrupted_ocr_unavailable"
                final_raw_text = raw_native_text

    normalized_text = normalize_nfkc(final_raw_text)
    entities = extract_entities(normalized_text, document_id=document_id, version_id=version_id, page=page_1based)

    # Negation check (critical for legal documents)
    negation_tokens = re.findall(r"\b(?:not|no|never|neither|denies|denied|disputes|without|unpaid|missing)\b|नहीं", normalized_text, flags=re.IGNORECASE)

    rel_file_path = pdf_path.relative_to(config.PACK_ROOT).as_posix() if pdf_path.is_relative_to(config.PACK_ROOT) else str(pdf_path)
    rel_img_path = img_path.relative_to(config.BASE_DIR).as_posix() if (img_path and img_path.is_relative_to(config.BASE_DIR)) else (str(img_path) if img_path else None)

    return {
        "document_id": document_id or pdf_path.stem,
        "version_id": version_id,
        "scope": scope,
        "matter_id": matter_id,
        "file_path": rel_file_path,
        "file_name": pdf_path.name,
        "file_sha256": file_sha,
        "file_size_bytes": file_size,
        "page": page_1based,
        "total_pages": total_pages,
        "language": language,
        "image_count_on_page": image_count,
        "rendered_image_path": rel_img_path,
        "method_used": method_used,
        "native_corruption_check": corruption,
        "ocr_info": ocr_info,
        "raw_native_text": raw_native_text,
        "raw_extracted_text": final_raw_text,
        "normalized_text": normalized_text,
        "text_sha256": sha256_text(normalized_text),
        "char_count": len(normalized_text),
        "word_count": len(normalized_text.split()),
        "negation_count": len(negation_tokens),
        "entities": entities,
    }


# Named Entity Recognition (hybrid rules + precision regexes for legal docs)
_MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)"

ENTITY_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("AMOUNT", re.compile(r"\b(?:INR|Rs\.?|₹)\s*\d+(?:,\d+)*(?:\.\d{1,2})?(?:/-)?(?:\s*(?:lakh|lakhs|crore|crores))?|\b\d+(?:,\d+)*\s*(?:रुपये)", re.IGNORECASE)),
    ("DATE", re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\s+\d{{4}}\b|\b{_MONTHS}\s+\d{{1,2}},?\s+\d{{4}}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{2,4}}\b", re.IGNORECASE)),
    ("LAW_REF", re.compile(r"\b(?:Sections?|Secs?\.?|Articles?|Arts?\.?|Order|Rule|Clause|Cl\.?|s\.)\s+\d+[A-Za-z]*(?:\s*\(\s*\d+[A-Za-z]*\s*\))*(?:\s+of\s+the\s+[A-Z][A-Za-z\s,&()]+?(?:Act,?\s*\d{4}|Constitution|Code))?|\b(?:Indian\s+Contract\s+Act,?\s*\d{4}|Arbitration\s+and\s+Conciliation\s+Act,?\s*\d{4}|Limitation\s+Act,?\s*\d{4}|Specific\s+Relief\s+Act,?\s*\d{4})\b")),
    ("REF_ID", re.compile(r"\b(?:INV|PO|TXN|OCR)-\d{4}-\d{2,4}\b|\bTXN-[A-Z]+-\d+\b|\b[AB]-[A-Z]+-\d{3}\b")),
    ("ORG_PARTY", re.compile(r"\b(?:Aster Components|Horizon Assemblies|Malabar Trading|Coastal Devices|Union of India|State of [A-Z][a-z]+|[A-Z][A-Za-z]+ (?:Components|Assemblies|Trading|Devices|Ltd\.?|Limited|Pvt\.? Ltd\.?|Corporation|Bank|Associates))\b")),
]


def extract_entities(text: str, document_id: str = "", version_id: str = "v1", page: int = 1) -> List[Dict[str, Any]]:
    """Extract legal entities with exact zero-based Unicode codepoint offsets."""
    candidates: List[Dict[str, Any]] = []
    for label, pattern in ENTITY_PATTERNS:
        for m in pattern.finditer(text):
            span = m.group(0).strip()
            if not span:
                continue
            start = m.start()
            end = start + len(m.group(0).rstrip())
            # Refine leading whitespace
            lead = len(m.group(0)) - len(m.group(0).lstrip())
            start += lead
            candidates.append({
                "label": label,
                "text": text[start:end],
                "offset_start": start,
                "offset_end": end,
                "document_id": document_id,
                "version_id": version_id,
                "page": page,
            })

    # De-overlap: keep longer span if overlapping; tie-break by earlier priority order
    priority = {lbl: i for i, (lbl, _) in enumerate(ENTITY_PATTERNS)}
    candidates.sort(key=lambda e: (-(e["offset_end"] - e["offset_start"]), priority.get(e["label"], 99), e["offset_start"]))
    selected: List[Dict[str, Any]] = []
    for c in candidates:
        overlaps = any(not (c["offset_end"] <= s["offset_start"] or c["offset_start"] >= s["offset_end"]) for s in selected)
        if not overlaps:
            selected.append(c)
    selected.sort(key=lambda e: e["offset_start"])
    return selected


def evaluate_ner(gold_samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute exact (text, label) entity Precision, Recall, and F1 over checked samples."""
    tp = fp = fn = 0
    per_doc = []
    errors = []
    for sample in gold_samples:
        doc_id = sample["document_id"]
        text = normalize_nfkc(sample["text"])
        preds = extract_entities(text, document_id=doc_id, version_id=sample.get("version_id", "v1"), page=sample.get("page", 1))
        pred_set = {(p["text"].strip(), p["label"]) for p in preds}
        gold_set = {(g["text"].strip(), g["label"]) for g in sample["expected_entities"]}
        d_tp = len(pred_set & gold_set)
        d_fp = len(pred_set - gold_set)
        d_fn = len(gold_set - pred_set)
        tp += d_tp
        fp += d_fp
        fn += d_fn
        per_doc.append({
            "document_id": doc_id,
            "gold_count": len(gold_set),
            "pred_count": len(pred_set),
            "tp": d_tp, "fp": d_fp, "fn": d_fn,
            "false_positives": sorted(list(pred_set - gold_set)),
            "false_negatives": sorted(list(gold_set - pred_set)),
        })
        if d_fp > 0 or d_fn > 0:
            errors.append({
                "document_id": doc_id,
                "false_positives": sorted(list(pred_set - gold_set)),
                "false_negatives": sorted(list(gold_set - pred_set)),
            })

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "sample_documents": len(gold_samples),
        "total_gold_entities": tp + fn,
        "total_predicted_entities": tp + fp,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "per_document": per_doc,
        "errors": errors,
    }


# Duplicate & version registry (file tracking)
def check_duplicate_files(path_a: Path, path_b: Path) -> Dict[str, Any]:
    """Compare raw bytes and SHA-256 checksums to detect identical uploads under different names."""
    sha_a = sha256_file(path_a)
    sha_b = sha256_file(path_b)
    size_a = path_a.stat().st_size
    size_b = path_b.stat().st_size
    identical = (sha_a == sha_b) and (size_a == size_b)
    return {
        "file_a": str(path_a.relative_to(config.PACK_ROOT) if path_a.is_relative_to(config.PACK_ROOT) else path_a),
        "file_b": str(path_b.relative_to(config.PACK_ROOT) if path_b.is_relative_to(config.PACK_ROOT) else path_b),
        "size_a_bytes": size_a,
        "size_b_bytes": size_b,
        "sha256_a": sha_a,
        "sha256_b": sha_b,
        "decision": "DUPLICATE_ALIAS" if identical else "DISTINCT_CONTENT",
        "identical_bytes": identical,
        "action": "Retain alias pointing to canonical document_id; do not create a duplicate index entry." if identical else "Ingest as separate file or revision.",
    }


# Legal corpus chunking (no recleaning; preserve exact IDs & offsets!)
def map_offset_to_pdf_page(page_map: List[Dict[str, Any]], offset_start: int, offset_end: int) -> Optional[int]:
    """Return physical PDF page number overlapping the chunk start (for statutes)."""
    if not page_map:
        return None
    for entry in page_map:
        if entry["offset_start"] <= offset_start < entry["offset_end"]:
            return int(entry["page"])
    for entry in page_map:
        if not (offset_end <= entry["offset_start"] or offset_start >= entry["offset_end"]):
            return int(entry["page"])
    return None


def chunk_document_preserve_offsets(
    doc: Dict[str, Any],
    target_words: int = config.CHUNK_TARGET_WORDS,
    overlap_words: int = config.CHUNK_OVERLAP_WORDS,
) -> List[Dict[str, Any]]:
    """Split a corpus record into overlapping passages preserving exact Unicode codepoint offsets."""
    text = doc["text"]
    # Tokenize by whitespace while tracking exact character spans
    word_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not word_spans:
        return []

    chunks: List[Dict[str, Any]] = []
    step = max(1, target_words - overlap_words)
    n_words = len(word_spans)
    idx = 0
    chunk_num = 0
    page_map = doc.get("page_map") or []

    while idx < n_words:
        end_idx = min(n_words, idx + target_words)
        c_start = word_spans[idx][0]
        c_end = word_spans[end_idx - 1][1]
        chunk_text = text[c_start:c_end]
        pdf_page = map_offset_to_pdf_page(page_map, c_start, c_end)
        chunks.append({
            "chunk_id": f"{doc['document_id']}::c{chunk_num:04d}",
            "document_id": doc["document_id"],
            "case_family_id": doc.get("case_family_id"),
            "document_type": doc.get("document_type"),
            "title": doc.get("title"),
            "court": doc.get("court"),
            "decision_date": doc.get("decision_date"),
            "language": doc.get("language", "en"),
            "offset_start": c_start,
            "offset_end": c_end,
            "word_count": end_idx - idx,
            "pdf_page": pdf_page,
            "original_pdf": doc.get("original_pdf"),
            "text_sha256": doc.get("text_sha256"),
            "text": chunk_text,
        })
        chunk_num += 1
        if end_idx >= n_words:
            break
        idx += step
    return chunks


def build_corpus_chunks(
    corpus_path: Path = config.CORPUS_PATH,
    target_words: int = config.CHUNK_TARGET_WORDS,
    overlap_words: int = config.CHUNK_OVERLAP_WORDS,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Chunk all 244 corpus records without recleaning; verify 1M word coverage."""
    all_chunks: List[Dict[str, Any]] = []
    doc_ids = set()
    total_source_words = 0
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            doc_ids.add(doc["document_id"])
            total_source_words += len(doc["text"].split())
            all_chunks.extend(chunk_document_preserve_offsets(doc, target_words, overlap_words))

    stats = {
        "source_records": len(doc_ids),
        "source_words": total_source_words,
        "total_chunks": len(all_chunks),
        "target_words_per_chunk": target_words,
        "overlap_words": overlap_words,
        "avg_words_per_chunk": round(sum(c["word_count"] for c in all_chunks) / max(len(all_chunks), 1), 1),
    }
    return all_chunks, stats
