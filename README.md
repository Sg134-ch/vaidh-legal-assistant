# Vaidh — Local Legal Research & Evidence Review App

Submission for the **Applied AI Developer Assignment (Exploration Lab, IIT Kanpur)**.  
Runs locally on CPU with no paid APIs or external calls at runtime. The original `Applied_AI_Student_Pack/` folder is kept read-only; all code, artifacts, and saved models live in `vaidh_app/`.

## Layout

```text
Applied_AI_Student_Pack(5)/
├── Applied_AI_Student_Pack/      # Supplied dataset (untouched)
└── vaidh_app/
    ├── app.py                    # 5-tab Streamlit UI (light/dark mode aware)
    ├── config.py                 # Paths, model loaders, fixed 12 labels, constants
    ├── requirements.txt
    ├── README.md
    ├── TECHNICAL_REPORT.pdf      # 2-page report
    ├── src/
    │   ├── pdf_pipeline.py       # Task 1: native/WinRT/EasyOCR, corruption check, SHA-256 dup, NER, chunking
    │   ├── search_engine.py      # Task 2.1: BM25, MiniLM dense, Hybrid RRF, filters, Q10, cited QA
    │   ├── graph_rag.py          # Task 2.2: 13-doc NetworkX subgraph + filter-safe expansion
    │   ├── reranker.py           # Task 3: leakage audit, 10 features, BCE vs RankNet
    │   ├── evidence_review.py    # Task 4.1: dynamic PDF comparison + C01-C09 checks + optional NLI
    │   ├── meeting_classifier.py # Task 4.2: MiniLM [target, prev, next] adapter + minutes
    │   ├── report_export.py      # Downloadable client-scoped PDF Evidence Brief (ReportLab)
    │   └── dependability.py      # Task 5: matter isolation, versioned citations, cache, errors
    ├── scripts/                  # Reproducible offline scripts (Tasks 1-5 + PDF report)
    ├── tests/test_vaidh.py       # 14 pytest checks
    ├── artifacts/                # Saved indexes, logs, graph, checked pairs, NLI comparison, predictions
    └── models/                   # Reranker JSONs + meeting adapter checkpoint (.pt)
```

## Setup & Launch

Tested on **Windows 11, Python 3.13.7, 12 logical CPUs, 7.35 GiB RAM (no GPU)**.

```bash
pip install -r vaidh_app/requirements.txt
streamlit run vaidh_app/app.py
```

Keep `Applied_AI_Student_Pack/` right next to `vaidh_app/` so relative paths in `config.py` resolve automatically. Precomputed indexes and model checkpoints are already saved in `artifacts/` and `models/`, so the UI opens straight away.

Note on pretrained weights: `sentence-transformers/all-MiniLM-L6-v2` and `cross-encoder/nli-deberta-v3-small` load from the local HuggingFace cache first (`local_files_only=True`) and fall back to downloading once automatically on a fresh machine with internet access. For Hindi OCR, Windows WinRT `hi-IN` is tried first, then optional `easyocr` (`['hi', 'en']`) if installed.

## Key UI Features
- **Live PDF Uploader (Tab 1):** Drag in any unseen PDF to run live native extraction, Devanagari corruption detection, WinRT/EasyOCR fallback, SHA-256 duplicate detection, and inline colored entity highlighting.
- **Interactive Charts & Graph (Tabs 2–5):** Sparse/Dense/Hybrid comparison bars, hoverable 13-doc GraphRAG network diagram (dashed orange = ambiguous links), reranker comparison + learned weights, Task 4 per-class F1, training curve, **12×12 confusion matrix heatmap**, and log-scale latency chart.
- **One-Click Client Brief PDF (Tab 4):** Exports a ReportLab PDF brief strictly scoped to the active client (`matter-a` includes comparison, claim checks, and Client A minutes; `matter-b` includes only Client B's private invoice data).
- **Rule-Only vs Rule + NLI Toggle (Tab 4):** Compare fast deterministic guards against local `cross-encoder/nli-deberta-v3-small` live on any claim, with a **Context prefix** toggle to demonstrate isolated (`77.78%`) vs manifest-prefixed (`100.0%`) NLI behavior.

## Reproducing Results From Scratch

Run from the workspace root (`Applied_AI_Student_Pack(5)/`):

```bash
python vaidh_app/scripts/run_task1.py             # ~5 min CPU first Hindi OCR: PDF pages, dup, OCR CER, NER, chunking
python vaidh_app/scripts/build_task2_index.py     # ~9 min CPU: BM25 + MiniLM index, Q01-Q10, GraphRAG
python vaidh_app/scripts/build_task3_pairs.py     # ~5s: 80 checked pairs + leakage audit
python vaidh_app/scripts/train_task3_reranker.py  # ~1 min: BCE vs RankNet ablation + frozen 20-pool eval
python vaidh_app/scripts/train_task4_meeting.py   # ~1 min: comparison, C01-C09, meeting adapter + minutes
python vaidh_app/scripts/run_task5_bench.py       # ~2.5 min: before/after timing, isolation, failure tests
python vaidh_app/scripts/generate_report_pdf.py   # regenerates TECHNICAL_REPORT.pdf (2 pages)
pytest vaidh_app/tests -v                         # 14 invariant checks
```

To reset the demo completely, delete `vaidh_app/artifacts/` and `vaidh_app/models/`, then run the scripts above in order.

## Summary of Measured Results

- **Task 1:** 244 corpus records / 1,000,000 words split into 7,193 chunks (180 words, 40 overlap, verified Unicode offsets). English synthetic scan OCR (`en-US` WinRT): `0.0%` WS+NFKC CER (`0.627%` exact, negation & numbers intact). Hindi Contract Act p2 native text was flagged as corrupted (`6.6%` leading-matra words, `69` broken conjunct spaces, `20` misplaced short-i matras) and cleanly recovered by EasyOCR (`hi,en`, 2,783 chars). Hindi synthetic scan (`controlled_ocr_hi_scan.pdf` p1, EasyOCR `hi,en`): **`17.264%`** raw WS+NFKC CER (`17.857%` exact) and **`12.052%`** after Devanagari→ASCII digit normalization (`०–९ → 0–9`), preserving all `4/4` `"नहीं"` negations and matching `3/4` numbers (`004`, `4,80,000`, `80,000`). `numbers_preserved` stays honestly `False` because EasyOCR read `0` as `O` in `2O२६`. Hindi duplicate check: `1,844,543 bytes`, SHA-256 `99f550c8...` -> `DUPLICATE_ALIAS`. NER check across 5 pages (39 entities, including Contract Act p31): Precision `1.0000`, Recall `0.9487`, F1 `0.9737` (missed `Act 6 of 1899` and `Government of India`).
- **Task 2:** Full 244-record / 1M-word index. Over Q01-Q10: Sparse Doc R@5 `0.9500` / MRR@5 `0.8083` (Pass `0.7000` / `0.5200`); Dense `1.0000` / `0.9250` (Pass `0.6000` / `0.4583`); Hybrid RRF `1.0000` / `0.8583` (Pass `0.6000` / `0.5000`). GraphRAG (13 public docs, 18 nodes, 26 edges, 4 ambiguous bare-section links) tested on Q01/Q03/Q09 with strict filters: Doc MRR@5 `0.7778 -> 0.7778`, Pass MRR@5 `0.3333 -> 0.3333`.
- **Task 3:** 80 verified leakage-free pairs (60 train / 20 val across 12 / 4 disjoint `train` case families). Ablation changed only the loss (`pointwise_bce` vs `pairwise_ranknet`). On the same 20-candidate Hybrid pool (Q01-Q10): Hybrid Doc R@5 `1.0000` / MRR@5 `0.8583` (Pass `0.6000` / `0.5000`); `pointwise_bce` `0.9500` / `0.8167` (Pass `0.6000` / `0.5500`); validation-selected `pairwise_ranknet` `0.9500` / `0.8333` (Pass `0.6000` / `0.5500`).
- **Task 4:** Dynamic extraction matched `review_example.json` 7/7 (used for checking only). On C01-C09: Rule-only Accuracy `100.0%` (9/9, FAR `0.0%`, supported `3/3`, `2.5 ms`); earlier **Rule + `nli-deberta-v3-small` (isolated sentence)** Accuracy was **`77.78%`** (7/9, FAR `0.0%`, supported `1/3`, `needs review = 2` on `C03`/`C06` because `"It states..."` lacked an antecedent); after adding **manifest-metadata context prefixing** (prepends only the cited PDF's title/filename, never claim text), Rule + NLI improved to **`100.0%`** (9/9, FAR `0.0%`, supported `3/3`, `needs review = 0`, `257.5 ms` warm). Meeting classifier (`all-MiniLM-L6-v2` frozen + `[h_target, h_prev, h_next]` 1152-d residual adapter, `2.33 MiB` checkpoint): `public_eval` macro-F1 rose from `4.33%` to `68.64%` (+64.31 pts, acc `5.64% -> 65.28%`, best dev epoch `21`).
- **Task 5:** Replacing naive per-query BM25 scanning with a precomputed NumPy inverted index cut mean latency across Q01-Q10 from `5010.60 ms` to `2.45 ms` (`2042.1x` speedup, identical `Doc MRR@5 = 0.6167`, RSS `607.67 -> 434.95 MiB`). Hybrid RRF: `20.27 ms` cold -> `0.0065 ms` cached. Client B never sees `A-CEDAR-741` or Client A's meeting/minutes (including in exported PDF briefs).

## Assumptions, Limitations & Disclosures

- **Hindi OCR numeral script:** EasyOCR recovers clean Devanagari prose (and all `"नहीं"` negations on `controlled_ocr_hi_scan.pdf`), but outputs Devanagari digits (`४,८०,०००`, `८०,०००`, `२६`, `००४`) and read `0` as `O` in `2O२६`. Adding Devanagari→ASCII digit normalization (`whitespace_nfkc_digits`) lowered CER from **`17.264%` → `12.052%`** (`3/4` numbers matched), while keeping raw CER and `numbers_preserved=False` visible so real glyph confusion (`O` vs `0`) is never hidden.
- **NER:** Regex rules handle invoice amounts, dates, and reference IDs reliably, but miss older bare-act formats (`Act 6 of 1899`), `Government of India`, unseen person names, and Devanagari numerals.
- **Reranker trade-off:** Both linear rerankers lifted Passage MRR@5 (`0.50 -> 0.55`) and improved Q01, Q02, Q03, and Q09, while slipping on Q10 and pushing Q07's exact target paragraph below 5 other chunks from the same judgment.
- **Meeting domain gap:** On the unseen hand-authored Client A meeting (45 spans), accuracy is `48.89%` (macro-F1 `29.83%`), lower than the `65.28%` / `68.64%` average across `public_eval`, because the other synthetic transcripts follow tighter recurring templates.
- **Libraries & AI help:** Built with Python, PyMuPDF, Windows WinRT OCR, EasyOCR (optional Hindi fallback), NumPy, Pandas, scikit-learn, PyTorch, HuggingFace Transformers, Sentence-Transformers (`all-MiniLM-L6-v2`, `nli-deberta-v3-small`), NetworkX, Streamlit, Plotly, ReportLab, psutil, and pytest, with AI coding assistance for drafting, debugging, and documentation review. No paid APIs or external credentials are required.
