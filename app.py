"""Vaidh — local legal document, search, evidence-review, and meeting-minutes app.
Built for the IIT Kanpur Exploration Lab Applied AI assignment (Tasks 1-5).
"""
from __future__ import annotations

import html
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import config
from src.dependability import (
    MatterScopedCache,
    answer_matter_invoice_query,
    get_allowed_documents_for_matter,
    resolve_versioned_citation,
    simulate_unavailable_model_failure,
    simulate_unreadable_pdf_failure,
)
from src.evidence_review import (
    compare_two_accounts,
    extract_payment_fields_from_pdf,
    verify_claim_against_evidence,
)
from src.graph_rag import expand_with_graph, load_graph
from src.pdf_pipeline import process_pdf_page, sha256_file
from src.report_export import generate_client_brief_pdf
from src.reranker import extract_pair_features, load_reranker, score_with_reranker
from src.search_engine import (
    LegalSearchEngine,
    derive_petition_question,
    generate_extractive_answer,
)

# Page setup & subtle academic legal theme (burgundy + slate)
st.set_page_config(page_title="Vaidh | Legal Research Workbench", layout="wide")

PRIMARY = "#7f1d1d"
ACCENT = "#1e3a5f"
SLATE = "#334155"
MUTED = "#64748b"
BORDER = "#e2e8f0"
BG_SOFT = "#f8fafc"

ENTITY_COLORS = {
    "AMOUNT": ("#fef3c7", "#92400e"),
    "DATE": ("#dbeafe", "#1e40af"),
    "LAW_REF": ("#fee2e2", "#991b1b"),
    "REF_ID": ("#e0e7ff", "#3730a3"),
    "ORG_PARTY": ("#dcfce7", "#166534"),
}

st.markdown(
    f"""
    <style>
      .block-container {{ padding-top: 1.4rem; padding-bottom: 2.2rem; max-width: 1280px; }}
      .vaidh-header {{
        background: linear-gradient(90deg, {PRIMARY} 0%, #5c1414 100%);
        color: #ffffff;
        padding: 1rem 1.35rem;
        border-radius: 10px;
        margin-bottom: 0.9rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.6rem;
      }}
      .vaidh-title {{ font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em; margin: 0; color: #ffffff; }}
      .vaidh-sub {{ font-size: 0.84rem; opacity: 0.9; margin-top: 2px; color: #ffffff; }}
      .vaidh-pill {{
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255,255,255,0.16);
        border: 1px solid rgba(255,255,255,0.34);
        color: #ffffff;
      }}
      .vaidh-pill-warn {{
        background: #fef3c7; color: #92400e; border: 1px solid #fcd34d;
        padding: 0.14rem 0.5rem; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
      }}
      .vaidh-pill-bad {{
        background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;
        padding: 0.14rem 0.5rem; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
      }}
      .vaidh-pill-ok {{
        background: #dcfce7; color: #166534; border: 1px solid #86efac;
        padding: 0.14rem 0.5rem; border-radius: 999px; font-size: 0.74rem; font-weight: 600;
      }}
      /* Theme-aware cards: adapt automatically to Light, Dark & System modes */
      .vaidh-card {{
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
      }}
      .vaidh-cmp-card {{
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-top: 3px solid {PRIMARY};
        border-radius: 8px;
        padding: 0.85rem 1rem;
        height: 100%;
      }}
      .vaidh-cmp-label {{ font-size: 0.75rem; text-transform: uppercase; opacity: 0.75; letter-spacing: 0.04em; font-weight: 600; }}
      .vaidh-cmp-val {{ font-size: 1.05rem; font-weight: 700; color: var(--text-color); margin: 0.25rem 0; }}
      .vaidh-entity-box {{
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        font-family: "Segoe UI", system-ui, sans-serif;
        font-size: 0.9rem;
        line-height: 1.65;
        max-height: 290px;
        overflow-y: auto;
        white-space: pre-wrap;
      }}
      .vaidh-answer-box {{
        background: rgba(21, 128, 61, 0.14);
        color: var(--text-color);
        border: 1px solid rgba(21, 128, 61, 0.35);
        border-left: 4px solid #16a34a;
        border-radius: 6px;
        padding: 0.9rem 1.1rem;
        font-size: 0.94rem;
        line-height: 1.55;
      }}
      div[data-testid="stMetric"] {{
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-radius: 8px;
        padding: 0.65rem 0.85rem;
      }}
      div[data-testid="stMetric"] label,
      div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        color: var(--text-color);
      }}
      div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        font-size: 1.5rem !important;
        line-height: 1.25;
        white-space: normal;
        overflow-wrap: anywhere;
      }}
      button[data-baseweb="tab"] {{ font-weight: 600; font-size: 0.9rem; }}
    </style>
    """,
    unsafe_allow_html=True,
)


def load_json(path: Path) -> Dict[str, Any] | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def render_highlighted_text(text: str, entities: List[Dict[str, Any]]) -> str:
    """Render source text with inline color-coded entity highlights."""
    if not entities:
        return f"<div class='vaidh-entity-box'>{html.escape(text)}</div>"
    parts = []
    cursor = 0
    for ent in sorted(entities, key=lambda e: e["offset_start"]):
        s, e = ent["offset_start"], ent["offset_end"]
        if s < cursor or e > len(text):
            continue
        parts.append(html.escape(text[cursor:s]))
        bg, fg = ENTITY_COLORS.get(ent["label"], ("#e2e8f0", "#1e293b"))
        span_txt = html.escape(text[s:e])
        parts.append(
            f"<span title='{ent['label']} [{s}:{e}]' style='background:{bg};color:{fg};"
            f"padding:1px 5px;border-radius:4px;font-weight:600;border:1px solid {fg}33;'>"
            f"{span_txt} <sup style='font-size:0.65em;opacity:0.8;'>{ent['label']}</sup></span>"
        )
        cursor = e
    parts.append(html.escape(text[cursor:]))
    return f"<div class='vaidh-entity-box'>{''.join(parts)}</div>"


def make_graph_figure(graph_payload: Dict[str, Any]) -> go.Figure:
    """Build a crisp interactive Plotly diagram of the 13-record legal subgraph."""
    g = nx.Graph()
    node_meta = {}
    for n in graph_payload["nodes"]:
        g.add_node(n["id"])
        node_meta[n["id"]] = n
    for e in graph_payload["edges"]:
        g.add_edge(e["source"], e["target"], relation=e["relation"], ambiguous=e.get("ambiguous", False))

    pos = nx.spring_layout(g, seed=42, k=1.25, iterations=80)

    # Solid (explicit) vs dashed (ambiguous) edge traces
    traces = []
    for is_amb, dash, color, label in [
        (False, "solid", "#94a3b8", "Explicit link"),
        (True, "dash", "#d97706", "Ambiguous bare-section link"),
    ]:
        ex, ey = [], []
        for e in graph_payload["edges"]:
            if bool(e.get("ambiguous", False)) != is_amb:
                continue
            x0, y0 = pos[e["source"]]
            x1, y1 = pos[e["target"]]
            ex += [x0, x1, None]
            ey += [y0, y1, None]
        if ex:
            traces.append(go.Scatter(
                x=ex, y=ey, mode="lines",
                line=dict(width=1.4, color=color, dash=dash),
                hoverinfo="none", name=label,
            ))

    type_style = {
        "judgment": ("#1e3a5f", "Judgment", 17),
        "statutory_extract": (PRIMARY, "Statutory Extract", 21),
        "statute_section": ("#b45309", "Act Section", 14),
    }
    for ntype, (color, label, size) in type_style.items():
        nx_vals, ny_vals, texts, hovers = [], [], [], []
        for nid, meta in node_meta.items():
            if meta.get("node_type") != ntype:
                continue
            x, y = pos[nid]
            nx_vals.append(x)
            ny_vals.append(y)
            short = meta.get("label") or meta.get("title") or nid
            if len(short) > 22:
                short = short[:20] + "…"
            texts.append(short if ntype != "judgment" else nid[:9])
            hovers.append(
                f"<b>{meta.get('label') or meta.get('title') or nid}</b><br>"
                f"ID: {nid}<br>Type: {ntype}<br>"
                f"Date: {meta.get('decision_date') or 'missing'} | Court: {meta.get('court') or 'missing'}"
            )
        if nx_vals:
            traces.append(go.Scatter(
                x=nx_vals, y=ny_vals, mode="markers+text",
                marker=dict(size=size, color=color, line=dict(width=1.5, color="rgba(255,255,255,0.8)")),
                text=texts, textposition="top center", textfont=dict(size=9),
                hovertext=hovers, hoverinfo="text", name=label,
            ))

    fig = go.Figure(data=traces)
    fig.update_layout(
        height=390,
        margin=dict(l=10, r=10, t=28, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


@st.cache_resource
def get_search_engine() -> LegalSearchEngine:
    eng = LegalSearchEngine()
    eng.load_index()
    return eng


@st.cache_resource
def get_corpus_docs_map() -> Dict[str, Dict[str, Any]]:
    mp = {}
    with open(config.CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            mp[d["document_id"]] = d
    return mp


@st.cache_resource
def get_chunks_by_doc() -> Dict[str, List[Dict[str, Any]]]:
    mp = defaultdict(list)
    with open(config.INDEX_DIR / "corpus_chunks.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            mp[c["document_id"]].append(c)
    return mp


@st.cache_resource
def get_app_cache() -> MatterScopedCache:
    return MatterScopedCache(max_size=128)


# Sidebar: active client folder & response revision (scopes every tab)
st.sidebar.markdown("<h2 style='margin-bottom:0.1rem;border-left:4px solid #991b1b;padding-left:0.55rem;'>Vaidh</h2>", unsafe_allow_html=True)
st.sidebar.caption("IIT Kanpur · Exploration Lab · Applied AI")
st.sidebar.divider()

active_matter = st.sidebar.selectbox(
    "Client Folder (Matter)",
    options=config.MATTER_IDS,
    format_func=lambda m: config.MATTER_LABELS[m],
)

if active_matter == "matter-a":
    active_resp_version = st.sidebar.radio(
        "Client A Reply Version",
        options=["v1", "v2"],
        index=0,
        format_func=lambda v: "response_v1.pdf (original)" if v == "v1" else "response_v2.pdf (corrected)",
    )
else:
    active_resp_version = "v1"
    st.sidebar.info("Client B scope active. Client A files, meetings, minutes, and cached outputs are blocked.")

st.sidebar.divider()
st.sidebar.markdown("**Shared corpus:** 244 records / 1,000,000 words")
st.sidebar.caption("OCR scans, client PDFs, and meeting transcripts are synthetic assessment files.")

app_cache = get_app_cache()
st.sidebar.caption(
    f"Matter-scoped cache: {app_cache.stats()['entries']} entries "
    f"(hits {app_cache.stats()['hits']}, misses {app_cache.stats()['misses']})"
)

# Top banner showing the active client folder and reply version
ver_badge = f"Reply: {active_resp_version}" if active_matter == "matter-a" else "Reply: v1"
st.markdown(
    f"""
    <div class="vaidh-header">
      <div>
        <div class="vaidh-title">Vaidh — Legal Research &amp; Evidence Workbench</div>
        <div class="vaidh-sub">Local CPU pipeline · Shared 1M-word library · Source-linked answers &amp; strict client isolation</div>
      </div>
      <div>
        <span class="vaidh-pill">Active: {html.escape(active_matter)}</span>
        <span class="vaidh-pill">{html.escape(ver_badge)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "1. Documents & OCR",
    "2. Search & GraphRAG",
    "3. Reranker & Ablation",
    "4. Evidence & Minutes",
    "5. Dependability & Timing",
])


# Tab 1: PDF extraction, OCR, duplicate check, NER, corpus prep
with tabs[0]:
    st.subheader("Task 1: Document Processing & Corpus Preparation")
    t1 = load_json(config.ARTIFACTS_DIR / "task1_results.json")
    if not t1:
        st.warning("Run `python vaidh_app/scripts/run_task1.py` first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Corpus Records", t1["chunk_stats"]["source_records"])
        c2.metric("Corpus Words", f"{t1['chunk_stats']['source_words']:,}")
        c3.metric("Indexed Chunks", f"{t1['chunk_stats']['total_chunks']:,}")
        c4.metric("Checked NER F1", f"{t1['ner_evaluation']['f1']*100:.1f}%")

        st.markdown("#### Inspect Processed PDF Pages")
        all_docs = list(t1["public_pdf_pages"]) + [
            d for d in t1["client_pdfs"] if d.get("matter_id") == active_matter
        ]
        labels = [f"[{d['scope']}] {d['rel_path']} (p{d['page']}, {d['version_id']})" for d in all_docs]
        sel_idx = st.selectbox("Choose a page", range(len(all_docs)), format_func=lambda i: labels[i])
        doc = all_docs[sel_idx]

        if doc["document_id"] == "matter-a-response" and active_matter == "matter-a":
            cite_info = resolve_versioned_citation("matter-a-response", doc["version_id"], active_resp_version)
            if cite_info["is_superseded"]:
                st.warning(cite_info["banner"])
            else:
                st.info(cite_info["banner"])

        col_img, col_txt = st.columns([1, 1.35])
        with col_img:
            st.caption(f"Physical page {doc['page']} of {doc['total_pages']}")
            img_p = doc.get("rendered_image_path")
            if img_p:
                cand_img = Path(img_p) if Path(img_p).is_absolute() else (config.BASE_DIR / img_p)
                if cand_img.exists():
                    st.image(str(cand_img), use_container_width=True)
                else:
                    st.info(f"Preview image missing: `{img_p}`")
            else:
                st.info("No rendered preview saved for this page.")

        with col_txt:
            st.markdown(f"**Method:** `{doc['method_used']}` | **SHA-256:** `{doc['file_sha256'][:16]}...` | **Negation cues:** `{doc['negation_count']}`")
            corr = doc["native_corruption_check"]
            if corr["corrupted"]:
                st.error(f"Native text flagged: {corr['reasons']}")
            else:
                st.success(f"Native text clean (NFKC ligatures fixed: {corr.get('ligature_count', 0)})")
            if doc.get("ocr_info") and doc["ocr_info"].get("error"):
                st.warning(doc["ocr_info"]["error"])

            # Color-coded entity legend
            legend_html = " ".join(
                f"<span style='background:{bg};color:{fg};padding:1px 6px;border-radius:4px;font-size:0.75rem;font-weight:600;'>{lbl}</span>"
                for lbl, (bg, fg) in ENTITY_COLORS.items()
            )
            st.markdown(f"**Extracted Text (inline entity highlights):** {legend_html}", unsafe_allow_html=True)
            st.markdown(render_highlighted_text(doc["normalized_text"], doc["entities"]), unsafe_allow_html=True)

            if doc["entities"]:
                with st.expander(f"Entity table & source snippet inspector ({len(doc['entities'])} found)"):
                    ent_df = pd.DataFrame(doc["entities"])[["label", "text", "offset_start", "offset_end", "page"]]
                    st.dataframe(ent_df, use_container_width=True, hide_index=True)
                    ent_sel = st.selectbox(
                        "Show source snippet for entity",
                        range(len(doc["entities"])),
                        format_func=lambda i: f"{doc['entities'][i]['label']}: {doc['entities'][i]['text']}",
                        key="t1_ent_sel",
                    )
                    ent = doc["entities"][ent_sel]
                    s0 = max(0, ent["offset_start"] - 70)
                    s1 = min(len(doc["normalized_text"]), ent["offset_end"] + 70)
                    st.code(
                        f"[{doc['document_id']} {doc['version_id']} p{ent['page']} "
                        f"offsets {ent['offset_start']}:{ent['offset_end']}]\n"
                        f"...{doc['normalized_text'][s0:s1]}..."
                    )
            else:
                st.caption("No entities extracted from this page.")

        dcol1, dcol2 = st.columns([1.2, 1])
        with dcol1:
            st.markdown("#### OCR CER Evaluation")
            ocr_rows = []
            for row in t1["ocr_evaluation"]:
                ws = row["whitespace_nfkc"]
                dg = row.get("whitespace_nfkc_digits")
                ex = row["exact"]
                ocr_rows.append({
                    "Doc": row["document_id"],
                    "Lang": row["language"],
                    "Method": row["method_used"],
                    "WS CER%": ws["cer_pct"],
                    "Digit CER%": dg["cer_pct"] if dg else ws["cer_pct"],
                    "Exact CER%": ex["cer_pct"],
                    "Neg": ws["negation_preserved"],
                    "Num": ws["numbers_preserved"],
                })
            st.dataframe(pd.DataFrame(ocr_rows), use_container_width=True, hide_index=True)
            st.caption("WinRT OCR runs first, falling back to EasyOCR (e.g., Hindi Devanagari). 'Digit CER%' maps ०–९→0–9; Hindi 'Num' stays False honestly because EasyOCR misread '0' as 'O' in 2O२६.")

        with dcol2:
            st.markdown("#### Duplicate Check (SHA-256)")
            dup = t1["duplicate_check"]
            st.markdown(
                f"""<div class="vaidh-card">
                <span class="vaidh-pill-warn">{dup['decision']}</span>
                <div style="margin-top:0.4rem;font-size:0.86rem;">
                <b>File A:</b> <code>{html.escape(dup['file_a'])}</code><br>
                <b>File B:</b> <code>{html.escape(dup['file_b'])}</code><br>
                <b>Bytes:</b> {dup['size_a_bytes']:,} vs {dup['size_b_bytes']:,}<br>
                <b>SHA-256:</b> <code>{dup['sha256_a'][:20]}...</code>
                </div></div>""",
                unsafe_allow_html=True,
            )

        ne = t1["ner_evaluation"]
        st.markdown(
            f"**NER check ({ne['sample_documents']} pages, {ne['total_gold_entities']} expected entities):** "
            f"Precision `{ne['precision']*100:.1f}%` | Recall `{ne['recall']*100:.1f}%` | F1 `{ne['f1']*100:.1f}%` "
            f"(TP={ne['tp']}, FP={ne['fp']}, FN={ne['fn']})."
        )
        if ne["errors"]:
            with st.expander("View NER misses (FP / FN)"):
                st.json(ne["errors"])

        st.divider()
        st.markdown("#### Test Your Own PDF (Live Upload)")
        up_c1, up_c2, up_c3 = st.columns([2, 0.8, 0.8])
        uploaded_pdf = up_c1.file_uploader("Upload any PDF to inspect live", type=["pdf"], key="live_pdf_upload")
        up_page = up_c2.number_input("Page (1-based)", min_value=1, value=1, step=1)
        up_lang = up_c3.selectbox("Language", ["en", "hi"], key="live_pdf_lang")
        if uploaded_pdf is not None:
            import tempfile
            tmp_pdf = Path(tempfile.gettempdir()) / f"vaidh_upload_{uploaded_pdf.name}"
            try:
                tmp_pdf.write_bytes(uploaded_pdf.getvalue())
                up_sha = sha256_file(tmp_pdf)
                known_by_sha = {d["file_sha256"]: d["rel_path"] for d in t1["public_pdf_pages"] + t1["client_pdfs"]}
                if up_sha in known_by_sha:
                    st.warning(f"Duplicate detected (exact SHA-256 `{up_sha[:16]}...` matches `{known_by_sha[up_sha]}`). Tagged as `DUPLICATE_ALIAS`.")
                else:
                    st.info(f"New file content (SHA-256 `{up_sha[:16]}...`, {len(uploaded_pdf.getvalue()):,} bytes).")
                live_res = process_pdf_page(
                    pdf_path=tmp_pdf, page_1based=int(up_page), language=up_lang,
                    document_id=tmp_pdf.stem, scope=active_matter, matter_id=active_matter,
                    version_id="upload", save_image=False,
                )
                st.caption(f"Method: `{live_res['method_used']}` | Corrupted native: `{live_res['native_corruption_check']['corrupted']}` | Entities: `{len(live_res['entities'])}` | Negations: `{live_res['negation_count']}`")
                if live_res.get("ocr_info") and live_res["ocr_info"].get("error"):
                    st.warning(live_res["ocr_info"]["error"])
                st.markdown(render_highlighted_text(live_res["normalized_text"], live_res["entities"]), unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Could not process uploaded PDF ({type(e).__name__}): {e}")
            finally:
                try:
                    tmp_pdf.unlink()
                except OSError:
                    pass


# Tab 2: Full-corpus search (Sparse/Dense/Hybrid) + GraphRAG
with tabs[1]:
    st.subheader("Task 2: Legal Search & GraphRAG")
    t2 = load_json(config.ARTIFACTS_DIR / "task2_results.json")
    if not t2:
        st.warning("Run `python vaidh_app/scripts/build_task2_index.py` first.")
    else:
        cov = t2["coverage"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Indexed Records", cov["source_records"])
        k2.metric("Indexed Words", f"{cov['source_words']:,}")
        k3.metric("Dense Encoder", "all-MiniLM-L6-v2")
        k4.metric("Graph Records", t2["graph_summary"]["selected_record_count"])

        st.markdown("#### Search the Shared Public Library")
        q_mode = st.radio(
            "Query input",
            ["Type a question", "Derive from Client A petition (Q10)"],
            horizontal=True,
        )
        if q_mode.startswith("Derive"):
            if active_matter != "matter-a":
                st.error("Client A's petition is private to `matter-a`. Switch client folder in the sidebar.")
                query_text = ""
            else:
                q10 = derive_petition_question()
                st.info(f"Derived from `{q10['source_file']}`: {q10['derived_question']}")
                query_text = q10["derived_question"]
        else:
            query_text = st.text_input(
                "Legal research question",
                value="What limit does Section 74 place on compensation for a contractual penalty?",
            )

        f1, f2, f3, f4, f5 = st.columns(5)
        method = f1.selectbox("Method", ["hybrid", "sparse", "dense"])
        use_graph = f2.checkbox("GraphRAG on", value=True)
        use_reranker = f3.checkbox("Use Task 3 reranker", value=False)
        doc_type_filter = f4.selectbox("Document type", ["All (null)", "judgment", "statutory_extract"])
        date_to_filter = f5.selectbox("Date up to", ["None (null)", "2005-12-31", "2000-12-31", "2015-12-31"])
        st.caption("Keep GraphRAG fixed when comparing Hybrid vs Hybrid + reranker.")

        court_filter = None
        eff_type = None if doc_type_filter.startswith("All") else doc_type_filter
        eff_date = None if date_to_filter.startswith("None") else date_to_filter

        if st.button("Search", type="primary") and query_text.strip():
            engine = get_search_engine()
            docs_map = get_corpus_docs_map()
            chunks_by_doc = get_chunks_by_doc()
            cfg_tag = f"{method}|g={use_graph}|r={use_reranker}|t={eff_type}|d={eff_date}"
            cached_out = app_cache.get("shared", "corpus_v1", query_text, cfg_tag)

            if cached_out is not None:
                hits, meta, ans, g_trace = cached_out
                st.caption("Served from cache.")
            else:
                hits, meta = engine.search(
                    query=query_text,
                    method=method,
                    top_k=config.HYBRID_POOL_SIZE,
                    court=court_filter,
                    decision_date_to=eff_date,
                    document_type=eff_type,
                )
                if use_reranker and (config.ARTIFACTS_DIR / "task3_results.json").exists():
                    t3_meta = load_json(config.ARTIFACTS_DIR / "task3_results.json")
                    pref_name = t3_meta["validation_selected_model"]
                    ckpt = config.MODELS_DIR / f"reranker_{pref_name}.json"
                    if ckpt.exists() and hits:
                        rm = load_reranker(ckpt)
                        q_emb = engine.encode_query(query_text)
                        p_embs = engine._get_embed_model().encode(
                            [h["text"] for h in hits],
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                            show_progress_bar=False,
                        )
                        X_p = np.vstack([
                            extract_pair_features(
                                query_text,
                                h["text"],
                                q_emb,
                                p_embs[i],
                                bm25_score=float(h["score"]) if method == "sparse" else float(h.get("bm25_score", 0.0)),
                            )
                            for i, h in enumerate(hits)
                        ])
                        r_scores = score_with_reranker(rm, X_p)
                        order = np.argsort(-r_scores)
                        hits = [
                            {
                                **hits[int(i)],
                                "rank": r_i + 1,
                                "hybrid_rank": hits[int(i)]["rank"],
                                "reranker_score": round(float(r_scores[int(i)]), 4),
                                "reranker_model": pref_name,
                            }
                            for r_i, i in enumerate(order)
                        ]
                g_trace = None
                if use_graph and (config.ARTIFACTS_DIR / "task2_graph.json").exists():
                    g, _ = load_graph(config.ARTIFACTS_DIR / "task2_graph.json")
                    hits, g_trace = expand_with_graph(
                        query=query_text,
                        base_hits=hits,
                        graph=g,
                        chunks_by_doc=chunks_by_doc,
                        docs_by_id=docs_map,
                        court=court_filter,
                        decision_date_to=eff_date,
                        document_type=eff_type,
                        max_added=2,
                        top_k=5,
                    )
                ans = generate_extractive_answer(query_text, hits[:5])
                app_cache.put("shared", "corpus_v1", query_text, cfg_tag, (hits, meta, ans, g_trace))

            st.caption(
                f"Time: `{meta['elapsed_ms']} ms` | Eligible chunks: `{meta['eligible_chunks']:,}` | "
                f"Excluded: `{meta['excluded_reasons']}`"
            )

            st.markdown("#### Cited Answer (3-5 source sentences)")
            if ans["sufficient_evidence"]:
                st.markdown(f"<div class='vaidh-answer-box'>{html.escape(ans['answer_text'])}</div>", unsafe_allow_html=True)
                if ans["limiting_evidence_included"]:
                    st.caption("Includes limiting or qualifying phrasing from the retrieved text.")
            else:
                st.warning(ans["answer_text"])

            st.markdown("#### Top 5 Passages")
            for h in hits[:5]:
                src_tag = "GRAPH" if h.get("source_via") == "graph_rag" else h.get("method", method).upper()
                rr_info = f" | rerank={h['reranker_score']}" if "reranker_score" in h else ""
                pg_info = f" | PDF p{h['pdf_page']}" if h.get("pdf_page") else " | text only"
                header = (
                    f"#{h['rank']} [{src_tag}] {h.get('title') or h['document_id']} "
                    f"({h['document_id']}, {h.get('decision_date') or 'no date'}){pg_info}{rr_info}"
                )
                with st.expander(header):
                    st.write(h["text"])
                    st.caption(
                        f"Chunk `{h['chunk_id']}` | offsets `{h['offset_start']}:{h['offset_end']}` | "
                        f"score `{h['score']:.5f}`"
                    )
                    if h.get("graph_path"):
                        st.info(f"**Path:** `{h['graph_path']}`\n\n**Link evidence:** {h['graph_link_evidence']}")

            if g_trace:
                with st.expander("Graph path log (including blocked attempts)"):
                    st.json(g_trace)

        st.divider()
        ch1, ch2 = st.columns([1.05, 1.15])
        with ch1:
            st.markdown("#### 10-Query Retrieval Comparison")
            s2 = t2["summary_table"]
            fig_t2 = go.Figure()
            metrics_keys = [
                ("doc_recall_at_5", "Doc R@5"),
                ("doc_mrr_at_5", "Doc MRR@5"),
                ("passage_recall_at_5", "Pass R@5"),
                ("passage_mrr_at_5", "Pass MRR@5"),
            ]
            for m, color in [("sparse", "#64748b"), ("dense", ACCENT), ("hybrid", PRIMARY)]:
                fig_t2.add_trace(go.Bar(
                    name=m.upper(),
                    x=[lbl for _, lbl in metrics_keys],
                    y=[s2[m][k] for k, _ in metrics_keys],
                    marker_color=color,
                    text=[f"{s2[m][k]:.2f}" for k, _ in metrics_keys],
                    textposition="outside",
                ))
            fig_t2.update_layout(
                barmode="group", yaxis=dict(range=[0, 1.15]), height=320,
                margin=dict(l=10, r=10, t=30, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_t2, use_container_width=True)
            s2_display = pd.DataFrame(s2).T.rename(columns={
                "doc_recall_at_5": "Doc R@5",
                "doc_mrr_at_5": "Doc MRR@5",
                "passage_recall_at_5": "Pass R@5",
                "passage_mrr_at_5": "Pass MRR@5",
            })
            st.dataframe(s2_display, use_container_width=True)

        with ch2:
            st.markdown("#### GraphRAG Reusable Subgraph (13 Public Docs)")
            g_payload = load_json(config.ARTIFACTS_DIR / "task2_graph.json")
            if g_payload:
                st.plotly_chart(make_graph_figure(g_payload), use_container_width=True)
            st.caption("Hover nodes to inspect metadata. Dashed orange edges mark bare-section mentions flagged as ambiguous.")

        st.markdown("#### Graph OFF vs ON (Q01, Q03, Q09)")
        g_rows = [
            {
                "Query": ge["query_id"],
                "OFF Doc MRR@5": ge["graph_off_metrics"]["doc_mrr_at_k"],
                "ON Doc MRR@5": ge["graph_on_metrics"]["doc_mrr_at_k"],
                "OFF Pass MRR@5": ge["graph_off_metrics"]["passage_mrr_at_k"],
                "ON Pass MRR@5": ge["graph_on_metrics"]["passage_mrr_at_k"],
                "Injected": len(ge["graph_trace"]["injected_passages"]),
                "Blocked by filter": len(ge["graph_trace"]["skipped_by_filter"]),
            }
            for ge in t2["graph_eval_3_cases"]
        ]
        st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)

        sel_g = st.selectbox("Compare Graph OFF vs ON answer", [g["query_id"] for g in t2["graph_eval_3_cases"]])
        ge = next(g for g in t2["graph_eval_3_cases"] if g["query_id"] == sel_g)
        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown("**Graph OFF**")
            st.write(ge["graph_off_answer"]["answer_text"])
        with gc2:
            st.markdown("**Graph ON**")
            st.write(ge["graph_on_answer"]["answer_text"])
        with st.expander(f"Examined paths for {sel_g}"):
            st.json(ge["graph_trace"]["examined_paths"])


# Tab 3: Task 3 reranker & ablation
with tabs[2]:
    st.subheader("Task 3: Passage Reranker & Ablation")
    t3 = load_json(config.ARTIFACTS_DIR / "task3_results.json")
    audit = load_json(config.ARTIFACTS_DIR / "task3_pair_audit.json")
    if not t3 or not audit:
        st.warning("Run `build_task3_pairs.py` and `train_task3_reranker.py` first.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Checked Pairs", audit["total_rows"])
        c2.metric("Train / Val Families", f"{len(audit['train_case_families'])} / {len(audit['val_case_families'])}")
        c3.metric("Leakage Violations", len(audit["violations"]))
        c4.metric("Selected on Val", t3["validation_selected_model"])

        st.markdown(f"**One changed setting:** {t3['ablation_single_change']}")
        st.caption(f"Reference: {t3['method_reference']}")

        p1, p2 = st.columns([1.1, 1])
        with p1:
            st.markdown("#### Same 20-Candidate Hybrid Pool (Q01-Q10)")
            s3 = t3["public_eval_summary"]
            fig_t3 = go.Figure()
            for m, color in [("hybrid", "#64748b"), ("pointwise_bce", ACCENT), ("pairwise_ranknet", PRIMARY)]:
                fig_t3.add_trace(go.Bar(
                    name=m,
                    x=["Doc R@5", "Doc MRR@5", "Pass R@5", "Pass MRR@5"],
                    y=[s3[m]["doc_recall_at_5"], s3[m]["doc_mrr_at_5"], s3[m]["passage_recall_at_5"], s3[m]["passage_mrr_at_5"]],
                    marker_color=color,
                    text=[f"{s3[m][k]:.3f}" for k in ("doc_recall_at_5", "doc_mrr_at_5", "passage_recall_at_5", "passage_mrr_at_5")],
                    textposition="outside",
                ))
            fig_t3.update_layout(
                barmode="group", yaxis=dict(range=[0, 1.18]), height=310,
                margin=dict(l=10, r=10, t=28, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_t3, use_container_width=True)

        with p2:
            st.markdown("#### Learned Feature Weights (Frozen)")
            w_df = pd.DataFrame({k: v["weights"] for k, v in t3["frozen_model_weights"].items()})
            fig_w = go.Figure()
            fig_w.add_trace(go.Bar(
                name="pointwise_bce", y=w_df.index, x=w_df["pointwise_bce"],
                orientation="h", marker_color=ACCENT,
            ))
            fig_w.add_trace(go.Bar(
                name="pairwise_ranknet", y=w_df.index, x=w_df["pairwise_ranknet"],
                orientation="h", marker_color=PRIMARY,
            ))
            fig_w.update_layout(
                barmode="group", height=310,
                margin=dict(l=10, r=10, t=28, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_w, use_container_width=True)

        st.markdown("#### Per-Query Orders")
        q_sel = st.selectbox("Query", [r["query_id"] for r in t3["public_eval_per_query"]["hybrid"]])
        hyb_row = next(r for r in t3["public_eval_per_query"]["hybrid"] if r["query_id"] == q_sel)
        bce_row = next(r for r in t3["public_eval_per_query"]["pointwise_bce"] if r["query_id"] == q_sel)
        rn_row = next(r for r in t3["public_eval_per_query"]["pairwise_ranknet"] if r["query_id"] == q_sel)
        st.dataframe(pd.DataFrame([
            {"Method": "Hybrid", "Doc R@5": hyb_row["metrics"]["doc_recall_at_k"], "Doc MRR@5": hyb_row["metrics"]["doc_mrr_at_k"], "Pass R@5": hyb_row["metrics"]["passage_recall_at_k"], "Pass MRR@5": hyb_row["metrics"]["passage_mrr_at_k"], "Top-5 Docs": ", ".join(hyb_row["top5_docs"])},
            {"Method": "Hybrid + pointwise_bce", "Doc R@5": bce_row["metrics"]["doc_recall_at_k"], "Doc MRR@5": bce_row["metrics"]["doc_mrr_at_k"], "Pass R@5": bce_row["metrics"]["passage_recall_at_k"], "Pass MRR@5": bce_row["metrics"]["passage_mrr_at_k"], "Top-5 Docs": ", ".join(bce_row["top5_docs"])},
            {"Method": "Hybrid + pairwise_ranknet", "Doc R@5": rn_row["metrics"]["doc_recall_at_k"], "Doc MRR@5": rn_row["metrics"]["doc_mrr_at_k"], "Pass R@5": rn_row["metrics"]["passage_recall_at_k"], "Pass MRR@5": rn_row["metrics"]["passage_mrr_at_k"], "Top-5 Docs": ", ".join(rn_row["top5_docs"])},
        ]), use_container_width=True, hide_index=True)

        with st.expander("Validation sweep logs (used before public eval)"):
            st.json(t3["validation_logs"])
        with st.expander("First 20 checked training pairs"):
            sample_pairs = []
            with open(config.ARTIFACTS_DIR / "task3_checked_pairs.jsonl", "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= 20:
                        break
                    sample_pairs.append(json.loads(line))
            st.dataframe(
                pd.DataFrame(sample_pairs)[["row_num", "question_id", "split_role", "document_id", "label", "negative_type", "reason"]],
                use_container_width=True,
                hide_index=True,
            )


# Tab 4: Task 4 evidence review, claims & Client A meeting minutes
with tabs[3]:
    st.subheader("Task 4: Client Evidence Review & Meeting Minutes")
    t4 = load_json(config.ARTIFACTS_DIR / "task4_results.json")

    if active_matter == "matter-b":
        st.markdown("#### Client B Private Invoice Summary")
        b_ans = answer_matter_invoice_query("matter-b")
        st.info(b_ans["summary"])
        st.warning("Client A files, private reference IDs, `client_a_meeting.txt`, predicted roles, and generated minutes are blocked under Client B.")
        b_pdf_bytes = generate_client_brief_pdf("matter-b", "v1")
        st.download_button(
            "Download Client B Brief (PDF)",
            data=b_pdf_bytes,
            file_name="vaidh_brief_matter_b.pdf",
            mime="application/pdf",
        )
    else:
        pet_p = config.PACK_ROOT / "data/matters/matter-a/petition.pdf"
        resp_v1_p = config.PACK_ROOT / "data/matters/matter-a/response_v1.pdf"
        resp_v2_p = config.PACK_ROOT / "data/matters/matter-a/response_v2.pdf"
        resp_p = resp_v2_p if active_resp_version == "v2" else resp_v1_p

        pet = extract_payment_fields_from_pdf(pet_p, "matter-a-petition", "v1", "petitioner")
        resp = extract_payment_fields_from_pdf(resp_p, "matter-a-response", active_resp_version, "respondent")
        cmp = compare_two_accounts(pet, resp)

        hdr_c1, hdr_c2 = st.columns([3, 1.15])
        hdr_c1.markdown(f"#### Dynamic Payment Comparison: Petition (v1) vs Response ({active_resp_version})")
        claim_list_for_pdf = t4["part1_evidence_review"]["claim_checks_evaluation"]["results"] if t4 else None
        a_pdf_bytes = generate_client_brief_pdf("matter-a", active_resp_version, claim_results=claim_list_for_pdf)
        hdr_c2.download_button(
            f"Download Brief (PDF, {active_resp_version})",
            data=a_pdf_bytes,
            file_name=f"vaidh_brief_matter_a_{active_resp_version}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        if active_resp_version == "v2":
            st.warning(resolve_versioned_citation("matter-a-response", "v1", "v2")["banner"])

        # Crisp side-by-side cards for all 3 required fields
        card_cols = st.columns(3)
        for col, r in zip(card_cols, cmp["rows"]):
            badge_cls = "vaidh-pill-bad" if "conflict" in r["comparison"] else "vaidh-pill-warn"
            label_human = r["field"].replace("_", " ").title()
            with col:
                st.markdown(
                    f"""<div class="vaidh-cmp-card">
                    <div class="vaidh-cmp-label">{html.escape(label_human)}</div>
                    <div style="margin:0.35rem 0;font-size:0.86rem;">
                      <b>Petition (v1):</b> <span class="vaidh-cmp-val" style="font-size:0.95rem;">{html.escape(str(r['petition_value']))}</span><br>
                      <b>Response ({html.escape(active_resp_version)}):</b> <span class="vaidh-cmp-val" style="font-size:0.95rem;">{html.escape(str(r['response_value']))}</span>
                    </div>
                    <span class="{badge_cls}">{html.escape(r['comparison'].replace('_', ' '))}</span>
                    </div>""",
                    unsafe_allow_html=True,
                )
        st.caption(cmp["note"])

        ev_field = st.selectbox("Open exact source sentence for field", ["amount_paid", "payment_status", "payment_date"])
        ev_row = next(r for r in cmp["rows"] if r["field"] == ev_field)
        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown("**Petition evidence (party assertion)**")
            st.json(ev_row["petition_evidence"])
        with ec2:
            st.markdown(f"**Response ({active_resp_version}) evidence (party assertion)**")
            st.json(ev_row["response_evidence"])

        # Live Claim Check — pulls evidence text DYNAMICALLY from the real PDFs!
        st.markdown("#### Live Claim Check")
        lc1, lc2, lc3, lc4 = st.columns([1.9, 1.05, 0.58, 0.67])
        custom_claim = lc1.text_input("Claim to check", value="The reply says that INR 480,000 was paid on 28 March 2026.")
        cite_choice = lc2.selectbox(
            "Cited source file",
            ["matter-a/response_v1.pdf", "matter-a/response_v2.pdf", "matter-a/petition.pdf (receipt date)", "matter-b/private_note.pdf (wrong client)"],
        )
        live_use_nli = lc3.checkbox("Add NLI", value=False, help="Also runs local cross-encoder/nli-deberta-v3-small.")
        live_nli_prefix = lc4.checkbox("Context prefix", value=True, disabled=not live_use_nli, help="Prepends cited PDF's own manifest title/filename (never claim text) to resolve pronouns like 'It states...'.")
        if st.button("Check claim", type="primary"):
            if cite_choice == "matter-a/response_v1.pdf":
                r1_dyn = extract_payment_fields_from_pdf(resp_v1_p, "matter-a-response", "v1", "respondent")
                ev_obj = r1_dyn["payment_date"]["evidence"]
            elif cite_choice == "matter-a/response_v2.pdf":
                r2_dyn = extract_payment_fields_from_pdf(resp_v2_p, "matter-a-response", "v2", "respondent")
                ev_obj = r2_dyn["payment_date"]["evidence"]
            elif cite_choice.startswith("matter-a/petition"):
                ev_obj = pet["payment_date"]["evidence"]
            else:
                ev_obj = {"document_id": "matter-b-note", "version_id": "v1", "exact_text": ""}
            verdict = verify_claim_against_evidence(
                custom_claim, active_matter, ev_obj,
                use_nli=live_use_nli,
                use_nli_context_prefix=live_nli_prefix,
            )
            pill = "vaidh-pill-ok" if verdict["decision"] == "supported" else ("vaidh-pill-warn" if verdict["decision"] == "needs review" else "vaidh-pill-bad")
            st.markdown(
                f"<div class='vaidh-card'><span class='{pill}'>{verdict['decision'].upper()}</span> "
                f"<span style='margin-left:0.5rem;font-size:0.9rem;'>{html.escape(verdict['reason'])}</span></div>",
                unsafe_allow_html=True,
            )

        nli_cmp = load_json(config.ARTIFACTS_DIR / "task4_nli_comparison.json")
        if nli_cmp:
            with st.expander("Measured comparison: Rule-only vs Rule + NLI ablation (C01-C09)"):
                ro, rn = nli_cmp["rule_only"], nli_cmp["rule_plus_nli"]
                cmp_rows = [
                    {"Checker": "Rule guards only", "Accuracy (%)": ro["accuracy_pct"], "Correct": f"{ro['correct_count']}/9", "FAR (%)": ro["false_acceptance_rate_pct"], "Supported": ro["supported_accepted"], "Needs Review": ro["decision_counts"].get("needs review", 0), "Time (ms)": ro["elapsed_ms"]},
                    {"Checker": "Rule + NLI (isolated)", "Accuracy (%)": rn["accuracy_pct"], "Correct": f"{rn['correct_count']}/9", "FAR (%)": rn["false_acceptance_rate_pct"], "Supported": rn["supported_accepted"], "Needs Review": rn["decision_counts"].get("needs review", 0), "Time (ms)": rn["elapsed_ms"]},
                ]
                rp = nli_cmp.get("rule_plus_nli_prefixed")
                if rp:
                    cmp_rows.append({"Checker": "Rule + NLI (manifest prefix)", "Accuracy (%)": rp["accuracy_pct"], "Correct": f"{rp['correct_count']}/9", "FAR (%)": rp["false_acceptance_rate_pct"], "Supported": rp["supported_accepted"], "Needs Review": rp["decision_counts"].get("needs review", 0), "Time (ms)": rp["elapsed_ms"]})
                st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)
                st.caption(nli_cmp["finding"])

        st.markdown("#### Supplied Claim Checks (C01-C09)")
        if t4:
            cc = t4["part1_evidence_review"]["claim_checks_evaluation"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Accuracy", f"{cc['accuracy_pct']}% ({cc['correct_count']}/9)")
            m2.metric("False Acceptance Rate", f"{cc['false_acceptance_rate_pct']}%")
            m3.metric("Supported Accepted", cc["supported_accepted"])
            m4.metric("Needs Review", cc["decision_counts"].get("needs review", 0))
            st.dataframe(pd.DataFrame([
                {
                    "ID": r["claim_id"],
                    "Claim": r["claim"],
                    "Evidence": f"{r['cited_evidence']['document_id']} ({r['cited_evidence'].get('version_id') or 'pub'})",
                    "Predicted": r["predicted_decision"],
                    "Expected": r["reference_binary"],
                    "OK": r["correct"],
                    "Reason": r["reason"],
                }
                for r in cc["results"]
            ]), use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### Client A Meeting Roles & Structured Minutes")
        ca_minutes = load_json(config.ARTIFACTS_DIR / "task4_client_a_minutes.json")
        if not t4 or not ca_minutes:
            st.warning("Run `python vaidh_app/scripts/train_task4_meeting.py` first.")
        else:
            p2 = t4["part2_meeting_classifier"]
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Initial Macro-F1", f"{p2['initial_public_eval']['macro_f1_pct']}%")
            mc2.metric("Trained Macro-F1", f"{p2['finetuned_public_eval']['macro_f1_pct']}%")
            mc3.metric("Gain", f"+{p2['macro_f1_delta_pts']} pts")
            mc4.metric("Best Dev Epoch", p2["best_epoch"])

            # Visual charts: per-class F1 + training curve
            ch_a, ch_b = st.columns([1.25, 1])
            with ch_a:
                init_pc = {r["label"]: r for r in p2["initial_public_eval"]["per_class"]}
                pcs = p2["finetuned_public_eval"]["per_class"]
                roles = [r["label"] for r in pcs]
                fig_f1 = go.Figure()
                fig_f1.add_trace(go.Bar(
                    name="Initial baseline", y=roles, x=[init_pc[r]["f1"] for r in roles],
                    orientation="h", marker_color="#94a3b8",
                ))
                fig_f1.add_trace(go.Bar(
                    name="Trained adapter", y=roles, x=[r["f1"] for r in pcs],
                    orientation="h", marker_color=PRIMARY,
                ))
                fig_f1.update_layout(
                    barmode="group", title=dict(text="Per-Class F1 (public_eval, 337 spans)", y=0.96),
                    xaxis=dict(range=[0, 1.05]), height=400,
                    margin=dict(l=10, r=10, t=64, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_f1, use_container_width=True)

            with ch_b:
                log_df = pd.DataFrame(p2["training_log"])
                fig_tr = go.Figure()
                fig_tr.add_trace(go.Scatter(
                    x=log_df["epoch"], y=log_df["dev_macro_f1"],
                    mode="lines+markers", name="Dev Macro-F1", line=dict(color=PRIMARY, width=2.2),
                ))
                fig_tr.add_trace(go.Scatter(
                    x=log_df["epoch"], y=log_df["train_loss"],
                    mode="lines", name="Train Loss", yaxis="y2", line=dict(color=ACCENT, width=2, dash="dash"),
                ))
                fig_tr.update_layout(
                    title=dict(text="Adapter Training Curve (selected on dev)", y=0.96),
                    xaxis_title="Epoch",
                    yaxis=dict(title="Dev Macro-F1", range=[0, 1.0]),
                    yaxis2=dict(title="Loss", overlaying="y", side="right"),
                    height=400, margin=dict(l=10, r=10, t=64, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_tr, use_container_width=True)

            # 12x12 Confusion Matrix Heatmap (public_eval, 337 spans)
            pred_file = config.ARTIFACTS_DIR / "task4_meeting_public_eval_predictions.jsonl"
            if pred_file.exists():
                cm = np.zeros((12, 12), dtype=int)
                with open(pred_file, "r", encoding="utf-8") as f:
                    for line in f:
                        row = json.loads(line)
                        cm[config.LABEL2ID[row["gold_role"]], config.LABEL2ID[row["predicted_role"]]] += 1
                short_lbls = [l.replace("LEGAL_INTERPRETATION", "LEGAL_INTERP").replace("DOCUMENT_STATUS", "DOC_STATUS").replace("RECOMMENDATION", "RECOMMEND").replace("SCHEDULED_EVENT", "SCHED_EVENT").replace("OPEN_QUESTION", "OPEN_Q").replace("LEGAL_REFERENCE", "LEGAL_REF") for l in config.MEETING_LABELS]
                max_cm = max(int(cm.max()), 1)
                fig_cm = go.Figure(data=go.Heatmap(
                    z=cm, x=short_lbls, y=short_lbls,
                    zmin=0, zmax=max_cm,
                    colorscale=[
                        [0.0, "#f1f5f9"],
                        [0.02, "#fee2e2"],
                        [0.18, "#fca5a5"],
                        [0.45, "#dc2626"],
                        [1.0, "#7f1d1d"],
                    ],
                    hovertemplate="Gold: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
                    xgap=2, ygap=2,
                ))
                cm_annots = []
                for r_i in range(12):
                    for c_i in range(12):
                        val = int(cm[r_i, c_i])
                        ratio = val / max_cm
                        if val == 0:
                            t_col = "#94a3b8"
                        elif ratio >= 0.30:
                            t_col = "#ffffff"
                        else:
                            t_col = "#450a0a"
                        cm_annots.append(dict(
                            x=short_lbls[c_i], y=short_lbls[r_i],
                            text=str(val), showarrow=False,
                            font=dict(size=10, color=t_col),
                        ))
                fig_cm.update_layout(
                    title="Confusion Matrix (12x12, public_eval 337 spans — rows = Gold, cols = Predicted)",
                    height=450, margin=dict(l=10, r=10, t=42, b=10),
                    yaxis=dict(autorange="reversed"),
                    annotations=cm_annots,
                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                )
                with st.expander("Show 12x12 Confusion Matrix Heatmap", expanded=True):
                    st.plotly_chart(fig_cm, use_container_width=True)

            col_mins, col_roles = st.columns([1.3, 1])
            with col_mins:
                st.markdown("**Decisions**")
                for d in ca_minutes["decisions"]:
                    st.markdown(f"- `[{d['span_id']}/{d['turn_id']}]` *{d['decision_status']}* — {d['speaker']}: \"{d['quote']}\"")
                st.markdown("**Pending Actions**")
                for a in ca_minutes["pending_actions"]:
                    st.markdown(
                        f"- `[{a['span_id']}/{a['turn_id']}]` *{a['status']}* — \"{a['quote']}\" "
                        f"(assignee: `{a['assignee']}`, deadline: `{a['deadline']}`)"
                    )
                st.markdown("**Tentative Suggestions (not converted to actions)**")
                for t in ca_minutes["tentative_suggestions"]:
                    st.markdown(f"- `[{t['span_id']}/{t['turn_id']}]` {t['speaker']}: \"{t['quote']}\"")
                st.markdown("**Document Status Notes**")
                for rd in ca_minutes["required_documents"]:
                    st.markdown(f"- `[{rd['span_id']}/{rd['turn_id']}]` {rd['speaker']}: \"{rd['quote']}\"")
                st.caption(ca_minutes["disclaimer"])

            with col_roles:
                st.markdown("**Per-Class Table (`public_eval`)**")
                init_pc = {r["label"]: r for r in p2["initial_public_eval"]["per_class"]}
                pc_df = pd.DataFrame([
                    {
                        "Role": r["label"],
                        "N": r["support"],
                        "Init F1": init_pc[r["label"]]["f1"],
                        "P": r["precision"],
                        "R": r["recall"],
                        "F1": r["f1"],
                    }
                    for r in p2["finetuned_public_eval"]["per_class"]
                ])
                st.dataframe(pc_df, use_container_width=True, hide_index=True)
                with st.expander("Client A span-level predictions"):
                    ca_preds = []
                    with open(config.ARTIFACTS_DIR / "task4_meeting_public_eval_predictions.jsonl", "r", encoding="utf-8") as f:
                        for line in f:
                            row = json.loads(line)
                            if row["meeting_id"] == "matter-a-meeting":
                                ca_preds.append(row)
                    st.dataframe(
                        pd.DataFrame(ca_preds)[["span_id", "turn_id", "speaker", "predicted_role", "confidence", "gold_role", "text"]],
                        use_container_width=True,
                        hide_index=True,
                    )


# Tab 5: Task 5 dependability, isolation, optimization & failure diagnostics
with tabs[4]:
    st.subheader("Task 5: Dependability & Timing")
    t5 = load_json(config.ARTIFACTS_DIR / "task5_results.json")

    st.markdown("#### Active Client Folder Check")
    ans_cur = answer_matter_invoice_query(active_matter, active_resp_version)
    st.info(ans_cur["summary"])
    allowed = get_allowed_documents_for_matter(active_matter)
    st.caption(
        f"Allowed private docs: `{[d['path'] for d in allowed['private_documents']]}` | "
        f"Allowed private meetings: `{[m['document_id'] for m in allowed['private_meetings']]}`"
    )

    st.markdown("#### Simulated Failures")
    fc1, fc2 = st.columns(2)
    with fc1:
        if st.button("Test corrupted PDF upload"):
            st.error("PDF read failed. Diagnostic details:")
            st.json(simulate_unreadable_pdf_failure())
    with fc2:
        if st.button("Test missing reranker checkpoint"):
            st.error("Model unavailable. Safe fallback active:")
            st.json(simulate_unavailable_model_failure())

    st.markdown("#### Before / After Optimization (10 Public Cases, 1M Words)")
    if not t5:
        st.warning("Run `python vaidh_app/scripts/run_task5_bench.py` first.")
    else:
        b = t5["optimization_benchmark"]
        bef, aft = b["before_naive_bm25"], b["after_inverted_index_bm25"]
        hyb = b["hybrid_rrf_10_cases"]

        # Log scale keeps both 5010 ms and 0.0065 ms readable on one axis
        fig_lat = go.Figure(data=[go.Bar(
            x=["Naive BM25<br>(before)", "Hybrid RRF<br>(cold)", "Inverted BM25<br>(after)", "Hybrid RRF<br>(cached)"],
            y=[bef["mean_ms"], hyb["cold_mean_ms"], aft["mean_ms"], hyb["cached_mean_ms"]],
            marker_color=["#94a3b8", ACCENT, PRIMARY, "#15803d"],
            text=[f"{bef['mean_ms']:.2f} ms", f"{hyb['cold_mean_ms']:.2f} ms", f"{aft['mean_ms']:.2f} ms", f"{hyb['cached_mean_ms']:.4f} ms"],
            textposition="outside",
        )])
        fig_lat.update_layout(
            title="Mean Request Latency (log scale, lower is better)",
            yaxis=dict(type="log", title="Milliseconds (log)"),
            height=300, margin=dict(l=10, r=10, t=36, b=10),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_lat, use_container_width=True)

        bm_df = pd.DataFrame([
            {
                "Setup": "Before: naive unindexed BM25",
                "Runs/Q": bef["runs_per_query"],
                "Cache": bef["cache_used"],
                "Mean (ms)": bef["mean_ms"],
                "Median (ms)": bef["median_ms"],
                "Peak Py (MiB)": bef["python_peak_alloc_mib"],
                "RSS (MiB)": bef["process_rss_mib"],
                "Doc R@5": bef["doc_recall_at_5"],
                "Doc MRR@5": bef["doc_mrr_at_5"],
            },
            {
                "Setup": "After: inverted-index BM25",
                "Runs/Q": aft["runs_per_query"],
                "Cache": aft["cache_used"],
                "Mean (ms)": aft["mean_ms"],
                "Median (ms)": aft["median_ms"],
                "Peak Py (MiB)": aft["python_peak_alloc_mib"],
                "RSS (MiB)": aft["process_rss_mib"],
                "Doc R@5": aft["doc_recall_at_5"],
                "Doc MRR@5": aft["doc_mrr_at_5"],
            },
        ])
        st.dataframe(bm_df, use_container_width=True, hide_index=True)
        st.success(
            f"Speedup: **{b['speedup_factor_mean']}x** | Quality preserved: `{b['quality_preserved']}` | "
            f"Dense storage: float32 `{b['dense_matrix_storage']['float32_mib']} MiB` vs float16 `{b['dense_matrix_storage']['float16_mib']} MiB` ({b['dense_matrix_storage']['storage_savings_pct']}% smaller)"
        )

        st.markdown("#### What Slows Down First as the Corpus Grows?")
        st.markdown(
            "- **Offline embedding & matrix scan:** Encoding chunks on CPU with `all-MiniLM-L6-v2` and exact matrix-vector search both scale linearly with corpus size. At 100M words (~720k chunks), float32 embeddings take ~1.1 GiB RAM.\n"
            "- **Would a GPU help?** Yes for offline encoding, meeting adapter/backbone training, and large batched cross-encoder reranking. For single-query online search, an ANN index (FAISS HNSW) plus float16/int8 quantization gives a bigger practical win than a GPU."
        )
