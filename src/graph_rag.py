"""Task 2 Part 2: Small reusable source-backed Legal Knowledge Graph (NetworkX) & GraphRAG expansion."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.search_engine import passes_filters, tokenize


# Canonical entity disambiguation patterns (avoiding merging similar Act/Section names!)
SECTION_DEFS = [
    {
        "node_id": "STATUTE_SEC:ICA_1872#S73",
        "label": "Section 73 (Indian Contract Act, 1872)",
        "statute_doc_id": "statute-contract-extract",
        "statute_marker": r"73\.\s*Compensation\s+for\s+loss\s+or\s+damage\s+caused\s+by\s+breach",
        "mention_explicit": r"(?:Section|Sec\.?|s\.)\s*73\b[^.]{0,60}?(?:Contract\s+Act)",
        "mention_ambiguous": r"(?:Sections?|Secs?\.?|s\.)\s*73\b(?:\s+and\s+74)?",
        "keywords": ["section 73", "s. 73", "loss or damage", "breach of contract", "naturally arose"],
    },
    {
        "node_id": "STATUTE_SEC:ICA_1872#S74",
        "label": "Section 74 (Indian Contract Act, 1872)",
        "statute_doc_id": "statute-contract-extract",
        "statute_marker": r"74\.\s*Compensation\s+for\s+breach\s+of\s+contract\s+where\s+penalty\s+stipulated",
        "mention_explicit": r"(?:Section|Sec\.?|s\.)\s*74\b[^.]{0,60}?(?:Contract\s+Act)",
        "mention_ambiguous": r"(?:Sections?|Secs?\.?|s\.)\s*(?:73\s+and\s+)?74\b",
        "keywords": ["section 74", "s. 74", "penalty", "liquidated damages", "pre-estimate", "reasonable compensation", "forfeiture"],
    },
    {
        "node_id": "STATUTE_SEC:ICA_1872#S75",
        "label": "Section 75 (Indian Contract Act, 1872)",
        "statute_doc_id": "statute-contract-extract",
        "statute_marker": r"75\.\s*Party\s+rightfully\s+rescinding\s+contract",
        "mention_explicit": r"(?:Section|Sec\.?|s\.)\s*75\b[^.]{0,60}?(?:Contract\s+Act)",
        "mention_ambiguous": r"(?:Section|Sec\.?|s\.)\s*75\b",
        "keywords": ["section 75", "rescinding contract", "rescission"],
    },
    {
        "node_id": "STATUTE_SEC:ICA_1872#S72",
        "label": "Section 72 (Indian Contract Act, 1872)",
        "statute_doc_id": "statute-contract-extract",
        "statute_marker": r"72\.\s*Liability\s+of\s+person\s+to\s+whom\s+money\s+is\s+paid",
        "mention_explicit": r"(?:Section|Sec\.?|s\.)\s*72\b[^.]{0,60}?(?:Contract\s+Act)",
        "mention_ambiguous": r"(?:Section|Sec\.?|s\.)\s*72\b",
        "keywords": ["section 72", "mistake or coercion", "money paid by mistake"],
    },
    {
        "node_id": "STATUTE_SEC:ACA_1996#S11",
        "label": "Section 11 (Arbitration & Conciliation Act, 1996)",
        "statute_doc_id": "statute-arbitration-extract",
        "statute_marker": r"11\.\s*Appointment\s+of\s+arbitrators",
        "mention_explicit": r"(?:Section|Sec\.?|s\.)\s*11\b[^.]{0,60}?(?:Arbitration)",
        "mention_ambiguous": r"(?:Section|Sec\.?|s\.)\s*11\b",
        "keywords": ["section 11", "appointment of arbitrator", "referral"],
    },
    {
        "node_id": "STATUTE_SEC:ACA_1996#S7",
        "label": "Section 7 (Arbitration & Conciliation Act, 1996)",
        "statute_doc_id": "statute-arbitration-extract",
        "statute_marker": r"7\.\s*Arbitration\s+agreement",
        "mention_explicit": r"(?:Section|Sec\.?|s\.)\s*7\b[^.]{0,60}?(?:Arbitration)",
        "mention_ambiguous": r"(?:Section|Sec\.?|s\.)\s*7\b",
        "keywords": ["section 7", "arbitration agreement"],
    },
]

# Known landmark short-name aliases for case-to-case citation extraction (disambiguated by full title token!)
CASE_ALIASES = [
    ("Fateh Chand", "sc-796c056cd27c4167"),
    ("Maula Bux", "sc-7e4e483983b04ca5"),
    ("Saw Pipes", "sc-2438a5933b0f5db1"),
    ("Kailash Nath", "sc-a2ed0c333c005b26"),
    ("Satyabrata Ghose", "sc-8fcec41b4f558d04"),
    ("Boghara Polyfab", "sc-ab2a746e4d3deaf9"),
    ("Kalathia", "sc-efbf193a24e75f12"),
    ("K.K. Modi", "sc-cda23a965265eca6"),
    ("Nortel Networks", "sc-abaf0e20b5b849c1"),
    ("Inder Singh Rekhi", "sc-4c4284c9c3e39208"),
]


def _snippet_around(text: str, start: int, end: int, radius: int = 160) -> Tuple[int, int, str]:
    s = max(0, start - radius)
    e = min(len(text), end + radius)
    return s, e, text[s:e].strip()


def build_legal_subgraph(
    docs_by_id: Dict[str, Dict[str, Any]],
    selected_doc_ids: List[str],
    chunks_by_doc: Dict[str, List[Dict[str, Any]]],
) -> Tuple[nx.MultiDiGraph, Dict[str, Any]]:
    """Build a reusable source-backed subgraph from 10–15 public corpus records."""
    assert 10 <= len(selected_doc_ids) <= 15, f"Graph must use 10-15 records, got {len(selected_doc_ids)}"
    g = nx.MultiDiGraph()
    edge_records: List[Dict[str, Any]] = []

    # 1. Add document nodes
    for did in selected_doc_ids:
        d = docs_by_id[did]
        g.add_node(
            did,
            node_type=d.get("document_type", "judgment"),
            title=d.get("title", did),
            court=d.get("court"),
            decision_date=d.get("decision_date"),
            document_type=d.get("document_type"),
            metadata_note="missing_court_and_date" if (d.get("court") is None and d.get("decision_date") is None) else "present",
        )

    # 2. Add canonical statute-section nodes & statute -> contains_section edges
    active_sections = []
    for sdef in SECTION_DEFS:
        sdid = sdef["statute_doc_id"]
        if sdid not in selected_doc_ids:
            continue
        st_text = docs_by_id[sdid]["text"]
        m = re.search(sdef["statute_marker"], st_text, flags=re.IGNORECASE)
        if m:
            # Start statute-definition snippet right at the section heading so previews read clearly
            s_start = m.start()
            s_end = min(len(st_text), m.start() + 420)
            snip = st_text[s_start:s_end].strip()
            # map to chunk_id in statute doc
            best_chunk_id = None
            for ch in chunks_by_doc.get(sdid, []):
                if ch["offset_start"] <= m.start() < ch["offset_end"]:
                    best_chunk_id = ch["chunk_id"]
                    break
            g.add_node(
                sdef["node_id"],
                node_type="statute_section",
                label=sdef["label"],
                statute_doc_id=sdid,
                statute_chunk_id=best_chunk_id,
                statute_offset_start=m.start(),
                statute_offset_end=min(len(st_text), m.end() + 420),
            )
            e_data = {
                "source": sdid,
                "target": sdef["node_id"],
                "relation": "defines_section",
                "evidence_doc_id": sdid,
                "offset_start": s_start,
                "offset_end": s_end,
                "supporting_passage": snip,
                "ambiguous": False,
                "note": "Exact section heading located inside supplied statutory extract.",
            }
            g.add_edge(sdid, sdef["node_id"], **e_data)
            edge_records.append(e_data)
            active_sections.append(sdef)

    # 3. Extract judgment -> mentions_section edges with exact evidence & ambiguity flag
    selected_set = set(selected_doc_ids)
    for did in selected_doc_ids:
        d = docs_by_id[did]
        if d.get("document_type") != "judgment":
            continue
        txt = d["text"]

        # Section mentions
        for sdef in active_sections:
            m_exp = re.search(sdef["mention_explicit"], txt, flags=re.IGNORECASE)
            if m_exp:
                s_start, s_end, snip = _snippet_around(txt, m_exp.start(), m_exp.end(), radius=150)
                e_data = {
                    "source": did,
                    "target": sdef["node_id"],
                    "relation": "cites_section",
                    "evidence_doc_id": did,
                    "offset_start": s_start,
                    "offset_end": s_end,
                    "supporting_passage": snip,
                    "ambiguous": False,
                    "note": "Explicit Act + Section mention; citation does not imply current law or agreement.",
                }
                g.add_edge(did, sdef["node_id"], **e_data)
                edge_records.append(e_data)
            else:
                # Ambiguous bare mention only accepted if the judgment itself references the Act elsewhere
                act_hint = "contract act" if "ICA_1872" in sdef["node_id"] else "arbitration"
                m_amb = re.search(sdef["mention_ambiguous"], txt, flags=re.IGNORECASE)
                if m_amb and act_hint in txt.lower():
                    s_start, s_end, snip = _snippet_around(txt, m_amb.start(), m_amb.end(), radius=150)
                    e_data = {
                        "source": did,
                        "target": sdef["node_id"],
                        "relation": "cites_section",
                        "evidence_doc_id": did,
                        "offset_start": s_start,
                        "offset_end": s_end,
                        "supporting_passage": snip,
                        "ambiguous": True,
                        "note": f"Bare section number linked using document-level '{act_hint}' context; flagged as ambiguous.",
                    }
                    g.add_edge(did, sdef["node_id"], **e_data)
                    edge_records.append(e_data)

        # Case-to-case citations inside selected subgraph
        for alias, target_id in CASE_ALIASES:
            if target_id == did or target_id not in selected_set:
                continue
            m_case = re.search(re.escape(alias), txt, flags=re.IGNORECASE)
            if m_case:
                s_start, s_end, snip = _snippet_around(txt, m_case.start(), m_case.end(), radius=140)
                e_data = {
                    "source": did,
                    "target": target_id,
                    "relation": "cites_case",
                    "evidence_doc_id": did,
                    "offset_start": s_start,
                    "offset_end": s_end,
                    "supporting_passage": snip,
                    "ambiguous": False,
                    "note": "Case alias mention inside judgment text; indicates reference only, not approval/disapproval.",
                }
                g.add_edge(did, target_id, **e_data)
                edge_records.append(e_data)

    # Disambiguation audit info
    summary = {
        "selected_record_count": len(selected_doc_ids),
        "selected_document_ids": selected_doc_ids,
        "statutory_extract_ids": [did for did in selected_doc_ids if docs_by_id[did].get("document_type") == "statutory_extract"],
        "node_count": g.number_of_nodes(),
        "edge_count": g.number_of_edges(),
        "ambiguous_edge_count": sum(1 for e in edge_records if e["ambiguous"]),
        "missing_metadata_docs": [did for did in selected_doc_ids if docs_by_id[did].get("court") is None or docs_by_id[did].get("decision_date") is None],
        "edges": edge_records,
    }
    return g, summary


def serialize_graph(g: nx.MultiDiGraph, summary: Dict[str, Any], out_path: Path) -> None:
    nodes = [{"id": n, **dict(attrs)} for n, attrs in g.nodes(data=True)]
    payload = {
        "summary": {k: v for k, v in summary.items() if k != "edges"},
        "nodes": nodes,
        "edges": summary["edges"],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_graph(path: Path) -> Tuple[nx.MultiDiGraph, Dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    g = nx.MultiDiGraph()
    for n in payload["nodes"]:
        nid = n["id"]
        attrs = {k: v for k, v in n.items() if k != "id"}
        g.add_node(nid, **attrs)
    for e in payload["edges"]:
        g.add_edge(e["source"], e["target"], **e)
    return g, payload


def expand_with_graph(
    query: str,
    base_hits: List[Dict[str, Any]],
    graph: nx.MultiDiGraph,
    chunks_by_doc: Dict[str, List[Dict[str, Any]]],
    docs_by_id: Dict[str, Dict[str, Any]],
    court: Optional[str] = None,
    decision_date_to: Optional[str] = None,
    document_type: Optional[str] = None,
    max_added: int = 2,
    top_k: int = 5,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Expand base ranked hits via 1–2 hop source-backed graph paths while STRICTLY respecting filters.
    Returns combined top_k hits plus full trace of examined paths (both useful and unsuccessful)."""
    q_toks = set(tokenize(query))
    q_lower = query.lower()
    seen_chunk_ids = {h["chunk_id"] for h in base_hits}
    seen_docs_top = {h["document_id"] for h in base_hits[:top_k]}

    # Track candidate graph-retrieved passages + paths
    graph_candidates: List[Dict[str, Any]] = []
    examined_paths: List[Dict[str, Any]] = []
    skipped_by_filter: List[Dict[str, Any]] = []

    seed_docs = []
    for h in base_hits[:5]:
        did = h["document_id"]
        if did in graph and did not in seed_docs:
            seed_docs.append(did)

    for sdid in seed_docs:
        # Outgoing edges from judgment/statute seed
        for _, target, edata in graph.out_edges(sdid, data=True):
            tnode = graph.nodes[target]
            ntype = tnode.get("node_type")

            if ntype == "statute_section":
                # 2-hop path: judgment -> cites_section -> statutory_extract
                stat_doc_id = tnode["statute_doc_id"]
                stat_doc = docs_by_id[stat_doc_id]
                ok, reason = passes_filters(stat_doc, court=court, decision_date_to=decision_date_to, document_type=document_type)
                path_info = {
                    "path": f"{sdid} --[{edata['relation']}]--> {target} --[defined_in]--> {stat_doc_id}",
                    "seed_doc_id": sdid,
                    "intermediate_node": target,
                    "target_doc_id": stat_doc_id,
                    "ambiguous_link": edata.get("ambiguous", False),
                    "link_evidence": edata.get("supporting_passage", "")[:260],
                    "filter_passed": ok,
                    "filter_reason": reason,
                }
                if not ok:
                    skipped_by_filter.append(path_info)
                    examined_paths.append({**path_info, "outcome": f"blocked_by_filter:{reason}"})
                    continue

                # Choose best chunk inside statute overlapping the section definition
                stat_chunk_id = tnode.get("statute_chunk_id")
                target_chunks = chunks_by_doc.get(stat_doc_id, [])
                chosen = next((c for c in target_chunks if c["chunk_id"] == stat_chunk_id), None)
                if chosen is None and target_chunks:
                    chosen = target_chunks[0]
                if chosen is None:
                    examined_paths.append({**path_info, "outcome": "no_chunk_found"})
                    continue

                c_toks = set(tokenize(chosen["text"]))
                ov = len(q_toks & c_toks) / max(len(q_toks), 1)
                sec_num = target.split("#")[-1].lower()
                sec_match = sec_num in q_lower.replace("section ", "s").replace("s. ", "s")
                rel_score = ov + (0.35 if sec_match else 0.0)
                if chosen["chunk_id"] in seen_chunk_ids:
                    examined_paths.append({**path_info, "outcome": "already_in_base_results", "overlap_score": round(rel_score, 4)})
                    continue
                examined_paths.append({**path_info, "outcome": "candidate_found", "overlap_score": round(rel_score, 4), "chunk_id": chosen["chunk_id"]})
                graph_candidates.append({
                    "chunk": chosen,
                    "rel_score": rel_score,
                    "path_info": path_info,
                })

            elif ntype in ("judgment", "statutory_extract"):
                # 1-hop path: doc -> cites_case / defines_section -> target_doc
                tdoc = docs_by_id[target]
                ok, reason = passes_filters(tdoc, court=court, decision_date_to=decision_date_to, document_type=document_type)
                path_info = {
                    "path": f"{sdid} --[{edata['relation']}]--> {target}",
                    "seed_doc_id": sdid,
                    "intermediate_node": None,
                    "target_doc_id": target,
                    "ambiguous_link": edata.get("ambiguous", False),
                    "link_evidence": edata.get("supporting_passage", "")[:260],
                    "filter_passed": ok,
                    "filter_reason": reason,
                }
                if not ok:
                    skipped_by_filter.append(path_info)
                    examined_paths.append({**path_info, "outcome": f"blocked_by_filter:{reason}"})
                    continue
                if target in seen_docs_top:
                    examined_paths.append({**path_info, "outcome": "target_already_in_top5"})
                    continue
                # Score chunks of cited judgment against query
                best_ch, best_ov = None, 0.0
                for ch in chunks_by_doc.get(target, []):
                    c_toks = set(tokenize(ch["text"]))
                    ov = len(q_toks & c_toks) / max(len(q_toks), 1)
                    if ov > best_ov:
                        best_ov = ov
                        best_ch = ch
                if best_ch is None or best_ch["chunk_id"] in seen_chunk_ids:
                    examined_paths.append({**path_info, "outcome": "no_new_relevant_chunk", "overlap_score": round(best_ov, 4)})
                    continue
                examined_paths.append({**path_info, "outcome": "candidate_found", "overlap_score": round(best_ov, 4), "chunk_id": best_ch["chunk_id"]})
                graph_candidates.append({
                    "chunk": best_ch,
                    "rel_score": best_ov,
                    "path_info": path_info,
                })

        # Incoming edges: if seed is a statutory_extract, find judgments citing its sections (e.g. Q09 reverse check!)
        if graph.nodes[sdid].get("node_type") == "statutory_extract":
            for _, sec_node, _ in graph.out_edges(sdid, data=True):
                if graph.nodes[sec_node].get("node_type") != "statute_section":
                    continue
                for j_src, _, edata in graph.in_edges(sec_node, data=True):
                    if j_src == sdid or graph.nodes[j_src].get("node_type") != "judgment":
                        continue
                    jdoc = docs_by_id[j_src]
                    ok, reason = passes_filters(jdoc, court=court, decision_date_to=decision_date_to, document_type=document_type)
                    path_info = {
                        "path": f"{sdid} --[defines_section]--> {sec_node} <--[{edata['relation']}]-- {j_src}",
                        "seed_doc_id": sdid,
                        "intermediate_node": sec_node,
                        "target_doc_id": j_src,
                        "ambiguous_link": edata.get("ambiguous", False),
                        "link_evidence": edata.get("supporting_passage", "")[:260],
                        "filter_passed": ok,
                        "filter_reason": reason,
                    }
                    if not ok:
                        skipped_by_filter.append(path_info)
                        examined_paths.append({**path_info, "outcome": f"blocked_by_filter:{reason}"})

    # Deduplicate graph candidates by chunk_id, keep strongest relevance
    best_by_chunk: Dict[str, Dict[str, Any]] = {}
    for gc in graph_candidates:
        cid = gc["chunk"]["chunk_id"]
        if cid not in best_by_chunk or gc["rel_score"] > best_by_chunk[cid]["rel_score"]:
            best_by_chunk[cid] = gc

    ordered_gc = sorted(best_by_chunk.values(), key=lambda x: x["rel_score"], reverse=True)
    # Only inject graph passages that have meaningful query relevance (>= 0.25 lexical overlap / section match)
    useful_gc = [gc for gc in ordered_gc if gc["rel_score"] >= 0.25][:max_added]

    combined = list(base_hits)
    injected_records = []
    if useful_gc:
        # Insert graph-retrieved passages right after rank 3 (or end if fewer) so top 5 reflects graph evidence cleanly
        insert_pos = min(3, max(len(combined), 0))
        new_items = []
        for gc in useful_gc:
            ch = gc["chunk"]
            item = {
                "rank": 0,
                "score": round(float(gc["rel_score"]) * 0.05, 6),  # display score tagged as graph
                "method": "graph_expansion",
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
                "source_via": "graph_rag",
                "graph_path": gc["path_info"]["path"],
                "graph_link_evidence": gc["path_info"]["link_evidence"],
            }
            new_items.append(item)
            injected_records.append({
                "chunk_id": ch["chunk_id"],
                "document_id": ch["document_id"],
                "rel_score": round(gc["rel_score"], 4),
                "path": gc["path_info"]["path"],
            })
        combined = combined[:insert_pos] + new_items + combined[insert_pos:]
        for r_i, item in enumerate(combined, 1):
            item["rank"] = r_i

    trace = {
        "seed_docs_in_graph": seed_docs,
        "examined_paths": examined_paths,
        "skipped_by_filter": skipped_by_filter,
        "injected_passages": injected_records,
        "unsuccessful_or_blocked_count": sum(1 for p in examined_paths if p["outcome"] != "candidate_found"),
    }
    return combined[:max(top_k, len(combined))], trace
