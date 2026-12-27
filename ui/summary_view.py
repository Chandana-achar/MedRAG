"""
ui/summary_view.py — Research Paper Summary Panel

Dedicated view for generating structured research paper summaries.
Supports multi-paper individual summarization with interactive button
navigation. Produces comprehensive summaries with: Executive Summary,
Key Contributions, Methodology, Results, and Limitations.
"""

import streamlit as st
from core.models import GeneratedResponse
from database import log_activity
from ui.styles import render_validation_badges


def render_summary_view(orchestrator):
    """Render the dedicated summary panel with multi-paper support."""

    st.markdown(
        '<h2 style="color: #00D2FF; font-weight:800; letter-spacing:-0.3px;">Research Summary</h2>',
        unsafe_allow_html=True,
    )

    # ── Check if documents are loaded ─────────────────────────────────
    if not orchestrator.indexing_agent or not orchestrator.indexing_agent.is_loaded:
        st.info(
            "**Upload and process documents first** using the sidebar, "
            "then come back here to generate a summary."
        )
        return

    # ── Get registered documents from citation registry ───────────────
    registry = st.session_state.get("citation_registry")
    entries = registry.get_all() if registry and registry.size > 0 else []

    # ── Initialize session state keys ─────────────────────────────────
    if "selected_summary_doc_id" not in st.session_state:
        st.session_state["selected_summary_doc_id"] = None

    # ── Routing: Single paper → direct | Multi paper → dashboard ──────
    if len(entries) <= 1:
        _render_single_summary_mode(orchestrator, entries)
    else:
        selected_id = st.session_state.get("selected_summary_doc_id")
        if selected_id is None:
            _render_paper_selection_dashboard(entries)
        else:
            _render_individual_summary(orchestrator, entries, selected_id)


# ══════════════════════════════════════════════════════════════════════
#  SINGLE PAPER MODE (unchanged behavior)
# ══════════════════════════════════════════════════════════════════════

def _render_single_summary_mode(orchestrator, entries):
    """Original single-paper summary flow — unchanged behavior."""

    if entries:
        entry = entries[0]
        st.markdown(
            f'<p style="color: #A0AEC0; font-size: 0.9rem; margin-bottom: 1.5rem;">'
            f'Generate a comprehensive, structured summary of '
            f'<strong style="color:#FAFAFA;">{entry.title}</strong>.'
            f'</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p style="color: #A0AEC0; font-size: 0.9rem; margin-bottom: 1.5rem;">'
            'Generate a comprehensive, structured summary of your uploaded research papers. '
            'The summary covers Executive Summary, Key Contributions, Methodology, '
            'Key Results, and Limitations & Future Work.'
            '</p>',
            unsafe_allow_html=True,
        )

    # ── Summary controls ──────────────────────────────────────────────
    col1, col2 = st.columns([3, 1])

    with col1:
        summary_query = st.text_input(
            "Summarization focus (optional)",
            placeholder="e.g., 'Focus on methodology and results' or leave blank for full summary",
            key="summary_query_input",
            label_visibility="collapsed",
        )

    with col2:
        generate_btn = st.button(
            "Generate Summary",
            key="generate_summary_btn",
            type="primary",
            use_container_width=True,
        )

    # ── Generate summary ──────────────────────────────────────────────
    if generate_btn:
        query = summary_query.strip() if summary_query.strip() else "Summarize this paper"
        _generate_summary(query, orchestrator)

    # ── Display stored summary ────────────────────────────────────────
    if "paper_summary" in st.session_state and not generate_btn:
        _display_summary(st.session_state["paper_summary"])


# ══════════════════════════════════════════════════════════════════════
#  MULTI-PAPER SELECTION DASHBOARD
# ══════════════════════════════════════════════════════════════════════

def _render_paper_selection_dashboard(entries):
    """Render the paper selection dashboard with numbered cards."""

    st.markdown(
        '<p style="color: #A0AEC0; font-size: 0.9rem; margin-bottom: 0.3rem;">'
        'Select a paper below to generate its individual structured summary.'
        '</p>',
        unsafe_allow_html=True,
    )

    # ── Corpus header ─────────────────────────────────────────────────
    st.markdown(
        f'<div style="background: rgba(0,210,255,0.08); '
        f'border: 1px solid rgba(0,210,255,0.2); '
        f'border-radius: 10px; padding: 1.2rem 1.5rem; margin-bottom: 1.5rem;">'
        f'<div style="display:flex; align-items:center; justify-content:space-between;">'
        f'<div>'
        f'<h3 style="color:#00D2FF; margin:0 0 0.3rem 0; font-size:1.15rem;">'
        f'Research Corpus Summaries</h3>'
        f'<span style="color:#A0AEC0; font-size:0.85rem;">'
        f'{len(entries)} papers loaded in this session — '
        f'select one to generate its detailed summary</span>'
        f'</div>'
        f'<span style="background: #00D2FF; '
        f'color:#0E1117; font-weight:700; padding:6px 14px; border-radius:20px; '
        f'font-size:0.85rem;">{len(entries)} Papers</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # ── Paper selection cards ─────────────────────────────────────────
    from agents.synthesis.citation_agent import CitationRegistry

    for entry in entries:
        label = CitationRegistry.format_citation_label(entry)

        # Build author string
        if entry.authors:
            auth_str = ", ".join(entry.authors[:3])
            if len(entry.authors) > 3:
                auth_str += " et al."
        else:
            auth_str = "Authors not extracted"

        year_str = entry.bibliographic.year or "Year N/A"

        # Card with button
        col_btn, col_info = st.columns([1, 5])

        with col_btn:
            if st.button(
                f"[{entry.ref_number}]",
                key=f"summary_select_{entry.doc_id}",
                use_container_width=True,
            ):
                st.session_state["selected_summary_doc_id"] = entry.doc_id
                if f"paper_summary_{entry.doc_id}" not in st.session_state:
                    pass
                st.rerun()

        with col_info:
            st.markdown(
                f'<div style="background: #1A1C23; '
                f'border: 1px solid #2D3748; border-radius: 8px; '
                f'padding: 0.8rem 1rem; margin-bottom: 0.2rem;">'
                f'<div style="display:flex; align-items:center; gap:0.6rem; '
                f'margin-bottom:0.3rem;">'
                f'<span style="background:#00D2FF; '
                f'color:#0E1117; font-weight:700; padding:3px 10px; border-radius:6px; '
                f'font-size:0.8rem;">{label}</span>'
                f'</div>'
                f'<div style="color:#FAFAFA; font-weight:500; font-size:0.95rem; '
                f'margin-bottom:0.2rem;">'
                f'{entry.title}</div>'
                f'<div style="color:#64748B; font-size:0.8rem;">'
                f'{auth_str} · {year_str} · '
                f'{entry.filename}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════
#  INDIVIDUAL PAPER SUMMARY VIEW
# ══════════════════════════════════════════════════════════════════════

def _render_individual_summary(orchestrator, entries, selected_doc_id):
    """Render the summary view for a specific selected paper."""

    selected_entry = None
    for e in entries:
        if e.doc_id == selected_doc_id:
            selected_entry = e
            break

    if not selected_entry:
        st.warning("Selected document not found. Returning to dashboard.")
        st.session_state["selected_summary_doc_id"] = None
        st.rerun()
        return

    # ── Back navigation ───────────────────────────────────────────────
    if st.button("← Back to Paper Selection", key="back_to_paper_select"):
        st.session_state["selected_summary_doc_id"] = None
        st.rerun()
        return

    # ── Paper header card ─────────────────────────────────────────────
    from agents.synthesis.citation_agent import CitationRegistry
    label = CitationRegistry.format_citation_label(selected_entry)
    cite_text = CitationRegistry.format_citation_text(selected_entry)

    if selected_entry.authors:
        auth_display = ", ".join(selected_entry.authors[:5])
        if len(selected_entry.authors) > 5:
            auth_display += " et al."
    else:
        auth_display = "Authors not extracted"

    st.markdown(
        f'<div style="background: #1A1C23; '
        f'border: 1px solid #2D3748; '
        f'border-radius: 10px; padding: 1.2rem 1.5rem; margin: 0.5rem 0 1.2rem 0;">'
        f'<div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.5rem;">'
        f'<span style="background:#00D2FF; '
        f'color:#0E1117; font-weight:700; padding:4px 12px; border-radius:6px; '
        f'font-size:0.85rem;">{label}</span>'
        f'<span style="color:#FAFAFA; font-weight:600; font-size:1.05rem;">'
        f'{selected_entry.title}</span>'
        f'</div>'
        f'<div style="color:#A0AEC0; font-size:0.82rem; line-height:1.6;">'
        f'{auth_display}<br>'
        f'{cite_text}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # ── Summary controls ──────────────────────────────────────────────
    col1, col2 = st.columns([3, 1])

    with col1:
        summary_query = st.text_input(
            "Summarization focus (optional)",
            placeholder="e.g., 'Focus on methodology and results' or leave blank for full summary",
            key=f"summary_query_{selected_doc_id}",
            label_visibility="collapsed",
        )

    with col2:
        generate_btn = st.button(
            "Generate Summary",
            key=f"generate_summary_{selected_doc_id}",
            type="primary",
            use_container_width=True,
        )

    # ── Generate or display stored summary ────────────────────────────
    summary_key = f"paper_summary_{selected_doc_id}"

    if generate_btn:
        base_query = summary_query.strip() if summary_query.strip() else "Summarize this paper"
        targeted_query = (
            f"{base_query} — focus specifically on the paper: "
            f'"{selected_entry.title}" (file: {selected_entry.filename})'
        )
        _generate_summary(targeted_query, orchestrator, summary_key=summary_key)

    elif summary_key in st.session_state:
        _display_summary(st.session_state[summary_key])
    else:
        st.markdown(
            '<div style="text-align:center; padding:2rem; color:#64748B;">'
            'Click <strong>Generate Summary</strong> to create a structured '
            'summary of this paper.</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════
#  SHARED GENERATION & DISPLAY LOGIC
# ══════════════════════════════════════════════════════════════════════

def _generate_summary(query: str, orchestrator, summary_key: str = "paper_summary"):
    """Run the summarization pipeline and display results."""

    with st.spinner("Analyzing paper and generating structured summary..."):
        try:
            if "summar" not in query.lower():
                query = f"Summarize: {query}"

            response, validation, results, attribution = orchestrator.query(
                query, intent_override="summarize"
            )
        except Exception as e:
            error_msg = str(e)
            status_code = getattr(e, "status_code", None)

            if status_code == 413 or "413" in error_msg:
                st.error(
                    "**Request Too Large** — The paper content exceeded "
                    "the model's input limit. Try with a shorter document."
                )
                return

            if status_code == 401 or "401" in error_msg:
                st.error(
                    "**Authentication Failed** — Check your `GROQ_API_KEY` "
                    "in the `.env` file."
                )
                return

            st.error(f"Error generating summary: {e}")
            return

    summary_data = {
        "response": response,
        "validation": validation,
        "results": results,
        "attribution": attribution,
    }
    st.session_state[summary_key] = summary_data

    # ── Log activity ─────────────────────────────────────────────────
    user = st.session_state.get("authenticated_user")
    if user:
        papers = ", ".join(sorted({r.chunk.doc_filename for r in results})) if results else ""
        log_activity(
            user_id=user["id"],
            agent_name="Summarization Agent",
            query_text=query,
            description=f"Summary generated — {len(results)} source chunks",
            papers_referenced=papers,
        )

    _display_summary(summary_data)


def _display_summary(summary_data: dict):
    """Display the structured summary content."""

    response: GeneratedResponse = summary_data.get("response")
    validation = summary_data.get("validation")

    if not response:
        return

    # ── Faithfulness & Confidence Badges ──────────────────────────────
    render_validation_badges(validation)

    # ── Summary Content ───────────────────────────────────────────────
    st.markdown(
        '<div style="background: #1A1C23; '
        'border: 1px solid #2D3748; border-radius: 10px; '
        'padding: 1.5rem; margin-bottom: 1.5rem;">',
        unsafe_allow_html=True,
    )
    st.markdown(response.answer)
    st.markdown('</div>', unsafe_allow_html=True)
