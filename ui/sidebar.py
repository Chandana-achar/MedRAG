"""
ui/sidebar.py — Dark-Mode Sidebar Component

Features:
  - PDF file upload (drag-and-drop, multi-file)
  - "Process Documents" trigger button
  - Compact 2-column agent status grid with status dots
  - Corpus stats with fixed label truncation
  - Collapsible settings panel
"""

import streamlit as st
from pathlib import Path
from core.config import get_settings
from core.models import AgentState, AgentStatus


_DOT_CSS = {
    AgentState.IDLE:    "dot-idle",
    AgentState.RUNNING: "dot-running",
    AgentState.DONE:    "dot-done",
    AgentState.ERROR:   "dot-error",
}

# Short names for compact display
_AGENTS_SHORT = {
    "Parsing Agent":    "Parser",
    "Chunking Agent":   "Chunker",
    "Indexing Agent":   "Indexer",
    "Query Classifier": "Classifier",
    "Retrieval Agent":  "Retriever",
    "Extraction Agent": "Extractor",
    "LLM Generator":    "Generator",
    "Comparison Agent": "Comparator",
    "Validation Agent": "Validator",
    "Citation Agent":   "Citations",
    "Gap Detection":    "Gap Detect",
    "Knowledge Graph":  "KG Builder",
}

# Full agent names for status tracking
_AGENTS = list(_AGENTS_SHORT.keys())


def render_sidebar():
    """Render the full sidebar with upload, status, and settings."""
    with st.sidebar:
        # ── Logo / Title ──────────────────────────────────────────────
        st.markdown(
            '<div style="text-align:center; padding: 0.5rem 0 0.3rem 0;">'
            '<h1 style="color: #00D2FF; font-size: 1.5rem; margin-bottom: 0; font-weight: 800; '
            'letter-spacing: -0.5px;">MEDRAG</h1>'
            '<p style="color: #64748B; font-size: 0.68rem; margin-top: 2px; '
            'letter-spacing: 1px; text-transform: uppercase; font-weight: 600;">'
            'Healthcare Research Intelligence</p></div>',
            unsafe_allow_html=True,
        )

        # ── User Profile Card ─────────────────────────────────────────
        user = st.session_state.get("authenticated_user")
        if user:
            role_color = "#00D2FF" if user["role"] == "Researcher" else "#34D399"
            st.markdown(
                f'<div style="background: rgba(0,210,255,0.08); '
                f'border: 1px solid rgba(0,210,255,0.2); '
                f'border-radius: 8px; padding: 0.6rem 0.8rem; '
                f'margin: 0.3rem 0;">'
                f'<div style="display:flex; align-items:center; gap:0.5rem;">'
                f'<div style="width:32px; height:32px; border-radius:50%; '
                f'background: #00D2FF; '
                f'display:flex; align-items:center; justify-content:center; '
                f'flex-shrink:0;">'
                f'<span style="color:#0E1117; font-size:0.8rem; font-weight:700;">'
                f'{user["name"][0].upper()}</span></div>'
                f'<div>'
                f'<div style="color:#FAFAFA; font-weight:600; font-size:0.82rem; '
                f'line-height:1.2;">{user["name"]}</div>'
                f'<span style="background:{role_color}; color:#0E1117; '
                f'font-size:0.62rem; font-weight:600; padding:1px 7px; '
                f'border-radius:8px; display:inline-block; margin-top:2px;">'
                f'{user["role"]}</span>'
                f'</div></div></div>',
                unsafe_allow_html=True,
            )
            if st.button("Log Out", key="sidebar_logout", use_container_width=True):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()

        st.markdown('<div class="section-label">Upload Papers</div>',
                    unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "200MB per file · PDF",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_uploader",
            label_visibility="collapsed",
        )

        empty_uploads = [uf.name for uf in (uploaded_files or []) if uf.size == 0]
        valid_uploads = [uf for uf in (uploaded_files or []) if uf.size > 0]

        if uploaded_files:
            if valid_uploads:
                st.markdown(
                    f'<div style="background:rgba(52,211,153,0.1); '
                    f'border:1px solid rgba(52,211,153,0.25); border-radius:6px; '
                    f'padding:0.4rem 0.6rem; font-size:0.78rem; color:#34D399; '
                    f'font-weight:500; margin:0.3rem 0;">'
                    f'{len(valid_uploads)} valid file(s) ready</div>',
                    unsafe_allow_html=True,
                )
            if empty_uploads:
                st.markdown(
                    f'<div style="background:rgba(248,113,113,0.12); '
                    f'border:1px solid rgba(248,113,113,0.3); border-radius:6px; '
                    f'padding:0.4rem 0.6rem; font-size:0.75rem; color:#F87171; '
                    f'font-weight:500; margin:0.3rem 0;">'
                    f'{len(empty_uploads)} file(s) are empty (0.0B). '
                    f'Remove and re-upload valid PDFs.</div>',
                    unsafe_allow_html=True,
                )

        # ── Process Button ────────────────────────────────────────────
        process_clicked = st.button(
            "Process Documents",
            use_container_width=True,
            disabled=not valid_uploads,
        )

        if process_clicked and valid_uploads:
            st.session_state["trigger_ingest"] = True
            st.session_state["uploaded_files"] = uploaded_files

        # ── Agent Status — Compact Grid ───────────────────────────────
        st.markdown('<div class="section-label">Agent Status</div>',
                    unsafe_allow_html=True)

        if "agent_statuses" not in st.session_state:
            st.session_state["agent_statuses"] = {
                name: AgentStatus(name=name) for name in _AGENTS
            }

        # Build the 2-column agent grid as HTML
        pills_html = '<div class="agent-grid">'
        for name in _AGENTS:
            status = st.session_state["agent_statuses"].get(
                name, AgentStatus(name=name)
            )
            dot_class = _DOT_CSS.get(status.state, "dot-idle")
            short_name = _AGENTS_SHORT.get(name, name)
            pills_html += (
                f'<div class="agent-pill">'
                f'<span class="agent-dot {dot_class}"></span>'
                f'{short_name}'
                f'</div>'
            )
        pills_html += '</div>'
        st.markdown(pills_html, unsafe_allow_html=True)

        # ── Corpus Stats ──────────────────────────────────────────────
        st.markdown('<div class="section-label">Corpus Stats</div>',
                    unsafe_allow_html=True)

        docs_count = st.session_state.get("docs_count", 0)
        chunks_count = st.session_state.get("chunks_count", 0)
        orch = st.session_state.get("orchestrator")
        if orch is not None:
            entities_count = len(orch.all_entities)
            st.session_state["entities_count"] = entities_count
        else:
            entities_count = st.session_state.get("entities_count", 0)

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{docs_count}</div>'
                f'<div class="metric-label">Docs</div></div>',
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{chunks_count}</div>'
                f'<div class="metric-label">Chunks</div></div>',
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{entities_count}</div>'
                f'<div class="metric-label">Entities</div></div>',
                unsafe_allow_html=True,
            )

        # ── Settings ──────────────────────────────────────────────────
        with st.expander("Settings", expanded=False):
            settings = get_settings()
            st.session_state["top_k"] = st.slider(
                "Top-K Results", 3, 20, settings.top_k,
            )
            st.session_state["rrf_k"] = st.slider(
                "RRF Smoothing (k)", 10, 100, settings.rrf_k,
            )
            st.markdown(
                f'<div style="font-size:0.78rem; color:#64748B; '
                f'font-family: Consolas, monospace;">'
                f'Model: {settings.llm_model}<br>'
                f'Embed: {settings.embedding_model}<br>'
                f'Chunk: {settings.chunk_size}/{settings.chunk_overlap}'
                f'</div>',
                unsafe_allow_html=True,
            )


def update_agent_status(status: AgentStatus):
    """Callback to update agent status from the orchestrator."""
    if "agent_statuses" in st.session_state:
        st.session_state["agent_statuses"][status.name] = status
