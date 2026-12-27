"""
ui/chat_view.py — Chat Answer Panel

Features:
  - Chat interface with st.chat_message
  - Streamed answer display
  - Expandable reasoning trace
  - Source citations with chunk previews
  - Validation badge (faithfulness + confidence)
  - Session-based conversation history
"""

import streamlit as st
from core.models import AgentState, AttributionReport, GeneratedResponse, ValidationReport, SearchResult
from database import log_activity
from ui.styles import render_validation_badges


def render_chat_view(orchestrator):
    """Render the chat interface panel."""

    st.markdown(
        '<h2 style="color: #00D2FF; font-weight:800; letter-spacing:-0.3px;">Research Chat</h2>',
        unsafe_allow_html=True,
    )

    # ── Initialize conversation history ───────────────────────────────
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # ── Display conversation history ──────────────────────────────────
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

            if msg["role"] == "assistant" and "extra" in msg:
                _render_extras(msg["extra"])

    # ── Chat input ────────────────────────────────────────────────────
    user_input = st.chat_input(
        "Ask a question about your research papers...",
        key="chat_input",
    )

    if user_input:
        # Add user message
        st.session_state["messages"].append({
            "role": "user", "content": user_input,
        })
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate response
        with st.chat_message("assistant"):
            _handle_query(user_input, orchestrator)


def _handle_query(query: str, orchestrator):
    """Process a query through the orchestrator and display results."""

    # Check if indexes are loaded
    if not orchestrator.indexing_agent or not orchestrator.indexing_agent.is_loaded:
        ingest_err = st.session_state.get("last_ingest_error", "")
        if ingest_err:
            msg = f"No documents are indexed yet. {ingest_err}"
        else:
            msg = "Please upload valid (non-empty) PDF documents and click Process Documents first."
        st.warning(msg)
        st.session_state["messages"].append({
            "role": "assistant",
            "content": msg,
        })
        return

    with st.spinner("Searching and analyzing..."):
        try:
            response, validation, results, attribution = orchestrator.query(query)
        except Exception as e:
            error_msg = str(e)
            status_code = getattr(e, "status_code", None)

            # ── 413: Request too large ────────────────────────────────
            if status_code == 413 or "413" in error_msg:
                st.error(
                    "**Request Too Large** — The retrieved context exceeded "
                    "the model's input limit.\n\n"
                    "**Try one of these:**\n"
                    "- Ask a more specific or narrower question\n"
                    "- Upload shorter / less dense documents\n"
                )
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": "The query produced too much context for the model. "
                               "Please try a more specific question.",
                })
                return

            # ── 401: Authentication error ─────────────────────────────
            if status_code == 401 or "401" in error_msg:
                st.error(
                    "**Authentication Failed** — Your Groq API key appears "
                    "invalid or expired.\n\n"
                    "Check `GROQ_API_KEY` in your `.env` file and restart the app."
                )
                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": "API authentication failed. Please verify your "
                               "GROQ_API_KEY in the .env file.",
                })
                return

            # ── Generic fallback ──────────────────────────────────────
            st.error(f"Error: {e}")
            st.session_state["messages"].append({
                "role": "assistant",
                "content": f"Error processing query: {e}",
            })
            return

    # ── Display answer ────────────────────────────────────────────────
    # Use the cited answer if attribution is available
    display_answer = response.answer
    if attribution and attribution.cited_answer:
        display_answer = attribution.cited_answer

    st.markdown(display_answer)

    extra = {
        "response": response,
        "validation": validation,
        "results": results,
        "attribution": attribution,
    }
    _render_extras(extra)

    # ── Log activity ─────────────────────────────────────────────────
    user = st.session_state.get("authenticated_user")
    if user:
        papers = ", ".join(sorted({r.chunk.doc_filename for r in results})) if results else ""
        log_activity(
            user_id=user["id"],
            agent_name="Q&A Agent",
            query_text=query,
            description=f"Chat query — {len(results)} chunks retrieved",
            papers_referenced=papers,
        )

    # Save to history
    st.session_state["messages"].append({
        "role": "assistant",
        "content": display_answer,
        "extra": extra,
    })


def _render_extras(extra: dict):
    """Render validation badge, reasoning trace, and source citations."""

    response: GeneratedResponse = extra.get("response")
    validation: ValidationReport = extra.get("validation")
    results: list[SearchResult] = extra.get("results", [])

    if not response:
        return

    # ── Faithfulness & Confidence Badges ──────────────────────────────
    render_validation_badges(validation)

    # ── Reasoning Trace ───────────────────────────────────────────────
    if response.reasoning_steps:
        with st.expander("Reasoning Trace", expanded=False):
            for step in response.reasoning_steps:
                st.markdown(
                    f'<div class="glass-panel" style="padding:0.6rem; margin-bottom:0.4rem;">'
                    f'<span style="color:#00D2FF; font-weight:600;">Step {step.step_num}:</span> '
                    f'<span style="color:#34D399;">{step.action}</span><br>'
                    f'<span style="color:#A0AEC0; font-size:0.85rem;">{step.detail}</span>'
                    f'{"<br><span style=color:#64748B;font-size:0.75rem;font-family:Consolas,monospace;>⏱ " + f"{step.duration_ms:.0f}ms</span>" if step.duration_ms else ""}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ── Source Citations ──────────────────────────────────────────────
    if results:
        with st.expander(f"Sources ({len(results)} chunks)", expanded=False):
            for i, r in enumerate(results[:5]):
                c = r.chunk
                source_color = {
                    "hybrid": "#00D2FF",
                    "semantic": "#34D399",
                    "keyword": "#FBBF24",
                }.get(r.source, "#64748B")

                st.markdown(
                    f'<div class="glass-panel" style="padding:0.8rem;">'
                    f'<div style="display:flex; justify-content:space-between; '
                    f'margin-bottom:0.4rem;">'
                    f'<span style="color:#FAFAFA; font-weight:500;">'
                    f'{c.doc_filename} — p.{c.page_num + 1}</span>'
                    f'<span style="color:{source_color}; font-size:0.8rem; '
                    f'font-family: Consolas, monospace;">'
                    f'{r.source} · rank #{r.rank}</span>'
                    f'</div>'
                    f'<p style="color:#A0AEC0; font-size:0.85rem; margin:0;">'
                    f'{c.text[:300]}{"..." if len(c.text) > 300 else ""}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ── Reference List ────────────────────────────────────────────────
    try:
        attribution = extra.get("attribution")
        if attribution and hasattr(attribution, 'reference_list') and attribution.reference_list:
            from agents.synthesis.citation_agent import CitationFormatter
            with st.expander(
                f"References ({len(attribution.reference_list)})",
                expanded=False,
            ):
                st.markdown(
                    CitationFormatter.render_reference_list_html(
                        attribution.reference_list,
                    ),
                    unsafe_allow_html=True,
                )
    except Exception:
        pass
