"""
ui/compare_view.py — Cross-Disciplinary Research Comparison Panel

Dedicated view for comparing multiple research papers across diverse
healthcare domains. Dynamically adapts comparison framework to study
types (RCTs, cohort studies, AI/computational, diagnostic, meta-analyses).
"""

import streamlit as st
from core.models import GeneratedResponse
from database import log_activity
from ui.styles import render_validation_badges


def render_compare_view(orchestrator):
    """Render the dedicated comparison panel."""

    st.markdown(
        '<h2 style="color: #00D2FF; font-weight:800; letter-spacing:-0.3px;">Research Comparison</h2>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p style="color: #A0AEC0; font-size: 0.9rem; margin-bottom: 1.5rem;">'
        'Compare multiple research papers across healthcare domains. '
        'The agent dynamically adapts its comparison framework to each paper\'s '
        'study design (clinical trials, cohort studies, AI/ML, diagnostic accuracy, meta-analyses).'
        '</p>',
        unsafe_allow_html=True,
    )

    # ── Check if documents are loaded ─────────────────────────────────
    if not orchestrator.indexing_agent or not orchestrator.indexing_agent.is_loaded:
        st.info(
            "**Upload and process at least 2 documents** using the sidebar, "
            "then come back here to compare them."
        )
        return

    # ── Comparison controls ───────────────────────────────────────────
    col1, col2 = st.columns([3, 1])

    with col1:
        compare_query = st.text_input(
            "Comparison focus",
            placeholder="e.g., 'Compare methodologies and results' or 'Compare treatment outcomes'",
            key="compare_query_input",
            label_visibility="collapsed",
        )

    with col2:
        compare_btn = st.button(
            "Compare Papers",
            key="compare_papers_btn",
            type="primary",
            use_container_width=True,
        )

    # ── Generate comparison ───────────────────────────────────────────
    if compare_btn:
        query = compare_query.strip() if compare_query.strip() else "Compare the uploaded research papers"
        _generate_comparison(query, orchestrator)

    # ── Display stored comparison ─────────────────────────────────────
    if "paper_comparison" in st.session_state and not compare_btn:
        _display_comparison(st.session_state["paper_comparison"])


def _generate_comparison(query: str, orchestrator):
    """Run the comparison pipeline and display results."""

    with st.spinner("Analyzing papers and generating cross-disciplinary comparison..."):
        try:
            # Force the compare intent by prepending the keyword
            if "compar" not in query.lower():
                query = f"Compare: {query}"

            response, validation, results, attribution = orchestrator.query(
                query, intent_override="compare"
            )
        except Exception as e:
            error_msg = str(e)
            status_code = getattr(e, "status_code", None)

            if status_code == 413 or "413" in error_msg:
                st.error(
                    "**Request Too Large** — The combined paper content exceeded "
                    "the model's input limit. Try a more focused comparison query."
                )
                return

            if status_code == 401 or "401" in error_msg:
                st.error(
                    "**Authentication Failed** — Check your `GROQ_API_KEY` "
                    "in the `.env` file."
                )
                return

            st.error(f"Error generating comparison: {e}")
            return

    # Store comparison in session state
    comparison_data = {
        "response": response,
        "validation": validation,
        "results": results,
        "attribution": attribution,
    }
    st.session_state["paper_comparison"] = comparison_data

    # ── Log activity ─────────────────────────────────────────────────
    user = st.session_state.get("authenticated_user")
    if user:
        papers = ", ".join(sorted({r.chunk.doc_filename for r in results})) if results else ""
        log_activity(
            user_id=user["id"],
            agent_name="Comparison Agent",
            query_text=query,
            description=f"Multi-paper comparison — {len(results)} chunks from {len({r.chunk.doc_filename for r in results})} papers",
            papers_referenced=papers,
        )

    _display_comparison(comparison_data)


def _display_comparison(comparison_data: dict):
    """Display the structured comparison content."""

    response: GeneratedResponse = comparison_data.get("response")
    validation = comparison_data.get("validation")
    results = comparison_data.get("results", [])

    if not response:
        return

    # ── Faithfulness & Confidence Badges ──────────────────────────────
    render_validation_badges(validation)

    # ── Show which papers were included & detect duplicate content ────
    if results:
        from collections import defaultdict
        import hashlib

        doc_counts: dict[str, int] = defaultdict(int)
        doc_hashes: dict[str, set[str]] = defaultdict(set)
        for r in results:
            doc_counts[r.chunk.doc_filename] += 1
            doc_hashes[r.chunk.doc_filename].add(
                hashlib.md5(r.chunk.text[:500].encode("utf-8", errors="ignore")).hexdigest()
            )

        papers_list = ", ".join(
            f"**Paper {i}**: `{name}` ({cnt} chunks)"
            for i, (name, cnt) in enumerate(doc_counts.items(), 1)
        )
        st.caption(f"Included in comparison — {papers_list}")

        # Warn if two uploaded files share identical chunk content
        names = list(doc_hashes.keys())
        reported_pairs: list[tuple[str, str]] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if doc_hashes[names[i]] & doc_hashes[names[j]]:
                    reported_pairs.append((names[i], names[j]))
        for n1, n2 in reported_pairs:
            st.warning(
                f"Duplicate document content detected: `{n1}` and `{n2}` "
                "appear to contain the exact same paper."
            )

    # ── Comparison Content ────────────────────────────────────────────
    st.markdown(
        '<div style="background: #1A1C23; '
        'border: 1px solid #2D3748; border-radius: 10px; '
        'padding: 1.5rem; margin-bottom: 1.5rem;">',
        unsafe_allow_html=True,
    )
    st.markdown(response.answer)
    st.markdown('</div>', unsafe_allow_html=True)
