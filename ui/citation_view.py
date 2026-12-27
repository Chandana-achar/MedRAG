"""
ui/citation_view.py — Citation, Attribution & Reference Management View

Dedicated UI tab that provides:
  - Citation registry overview (all uploaded documents with [N] numbering)
  - Per-document bibliographic metadata cards
  - Full reference list formatted as a bibliography
  - Claim attribution analysis for the most recent query
  - Session-level citation statistics
"""

import streamlit as st


def render_citation_view(orchestrator):
    """Render the dedicated Citation & Reference Management tab."""

    st.markdown(
        '<h2 style="color: #00D2FF; font-weight:800; letter-spacing:-0.3px;">Citation & Reference Management</h2>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p style="color: #A0AEC0; font-size: 0.9rem; margin-bottom: 1.5rem;">'
        'Stable citation-wise document registry, bibliographic metadata, '
        'and claim-to-source attribution analysis.</p>',
        unsafe_allow_html=True,
    )

    # ── Get citation registry from session state ──────────────────────
    registry = st.session_state.get("citation_registry")

    if not registry or registry.size == 0:
        st.markdown(
            '<div class="glass-panel" style="text-align:center; padding:3rem;">'
            '<p style="color:#64748B; font-size:1.1rem;">No documents registered yet</p>'
            '<p style="color:#64748B; font-size:0.85rem;">'
            'Upload and process research papers from the sidebar to populate '
            'the citation registry.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    # ══════════════════════════════════════════════════════════════════
    #  SECTION 1: Citation Registry Overview
    # ══════════════════════════════════════════════════════════════════

    entries = registry.get_all()

    # Stats row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="glass-panel" style="text-align:center; padding:1.2rem;">'
            f'<p style="color:#00D2FF; font-size:2rem; font-weight:700; margin:0; '
            f'font-family: Consolas, monospace;">'
            f'{registry.size}</p>'
            f'<p style="color:#A0AEC0; font-size:0.8rem; margin:0;">Registered Papers</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col2:
        docs_with_doi = sum(1 for e in entries if e.bibliographic.doi)
        st.markdown(
            f'<div class="glass-panel" style="text-align:center; padding:1.2rem;">'
            f'<p style="color:#34D399; font-size:2rem; font-weight:700; margin:0; '
            f'font-family: Consolas, monospace;">'
            f'{docs_with_doi}</p>'
            f'<p style="color:#A0AEC0; font-size:0.8rem; margin:0;">With DOI</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col3:
        docs_with_year = sum(1 for e in entries if e.bibliographic.year)
        st.markdown(
            f'<div class="glass-panel" style="text-align:center; padding:1.2rem;">'
            f'<p style="color:#FBBF24; font-size:2rem; font-weight:700; margin:0; '
            f'font-family: Consolas, monospace;">'
            f'{docs_with_year}</p>'
            f'<p style="color:#A0AEC0; font-size:0.8rem; margin:0;">With Year</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("")  # spacer

    # ── Document Cards ────────────────────────────────────────────────
    st.markdown(
        '<h3 style="color:#00D2FF; font-size:1.1rem; margin-bottom:0.8rem;">'
        'Citation-Wise Document Registry</h3>',
        unsafe_allow_html=True,
    )

    from agents.synthesis.citation_agent import CitationRegistry

    for entry in entries:
        bib = entry.bibliographic

        citation_label = CitationRegistry.format_citation_label(entry)
        citation_text = CitationRegistry.format_citation_text(entry)

        # Build metadata rows
        meta_rows = []

        meta_rows.append(
            f'<span style="color:#A0AEC0;">Citation:</span> '
            f'<span style="color:#00D2FF; font-weight:600;">{citation_text}</span>'
        )

        if entry.authors:
            author_str = ", ".join(entry.authors[:5])
            if len(entry.authors) > 5:
                author_str += " et al."
            meta_rows.append(
                f'<span style="color:#A0AEC0;">Authors:</span> '
                f'<span style="color:#FAFAFA;">{author_str}</span>'
            )
        else:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">Authors:</span> '
                f'<span style="color:#64748B; font-style:italic;">'
                f'Not available in the uploaded document</span>'
            )

        if bib.journal:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">Journal:</span> '
                f'<span style="color:#FAFAFA;">{bib.journal}</span>'
            )
        else:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">Journal:</span> '
                f'<span style="color:#64748B; font-style:italic;">'
                f'Not available in the uploaded document</span>'
            )

        if bib.year:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">Year:</span> '
                f'<span style="color:#FAFAFA;">{bib.year}</span>'
            )
        else:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">Year:</span> '
                f'<span style="color:#64748B; font-style:italic;">'
                f'Not available in the uploaded document</span>'
            )

        if bib.doi:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">DOI:</span> '
                f'<span style="color:#00D2FF;">{bib.doi}</span>'
            )
        else:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">DOI:</span> '
                f'<span style="color:#64748B; font-style:italic;">'
                f'Not available in the uploaded document</span>'
            )

        vol_info = []
        if bib.volume:
            vol_info.append(f"Vol. {bib.volume}")
        if bib.issue:
            vol_info.append(f"Issue {bib.issue}")
        if bib.pages:
            vol_info.append(f"pp. {bib.pages}")
        if vol_info:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">Details:</span> '
                f'<span style="color:#FAFAFA;">{", ".join(vol_info)}</span>'
            )

        if bib.url:
            meta_rows.append(
                f'<span style="color:#A0AEC0;">URL:</span> '
                f'<span style="color:#00D2FF;">{bib.url}</span>'
            )

        meta_html = "<br>".join(meta_rows)

        st.markdown(
            f'<div class="glass-panel" style="padding:1.2rem; margin-bottom:0.8rem;">'
            f'<div style="display:flex; justify-content:space-between; '
            f'align-items:flex-start; margin-bottom:0.6rem;">'
            f'<div>'
            f'<span style="background:#00D2FF; '
            f'color:#0E1117; font-weight:700; padding:4px 12px; border-radius:6px; '
            f'font-size:0.85rem; margin-right:0.6rem;">{citation_label}</span>'
            f'<span style="color:#FAFAFA; font-weight:600; font-size:1rem;">'
            f'{entry.title}</span>'
            f'</div>'
            f'</div>'
            f'<div style="color:#64748B; font-size:0.8rem; margin-bottom:0.5rem; '
            f'font-family: Consolas, monospace;">'
            f'{entry.filename}</div>'
            f'<div style="font-size:0.85rem; line-height:1.7;">{meta_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # ══════════════════════════════════════════════════════════════════
    #  SECTION 2: Formatted Reference List / Bibliography
    # ══════════════════════════════════════════════════════════════════

    st.markdown(
        '<h3 style="color:#00D2FF; font-size:1.1rem; margin-top:1.5rem; '
        'margin-bottom:0.8rem;">'
        'Formatted Bibliography</h3>',
        unsafe_allow_html=True,
    )

    from agents.synthesis.citation_agent import CitationFormatter

    ref_html = CitationFormatter.render_reference_list_html(entries)
    if ref_html:
        st.markdown(
            f'<div class="glass-panel" style="padding:1.2rem;">{ref_html}</div>',
            unsafe_allow_html=True,
        )

