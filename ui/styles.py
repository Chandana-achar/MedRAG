"""
ui/styles.py — Dark-Mode Clinical Design System CSS Injection

Dark clinical SaaS interface:
  - Dark background: #0E1117, card surfaces: #1A1C23
  - Cyan accent (#00D2FF) for highlights
  - Clean typography with Inter / system sans-serif
  - Button-style navigation tabs
"""

import streamlit as st


def inject_styles():
    """Inject the dark-mode design system CSS into the Streamlit page."""
    st.markdown(_CSS, unsafe_allow_html=True)


def _score_tier(score: float) -> tuple[str, str]:
    """Return (css_class, label) for a 0.0–1.0 validation score."""
    if score >= 0.75:
        return "confidence-high", "High"
    if score >= 0.50:
        return "confidence-medium", "Medium"
    return "confidence-low", "Low"


def render_validation_badges(validation) -> None:
    """Render faithfulness score and confidence score badges (plus optional notes)."""
    if validation is None:
        return

    faith = float(getattr(validation, "faithfulness_score", 0.0) or 0.0)
    conf = float(getattr(validation, "final_confidence", 0.0) or 0.0)
    total_claims = int(getattr(validation, "total_claims", 0) or 0)
    faithful_claims = int(getattr(validation, "faithful_claims", 0) or 0)
    notes = getattr(validation, "reflection_notes", None) or []

    conf_cls, conf_tier = _score_tier(conf)

    if total_claims > 0:
        faith_cls, faith_tier = _score_tier(faith)
        faith_html = (
            f'<span class="confidence-badge {faith_cls}">'
            f'Faithfulness: {faith:.0%} '
            f'<span style="opacity:0.75; margin-left:6px; font-weight:500;">'
            f'({faithful_claims}/{total_claims} claims · {faith_tier})</span>'
            f'</span>'
        )
    else:
        faith_html = (
            '<span class="confidence-badge" '
            'style="background:rgba(100,116,139,0.15); color:#A0AEC0; '
            'border:1px solid #374151;">'
            'Faithfulness: N/A</span>'
        )

    conf_html = (
        f'<span class="confidence-badge {conf_cls}">'
        f'Confidence: {conf:.0%} '
        f'<span style="opacity:0.75; margin-left:6px; font-weight:500;">'
        f'({conf_tier})</span>'
        f'</span>'
    )

    st.markdown(
        f'<div style="display:flex; flex-wrap:wrap; gap:0.6rem; '
        f'margin:0.6rem 0 0.8rem 0;">'
        f'{faith_html}{conf_html}'
        f'</div>',
        unsafe_allow_html=True,
    )

    if notes:
        with st.expander("Validation Notes", expanded=False):
            for note in notes:
                st.markdown(f"- {note}")


_CSS = """
<style>
/* ── Root Design Tokens ──────────────────────────────────────── */
:root {
    --bg-main: #0E1117;
    --bg-card: #1A1C23;
    --bg-card-hover: #22252E;
    --cyan: #00D2FF;
    --cyan-dim: rgba(0, 210, 255, 0.15);
    --cyan-border: rgba(0, 210, 255, 0.3);
    --green: #34D399;
    --green-dim: rgba(52, 211, 153, 0.12);
    --yellow: #FBBF24;
    --yellow-dim: rgba(251, 191, 36, 0.12);
    --red: #F87171;
    --red-dim: rgba(248, 113, 113, 0.12);
    --text-primary: #FAFAFA;
    --text-secondary: #A0AEC0;
    --text-muted: #64748B;
    --border: #2D3748;
    --border-light: #374151;
    --radius-sm: 6px;
    --radius-md: 8px;
    --radius-lg: 10px;
    --transition: 150ms ease;
}

/* ── Global ───────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: var(--text-primary);
}

.stApp {
    background: var(--bg-main) !important;
}

[data-testid="stAppViewContainer"] {
    background: var(--bg-main) !important;
}

[data-testid="stHeader"] {
    background: var(--bg-main) !important;
}

/* ── Hide Streamlit Chrome ────────────────────────────────────── */
header[data-testid="stHeader"] { display: none !important; }
#MainMenu { display: none !important; }
footer { display: none !important; }
[data-testid="stDecoration"] { display: none !important; }
.stDeployButton { display: none !important; }
div[data-testid="stStatusWidget"] { display: none !important; }

/* Keep sidebar toggle visible */
button[data-testid="stSidebarCollapseButton"],
button[kind="headerNoPadding"] {
    display: flex !important;
    position: fixed;
    top: 0.5rem;
    left: 0.5rem;
    z-index: 999;
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-sm) !important;
    color: var(--text-secondary) !important;
}

/* ── Glass Panel Cards ───────────────────────────────────────── */
.glass-panel {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: border-color var(--transition);
}

.glass-panel:hover {
    border-color: var(--border-light);
}

/* ── Card Variants ───────────────────────────────────────────── */
.glass-panel-cyan {
    background: var(--bg-card);
    border: 1px solid var(--cyan-border);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.glass-panel-green {
    background: var(--bg-card);
    border: 1px solid rgba(52, 211, 153, 0.25);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    margin-bottom: 1rem;
}

/* ── Sidebar ──────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: var(--text-primary) !important;
}

/* ── Status Indicators ────────────────────────────────────────── */
.status-idle    { color: #64748B; }
.status-running { color: var(--cyan); animation: statusPulse 1.5s ease-in-out infinite; }
.status-done    { color: var(--green); }
.status-error   { color: var(--red); }

@keyframes statusPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.4; transform: scale(1.3); }
}

.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

.status-badge-idle    { background: rgba(100,116,139,0.15); color: #64748B; }
.status-badge-running { background: var(--cyan-dim); color: var(--cyan); }
.status-badge-done    { background: var(--green-dim); color: var(--green); }
.status-badge-error   { background: var(--red-dim); color: var(--red); }

/* ── Confidence Badge ─────────────────────────────────────────── */
.confidence-high   { background: var(--green-dim); color: var(--green); border: 1px solid rgba(52,211,153,0.3); }
.confidence-medium { background: var(--yellow-dim); color: var(--yellow); border: 1px solid rgba(251,191,36,0.3); }
.confidence-low    { background: var(--red-dim); color: var(--red); border: 1px solid rgba(248,113,113,0.3); }

.confidence-badge {
    display: inline-flex;
    align-items: center;
    padding: 6px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
}

/* ══════════════════════════════════════════════════════════════════
   CUSTOM NAV BAR — FULL-WIDTH BUTTON NAVIGATION
   ══════════════════════════════════════════════════════════════════ */

/* Hide any residual st.tabs elements */
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* ── Buttons ──────────────────────────────────────────────────── */
.stButton > button {
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    padding: 0.5rem 1.5rem !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    transition: all var(--transition) !important;
}

.stButton > button:hover {
    background: var(--bg-card-hover) !important;
    border-color: var(--cyan) !important;
    color: var(--cyan) !important;
    transform: none !important;
}

/* Primary button variant */
.stButton > button[kind="primary"],
.stFormSubmitButton > button {
    background: var(--cyan) !important;
    border: 1px solid var(--cyan) !important;
    color: #0E1117 !important;
    font-weight: 700 !important;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button:hover {
    background: #00B8E6 !important;
    border-color: #00B8E6 !important;
}

/* ── Chat Messages ────────────────────────────────────────────── */
[data-testid="stChatMessage"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border);
    border-radius: var(--radius-lg);
    margin-bottom: 0.5rem;
}

/* ── Chat Input ───────────────────────────────────────────────── */
[data-testid="stChatInput"] {
    border-color: var(--border) !important;
}

/* ── Expanders ────────────────────────────────────────────────── */
.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

details[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    background: var(--bg-card) !important;
}

/* ── Scrollbar ────────────────────────────────────────────────── */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: transparent;
}
::-webkit-scrollbar-thumb {
    background: var(--border);
    border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover {
    background: var(--text-muted);
}

/* ── Metric Cards ─────────────────────────────────────────────── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius-md);
    padding: 1rem 1.2rem;
    text-align: center;
}

.metric-card .metric-value {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--cyan);
}

.metric-card .metric-label {
    font-size: 0.65rem;
    color: var(--text-muted);
    margin-top: 4px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    font-weight: 600;
    white-space: normal;
    overflow: visible;
    word-break: break-word;
}

/* Compact metric cards inside narrow sidebar columns */
[data-testid="stSidebar"] .metric-card {
    padding: 0.65rem 0.25rem;
}

[data-testid="stSidebar"] .metric-card .metric-value {
    font-size: 1.4rem;
}

[data-testid="stSidebar"] .metric-card .metric-label {
    font-size: 0.58rem;
    letter-spacing: 0.2px;
    white-space: nowrap;
}

/* ── File uploader ────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed var(--border) !important;
    border-radius: var(--radius-md) !important;
    background: var(--bg-main) !important;
}

[data-testid="stFileUploader"]:hover {
    border-color: var(--cyan) !important;
}

/* ── Progress bar ─────────────────────────────────────────────── */
.stProgress > div > div {
    background: linear-gradient(90deg, var(--cyan), #00B8E6) !important;
    border-radius: var(--radius-sm);
}

/* ── Citation inline references ──────────────────────────────── */
.citation-ref {
    color: var(--cyan);
    font-weight: 600;
    font-size: 0.85em;
    cursor: default;
}

/* ── Reference list ──────────────────────────────────────────── */
.reference-list {
    border-top: 1px solid var(--border);
    padding-top: 0.8rem;
    margin-top: 0.5rem;
}
.reference-list p {
    color: var(--text-secondary);
    font-size: 0.82rem;
    margin: 0.3rem 0;
    line-height: 1.6;
}

/* ── Attribution status badges ───────────────────────────────── */
.attr-supported {
    background: var(--green-dim);
    border-left: 3px solid var(--green);
}
.attr-partial {
    background: var(--yellow-dim);
    border-left: 3px solid var(--yellow);
}
.attr-unsupported {
    background: var(--red-dim);
    border-left: 3px solid var(--red);
}
.attr-insufficient {
    background: rgba(100,116,139,0.1);
    border-left: 3px solid #64748B;
}
.attr-card {
    border-radius: var(--radius-md);
    padding: 0.6rem 0.8rem;
    margin-bottom: 0.5rem;
}

/* ── DataFrames / Tables ──────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
}

/* ── Text inputs ──────────────────────────────────────────────── */
.stTextInput > div > div > input {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
    font-size: 0.9rem !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 3px var(--cyan-dim) !important;
}

/* ── Select boxes ─────────────────────────────────────────────── */
.stSelectbox > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
}

/* ── Dividers ─────────────────────────────────────────────────── */
hr {
    border-color: var(--border) !important;
}

/* ── Agent Status Grid ────────────────────────────────────────── */
.agent-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 3px;
}

.agent-pill {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 5px 8px;
    border-radius: var(--radius-sm);
    background: transparent;
    border: 1px solid transparent;
    transition: all var(--transition);
    font-size: 0.72rem;
    color: var(--text-secondary);
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
}

.agent-pill:hover {
    background: rgba(0,210,255,0.05);
    border-color: var(--border);
}

.agent-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-idle    { background: #475569; }
.dot-running { background: var(--cyan); animation: dotPulse 1.5s ease-in-out infinite; }
.dot-done    { background: var(--green); }
.dot-error   { background: var(--red); }

@keyframes dotPulse {
    0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(0,210,255,0.3); }
    50%      { opacity: 0.6; box-shadow: 0 0 0 4px rgba(0,210,255,0); }
}

/* ── Sidebar Upload Section ───────────────────────────────────── */
.upload-label {
    font-size: 0.72rem;
    color: var(--text-muted);
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 0.4rem;
}

/* ── Monospace for telemetry ──────────────────────────────────── */
.mono {
    font-family: 'Fira Code', 'Consolas', monospace !important;
}

/* ── Section headers ──────────────────────────────────────────── */
.section-label {
    font-size: 0.68rem;
    color: var(--text-muted);
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    margin: 1rem 0 0.5rem 0;
}

/* ── Toast & Spinner ──────────────────────────────────────────── */
[data-testid="stToast"] {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

/* ── Multiselect ──────────────────────────────────────────────── */
.stMultiSelect > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-md) !important;
}

/* ── Markdown body text legibility ───────────────────────────── */
.stMarkdown p, .stMarkdown li {
    color: var(--text-primary);
    line-height: 1.65;
}

.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    color: var(--text-primary) !important;
    font-weight: 700;
}

/* ── Tables inside markdown ──────────────────────────────────── */
.stMarkdown table {
    border-collapse: collapse;
    width: 100%;
    display: block;
    overflow-x: auto;
}
.stMarkdown table th {
    background: var(--cyan-dim) !important;
    color: var(--cyan) !important;
    font-weight: 600;
    font-size: 0.8rem;
    padding: 8px 10px;
    border: 1px solid var(--border) !important;
    text-align: left;
    white-space: nowrap;
}
.stMarkdown table td {
    padding: 7px 10px;
    border: 1px solid var(--border) !important;
    font-size: 0.82rem;
    color: var(--text-primary);
    vertical-align: top;
    min-width: 140px;
}
.stMarkdown table tr:hover td {
    background: rgba(0,210,255,0.04);
}

</style>
"""
