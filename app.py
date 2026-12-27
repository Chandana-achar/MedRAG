"""
app.py — Agentic Hybrid RAG Dashboard

Main Streamlit entry point. Orchestrates:
  - User authentication gate (login / sign-up)
  - Dark-mode clinical SaaS UI
  - Dynamic sidebar for uploads and agent monitoring
  - Multi-view tabs: Chat | Summary | Compare | Citations | Knowledge Graph | Analytics
  - Conditional Developer Portal (developer-only)
  - About Developers page (accessible to all)
  - Real-time agent status updates during processing
"""

import sys
import logging
from pathlib import Path

import streamlit as st

# ── Ensure project root is on sys.path ────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── Initialize database on first import ───────────────────────────────
from database import init_db
init_db()

# ── Clean stale data from previous sessions on fresh start ────────────
def _clean_stale_data():
    """Remove persisted indexes and graphs so each session starts clean."""
    stale_paths = [
        PROJECT_ROOT / "data" / "graphs" / "knowledge_graph.graphml",
        PROJECT_ROOT / "data" / "indexes" / "bm25.pkl",
        PROJECT_ROOT / "data" / "indexes" / "faiss.index",
        PROJECT_ROOT / "data" / "indexes" / "chunk_meta.json",
    ]
    # Also clean any FAISS index files
    faiss_dir = PROJECT_ROOT / "data" / "indexes"
    if faiss_dir.exists():
        for f in faiss_dir.glob("*.faiss"):
            stale_paths.append(f)
        for f in faiss_dir.glob("*.npy"):
            stale_paths.append(f)

    for p in stale_paths:
        try:
            if p.exists():
                p.unlink()
        except Exception:
            pass

# Only clean on first run of the process (not on every Streamlit rerun)
if "session_initialized" not in st.session_state:
    _clean_stale_data()
    st.session_state["session_initialized"] = True

from core.config import get_settings
from core.orchestrator import Orchestrator
from core.models import AgentStatus
from ui.styles import inject_styles
from ui.sidebar import render_sidebar, update_agent_status
from ui.auth_view import render_auth_view
from ui.chat_view import render_chat_view
from ui.summary_view import render_summary_view
from ui.compare_view import render_compare_view
from ui.citation_view import render_citation_view
from ui.graph_view import render_graph_view
from ui.analytics_view import render_analytics_view
from ui.developer_view import render_developer_view
from ui.about_developers_view import render_about_developers_view
from database import is_developer

# ── Logging ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ── Page Config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="MEDRAG",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "MEDRAG — An Agent-Based Hybrid RAG System for Exploring Healthcare Research Papers",
    },
)


# ══════════════════════════════════════════════════════════════════════
#  AUTHENTICATION GATE
# ══════════════════════════════════════════════════════════════════════

if not st.session_state.get("authenticated_user"):
    # Show login / sign-up — nothing else renders
    render_auth_view()
    st.stop()


# ══════════════════════════════════════════════════════════════════════
#  AUTHENTICATED WORKSPACE (all original logic preserved below)
# ══════════════════════════════════════════════════════════════════════

# ── Inject Styles ─────────────────────────────────────────────────────
inject_styles()


# ── Initialize Orchestrator ───────────────────────────────────────────

def _get_orchestrator() -> Orchestrator:
    """Get or create the session orchestrator."""
    if "orchestrator" not in st.session_state:
        st.session_state["orchestrator"] = Orchestrator(
            on_status=update_agent_status,
        )

    # Initialize citation registry (persists across reruns)
    if "citation_registry" not in st.session_state:
        from agents.synthesis.citation_agent import CitationRegistry
        st.session_state["citation_registry"] = CitationRegistry()

    orch = st.session_state["orchestrator"]
    orch.set_citation_registry(st.session_state["citation_registry"])
    return orch


orchestrator = _get_orchestrator()


# ── Sidebar ───────────────────────────────────────────────────────────
render_sidebar()


# ── Handle Ingestion Trigger ──────────────────────────────────────────
if st.session_state.get("trigger_ingest"):
    st.session_state["trigger_ingest"] = False

    uploaded_files = st.session_state.get("uploaded_files", [])
    if uploaded_files:
        settings = get_settings()
        settings.upload_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: list[Path] = []
        empty_files: list[str] = []

        # Save non-empty uploaded files to disk (avoid overwriting valid files with 0 B)
        for uf in uploaded_files:
            uf.seek(0)
            data = uf.getvalue()
            safe_name = Path(uf.name).name
            if not data:
                empty_files.append(safe_name)
                logger.warning(f"Skipping empty uploaded file: {safe_name}")
                continue
            dest = settings.upload_dir / safe_name
            dest.write_bytes(data)
            saved_paths.append(dest)

        # Clear previous feedback
        st.session_state["last_ingest_error"] = ""
        st.session_state["last_ingest_warnings"] = []

        if not saved_paths:
            msg = (
                "All uploaded file(s) are empty (0.0B): "
                + ", ".join(empty_files)
                + ". Remove them in the sidebar and re-upload valid PDF files "
                "(ensure the files on disk are not empty or cloud-only placeholders)."
            )
            st.session_state["docs_count"] = 0
            st.session_state["chunks_count"] = 0
            st.session_state["entities_count"] = 0
            st.session_state["last_ingest_error"] = msg
            st.toast("Upload failed: all selected PDFs were empty (0.0B)", icon="⚠️")
            st.rerun()

        if empty_files:
            st.session_state["last_ingest_warnings"].append(
                "Skipped empty (0.0B) file(s): " + ", ".join(empty_files)
            )

        # Run ingestion pipeline
        with st.spinner("Processing documents..."):
            try:
                chunks = orchestrator.ingest(saved_paths)
                parsed_count = orchestrator.last_parsed_count
                st.session_state["docs_count"] = parsed_count
                st.session_state["chunks_count"] = len(chunks)
                st.session_state["entities_count"] = len(orchestrator.all_entities)
                if orchestrator.last_ingest_errors:
                    st.session_state["last_ingest_warnings"].extend(
                        orchestrator.last_ingest_errors
                    )
                if parsed_count == 0 or len(chunks) == 0:
                    st.session_state["entities_count"] = 0
                    err_detail = (
                        "; ".join(orchestrator.last_ingest_errors)
                        if orchestrator.last_ingest_errors
                        else "No text could be extracted from the uploaded PDF(s)."
                    )
                    st.session_state["last_ingest_error"] = (
                        f"Could not index documents: {err_detail}"
                    )
                    st.toast("No chunks indexed — check error details", icon="⚠️")
                else:
                    st.toast(
                        f"Processed {parsed_count} document(s) → {len(chunks)} chunks",
                        icon="✅",
                    )
            except Exception as e:
                st.session_state["last_ingest_error"] = f"Ingestion failed: {e}"
                logger.error(f"Ingestion error: {e}", exc_info=True)

        st.rerun()


# ── Persistent Ingestion Feedback ─────────────────────────────────────
if st.session_state.get("last_ingest_error"):
    st.error(st.session_state["last_ingest_error"])
for _warn in st.session_state.get("last_ingest_warnings", []):
    st.warning(_warn)


# ── Main Content Area ─────────────────────────────────────────────────

# Header
st.markdown(
    '<div style="text-align:center; margin-bottom:1.5rem;">'
    '<h1 style="color: #00D2FF; font-size: 2rem; margin-bottom:0; font-weight:800; '
    'letter-spacing:-0.5px;">MEDRAG</h1>'
    '<p style="color: #64748B; font-size:0.85rem; margin-top:0.3rem; '
    'letter-spacing:0.3px;">'
    'An Agent-Based Hybrid RAG System for Exploring Healthcare Research Papers'
    '</p></div>',
    unsafe_allow_html=True,
)

# ── Build tab list dynamically ────────────────────────────────────────
#  Custom button-based navigation bar (replaces st.tabs for full styling control)

user = st.session_state.get("authenticated_user", {})
user_is_dev = is_developer(user.get("email", ""))

tab_labels = [
    "Chat",
    "Summary",
    "Compare",
    "Citations",
    "Knowledge Graph",
    "Analytics",
    "About Developers",
]
if user_is_dev:
    tab_labels.append("Developer Portal")

# Initialize active tab
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = 0

# ── Custom Navigation Bar CSS ─────────────────────────────────────────
st.markdown("""
<style>
/* Navigation bar container */
div[data-testid="stHorizontalBlock"].nav-bar-container {
    width: 100% !important;
}

/* Nav button styling */
.nav-btn-active, .nav-btn-inactive {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 100%;
    padding: 14px 6px;
    border-radius: 8px;
    font-size: 1.1rem;
    font-weight: 600;
    cursor: pointer;
    text-align: center;
    white-space: nowrap;
    transition: all 150ms ease;
    border: none;
    letter-spacing: 0.3px;
}

.nav-btn-active {
    background: rgba(0, 210, 255, 0.15);
    color: #00D2FF;
    border: 2px solid #00D2FF;
    box-shadow: 0 0 15px rgba(0, 210, 255, 0.2);
}

.nav-btn-inactive {
    background: #1A1C23;
    color: #A0AEC0;
    border: 1px solid #2D3748;
}

.nav-btn-inactive:hover {
    background: #22252E;
    color: #FAFAFA;
    border-color: rgba(0, 210, 255, 0.3);
}

/* Make nav buttons fill their columns — allow text to show fully */
.stButton > button {
    width: 100% !important;
    padding: 10px 6px !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    letter-spacing: 0.1px !important;
    border-radius: 8px !important;
    min-height: 44px !important;
    overflow: visible !important;
    text-overflow: unset !important;
}
</style>
""", unsafe_allow_html=True)

# ── Render Navigation Buttons ─────────────────────────────────────────
col_weights = [max(len(label), 6) + 2 for label in tab_labels]
nav_cols = st.columns(col_weights)
for i, (col, label) in enumerate(zip(nav_cols, tab_labels)):
    with col:
        is_active = (st.session_state["active_tab"] == i)
        if is_active:
            # Active tab — cyan style
            if st.button(label, key=f"nav_{i}", type="primary", use_container_width=True):
                pass  # Already on this tab
        else:
            # Inactive tab — dark style
            if st.button(label, key=f"nav_{i}", use_container_width=True):
                st.session_state["active_tab"] = i
                st.rerun()

st.markdown('<div style="margin-top: 0.5rem;"></div>', unsafe_allow_html=True)

# ── Render Active Tab Content ─────────────────────────────────────────
active = st.session_state["active_tab"]

if active == 0:
    render_chat_view(orchestrator)
elif active == 1:
    render_summary_view(orchestrator)
elif active == 2:
    render_compare_view(orchestrator)
elif active == 3:
    render_citation_view(orchestrator)
elif active == 4:
    render_graph_view(orchestrator)
elif active == 5:
    render_analytics_view(orchestrator)
elif active == 6:
    render_about_developers_view()
elif active == 7 and user_is_dev:
    render_developer_view()


# ── Footer ────────────────────────────────────────────────────────────
st.markdown(
    '<div style="text-align:center; margin-top:3rem; padding:1rem; '
    'border-top:1px solid #2D3748;">'
    '<p style="color:#64748B; font-size:0.72rem; letter-spacing:0.3px;">'
    'MEDRAG · FAISS + BM25 + LLaMA 3 via Groq · '
    'Built with Streamlit</p></div>',
    unsafe_allow_html=True,
)
