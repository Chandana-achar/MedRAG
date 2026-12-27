"""
ui/auth_view.py — Dark-Mode Login / Sign-Up Page

Renders a full-page authentication form with:
  - Dark background with subtle cyan accents
  - Centered card with cyan avatar badge
  - Clean tab switcher: active tab highlighted, inactive muted
  - Dark form inputs
  - Remember-me & Forgot Password row (login only)
  - Bold full-width LOGIN / CREATE ACCOUNT button
"""

import streamlit as st
from database import create_user, authenticate_user
import re


# ══════════════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════════════

_AUTH_CSS = """
<style>
/* ── Full-page background ──────────────────────────────────────── */
.stApp {
    background: #0E1117 !important;
}

/* Subtle accent shapes */
.auth-bg-orbs {
    position: fixed; inset: 0; z-index: 0;
    pointer-events: none; overflow: hidden;
}
.auth-bg-orbs::before {
    content: ''; position: absolute;
    width: 500px; height: 500px; top: -180px; right: -120px;
    background: radial-gradient(circle, rgba(0,210,255,0.06) 0%, transparent 70%);
    border-radius: 50%; filter: blur(60px);
}
.auth-bg-orbs::after {
    content: ''; position: absolute;
    width: 400px; height: 400px; bottom: -140px; left: -100px;
    background: radial-gradient(circle, rgba(0,210,255,0.04) 0%, transparent 70%);
    border-radius: 50%; filter: blur(60px);
}

/* ── Hide Streamlit chrome ──────────────────────────────────────── */
header[data-testid="stHeader"],
[data-testid="stSidebar"],
footer, #MainMenu { display: none !important; }
[data-testid="stAppViewBlockContainer"] {
    padding-top: 2rem !important;
}

/* ── Wrapper ────────────────────────────────────────────────────── */
.auth-wrapper {
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    min-height: 85vh; position: relative; z-index: 1;
}

/* ── Avatar ─────────────────────────────────────────────────────── */
.auth-avatar {
    width: 76px; height: 76px; border-radius: 50%;
    background: #00D2FF;
    border: 3px solid rgba(0,210,255,0.2);
    display: flex; align-items: center; justify-content: center;
    margin: 0 auto 1.2rem auto;
    box-shadow: 0 4px 16px rgba(0,210,255,0.2);
}
.auth-avatar svg { width: 34px; height: 34px; fill: rgba(14,17,23,0.85); }

/* ── Brand ──────────────────────────────────────────────────────── */
.auth-brand { text-align: center; margin-bottom: 1.5rem; }
.auth-brand-logo {
    font-weight: 800;
    font-size: 1.9rem; letter-spacing: -0.5px;
    color: #00D2FF; margin: 0;
}
.auth-brand-sub {
    font-size: 0.85rem;
    color: #64748B; margin-top: 0.3rem;
    font-weight: 400; letter-spacing: 0.3px;
}

/* ══════════════════════════════════════════════════════════════════
   TAB SWITCHER — active vs inactive button styles
   ══════════════════════════════════════════════════════════════════ */

/* Active tab: cyan filled */
.tab-active .stButton > button {
    background: #00D2FF !important;
    color: #0E1117 !important;
    border: 1px solid #00D2FF !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.8px !important;
    text-transform: uppercase !important;
    padding: 0.6rem 0 !important;
    box-shadow: 0 2px 8px rgba(0,210,255,0.2) !important;
    cursor: default !important;
}
.tab-active .stButton > button:hover {
    transform: none !important;
    box-shadow: 0 2px 8px rgba(0,210,255,0.2) !important;
}

/* Inactive tab: ghost outline */
.tab-inactive .stButton > button {
    background: transparent !important;
    color: #64748B !important;
    border: 1px solid #2D3748 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.8px !important;
    text-transform: uppercase !important;
    padding: 0.6rem 0 !important;
    box-shadow: none !important;
    cursor: pointer !important;
}
.tab-inactive .stButton > button:hover {
    color: #FAFAFA !important;
    border-color: #00D2FF !important;
    background: rgba(0,210,255,0.05) !important;
    transform: none !important;
    box-shadow: none !important;
}

/* ── Messages ───────────────────────────────────────────────────── */
.auth-error {
    background: rgba(248,113,113,0.08); border: 1px solid rgba(248,113,113,0.25);
    color: #F87171; border-radius: 8px; padding: 0.55rem 0.9rem;
    font-size: 0.82rem; margin-bottom: 1rem;
}
.auth-success {
    background: rgba(52,211,153,0.08); border: 1px solid rgba(52,211,153,0.25);
    color: #34D399; border-radius: 8px; padding: 0.55rem 0.9rem;
    font-size: 0.82rem; margin-bottom: 1rem;
}

/* ── Form inputs ────────────────────────────────────────────────── */
.auth-wrapper .stTextInput > div > div > input,
.auth-wrapper .stSelectbox > div > div {
    background: #1A1C23 !important;
    border: 1px solid #2D3748 !important;
    border-radius: 8px !important;
    padding: 0.65rem 0.85rem !important;
    font-size: 0.9rem !important;
    color: #FAFAFA !important;
    transition: all 150ms ease !important;
}
.auth-wrapper .stTextInput > div > div > input::placeholder {
    color: #64748B !important;
}
.auth-wrapper .stTextInput > div > div > input:focus {
    border-color: #00D2FF !important;
    box-shadow: 0 0 0 3px rgba(0,210,255,0.1) !important;
}
.auth-wrapper .stSelectbox > div > div { color: #FAFAFA !important; }

.auth-wrapper .stTextInput > label,
.auth-wrapper .stSelectbox > label {
    font-weight: 600 !important; font-size: 0.78rem !important;
    color: #A0AEC0 !important;
    text-transform: uppercase !important; letter-spacing: 0.8px !important;
    margin-bottom: 0.3rem !important;
}

/* ── Submit button ──────────────────────────────────────────────── */
.auth-wrapper .stFormSubmitButton > button {
    background: #00D2FF !important;
    color: #0E1117 !important;
    border: 1px solid #00D2FF !important;
    border-radius: 8px !important;
    padding: 0.7rem 2rem !important;
    font-weight: 700 !important; font-size: 0.88rem !important;
    letter-spacing: 1.2px !important; text-transform: uppercase !important;
    box-shadow: 0 2px 8px rgba(0,210,255,0.2) !important;
    transition: all 150ms ease !important; cursor: pointer !important;
}
.auth-wrapper .stFormSubmitButton > button:hover {
    background: #00B8E6 !important;
    box-shadow: 0 4px 14px rgba(0,210,255,0.25) !important;
    transform: none !important;
}

/* ── Remember / Forgot ──────────────────────────────────────────── */
.auth-meta-row {
    display: flex; justify-content: space-between; align-items: center;
    margin: 0.3rem 0 1rem 0; font-size: 0.78rem;
}
.auth-meta-row .remember { color: #64748B; }
.auth-meta-row .forgot { color: #00D2FF; cursor: pointer; font-weight: 500; }
.auth-meta-row .forgot:hover { color: #00B8E6; text-decoration: underline; }

/* ── Footer ─────────────────────────────────────────────────────── */
.auth-footer {
    text-align: center; margin-top: 2rem;
    font-size: 0.72rem;
    color: #64748B; letter-spacing: 0.3px;
}
</style>
"""

_AVATAR_SVG = (
    '<svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M12 12c2.76 0 5-2.24 5-5s-2.24-5-5-5-5 2.24-5 5 2.24 5 5 5z'
    'm0 2c-3.33 0-10 1.67-10 5v2h20v-2c0-3.33-6.67-5-10-5z"/></svg>'
)


def _valid_email(email: str) -> bool:
    return bool(re.match(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$", email))


# ══════════════════════════════════════════════════════════════════════
#  MAIN RENDER
# ══════════════════════════════════════════════════════════════════════

def render_auth_view() -> bool:
    if st.session_state.get("authenticated_user"):
        return True

    st.markdown(_AUTH_CSS, unsafe_allow_html=True)
    st.markdown('<div class="auth-bg-orbs"></div>', unsafe_allow_html=True)

    if "auth_mode" not in st.session_state:
        st.session_state["auth_mode"] = "login"
    if "auth_error" not in st.session_state:
        st.session_state["auth_error"] = ""
    if "auth_success" not in st.session_state:
        st.session_state["auth_success"] = ""

    _sl, col, _sr = st.columns([1, 2, 1])

    with col:
        st.markdown('<div class="auth-wrapper">', unsafe_allow_html=True)

        # Avatar
        st.markdown(f'<div class="auth-avatar">{_AVATAR_SVG}</div>', unsafe_allow_html=True)

        # Brand
        st.markdown(
            '<div class="auth-brand">'
            '<p class="auth-brand-logo">MEDRAG</p>'
            '<p class="auth-brand-sub">Healthcare Research Intelligence</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        # ── Tab Switcher ──────────────────────────────────────────────
        is_login = st.session_state["auth_mode"] == "login"

        # Assign active/inactive CSS class per column
        login_cls = "tab-active" if is_login else "tab-inactive"
        signup_cls = "tab-inactive" if is_login else "tab-active"

        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown(f'<div class="{login_cls}">', unsafe_allow_html=True)
            if st.button("Login", key="tab_login", use_container_width=True):
                st.session_state["auth_mode"] = "login"
                st.session_state["auth_error"] = ""
                st.session_state["auth_success"] = ""
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        with tc2:
            st.markdown(f'<div class="{signup_cls}">', unsafe_allow_html=True)
            if st.button("Sign Up", key="tab_signup", use_container_width=True):
                st.session_state["auth_mode"] = "signup"
                st.session_state["auth_error"] = ""
                st.session_state["auth_success"] = ""
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        # Underline indicator
        if is_login:
            st.markdown(
                '<div style="display:flex; margin-bottom:1.2rem;">'
                '<div style="flex:1; border-bottom:2px solid #00D2FF;"></div>'
                '<div style="flex:1; border-bottom:2px solid #2D3748;"></div>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="display:flex; margin-bottom:1.2rem;">'
                '<div style="flex:1; border-bottom:2px solid #2D3748;"></div>'
                '<div style="flex:1; border-bottom:2px solid #00D2FF;"></div>'
                '</div>',
                unsafe_allow_html=True,
            )

        # ── Status messages ───────────────────────────────────────────
        if st.session_state["auth_error"]:
            st.markdown(
                f'<div class="auth-error">{st.session_state["auth_error"]}</div>',
                unsafe_allow_html=True,
            )
        if st.session_state["auth_success"]:
            st.markdown(
                f'<div class="auth-success">{st.session_state["auth_success"]}</div>',
                unsafe_allow_html=True,
            )

        # ── Form ──────────────────────────────────────────────────────
        if is_login:
            _render_login_form()
        else:
            _render_signup_form()

        # Footer
        st.markdown(
            '<div class="auth-footer">'
            'MEDRAG · FAISS + BM25 + LLaMA 3 via Groq · Built with Streamlit'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown('</div>', unsafe_allow_html=True)

    return False


# ══════════════════════════════════════════════════════════════════════
#  FORMS
# ══════════════════════════════════════════════════════════════════════

def _render_login_form():
    with st.form("login_form", clear_on_submit=False):
        email = st.text_input("Email ID", placeholder="you@university.edu", key="login_email")
        password = st.text_input("Password", type="password", placeholder="Enter your password", key="login_password")

        st.markdown(
            '<div class="auth-meta-row">'
            '<span class="remember">☐ Remember me</span>'
            '<span class="forgot">Forgot Password?</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        submitted = st.form_submit_button("LOGIN", use_container_width=True)

    if submitted:
        st.session_state["auth_error"] = ""
        st.session_state["auth_success"] = ""
        if not email or not password:
            st.session_state["auth_error"] = "Please fill in all fields."
            st.rerun(); return
        if not _valid_email(email):
            st.session_state["auth_error"] = "Please enter a valid email address."
            st.rerun(); return
        user = authenticate_user(email.strip().lower(), password)
        if user:
            st.session_state["authenticated_user"] = user
            st.session_state["auth_error"] = ""
            st.session_state["auth_success"] = ""
            st.rerun()
        else:
            st.session_state["auth_error"] = "Invalid email or password."
            st.rerun()


def _render_signup_form():
    with st.form("signup_form", clear_on_submit=False):
        name = st.text_input("Full Name", placeholder="Dr. Jane Smith", key="signup_name")
        email = st.text_input("Email ID", placeholder="you@university.edu", key="signup_email")
        password = st.text_input("Password", type="password", placeholder="Min 6 characters", key="signup_password")
        role = st.selectbox("Role", ["Student", "Researcher"], key="signup_role")

        submitted = st.form_submit_button("CREATE ACCOUNT", use_container_width=True)

    if submitted:
        st.session_state["auth_error"] = ""
        st.session_state["auth_success"] = ""
        if not name or not email or not password:
            st.session_state["auth_error"] = "Please fill in all fields."
            st.rerun(); return
        if not _valid_email(email):
            st.session_state["auth_error"] = "Please enter a valid email address."
            st.rerun(); return
        if len(password) < 6:
            st.session_state["auth_error"] = "Password must be at least 6 characters."
            st.rerun(); return
        user = create_user(name.strip(), email.strip().lower(), password, role)
        if user:
            st.session_state["authenticated_user"] = user
            st.session_state["auth_error"] = ""
            st.session_state["auth_success"] = ""
            st.rerun()
        else:
            st.session_state["auth_error"] = "An account with this email already exists."
            st.rerun()
