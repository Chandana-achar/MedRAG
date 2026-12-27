"""
ui/about_developers_view.py — About Developers Dedicated Page

Clean, dark-mode profile cards with photos for all 4 team members.
Accessible from the app sidebar to all site visitors.
"""

import base64
import streamlit as st
from pathlib import Path


# ── Photo directory ───────────────────────────────────────────────────
_PHOTO_DIR = Path(__file__).resolve().parent.parent / "data" / "dev_photos"


def _img_to_base64(filename: str) -> str:
    """Read an image file and return a data-URI string for embedding."""
    path = _PHOTO_DIR / filename
    if not path.exists():
        return ""
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


# ── Developer profiles ────────────────────────────────────────────────

_DEVELOPERS = [
    {
        "name":     "Chandana B",
        "email":    "chandanaachar2006@gmail.com",
        "phone":    "7892999744",
        "role":     "Lead AI & RAG Architect",
        "bio":      "Chandana is a Computer Science Engineering student at "
                    "RV Institute of Technology and Management, Bengaluru with "
                    "a strong passion for Artificial Intelligence, Machine Learning, "
                    "and emerging technologies. She has a keen interest in Python "
                    "programming, Deep Learning, Natural Language Processing, and "
                    "Generative AI.",
        "github":   "https://www.github.com/chandana-achar",
        "linkedin": "https://www.linkedin.com/in/chandana-achar-0495513b0",
        "photo":    "chandana.jpg",
        "color":    "#00D2FF",
    },
    {
        "name":     "Bindu D",
        "email":    "bindudevaraj117@gmail.com",
        "phone":    "8904198921",
        "role":     "Backend & Database Engineer",
        "bio":      "Bindu is a Computer Science student at RV Institute of "
                    "Technology and Management interested in AI, machine learning, "
                    "and full-stack development. She enjoys exploring emerging "
                    "technologies and building practical solutions, particularly "
                    "in AI-powered applications and healthcare research.",
        "github":   "https://github.com/BINDU1172005",
        "linkedin": "https://www.linkedin.com/in/bindu-d-595676298/",
        "photo":    "bindu.jpg",
        "color":    "#34D399",
    },
    {
        "name":     "Anushree Raj S R",
        "email":    "anushreemeera866@gmail.com",
        "phone":    "6363761366",
        "role":     "Full-Stack & UI/UX Specialist",
        "bio":      "Anushree Raj is a Computer Science Engineering student at "
                    "RVITM (RV Institute of Technology and Management). She is "
                    "interested in software development, programming, and emerging "
                    "technologies, and is focused on building her technical skills "
                    "and developing a successful career in the IT industry.",
        "github":   "https://github.com/anushree-13",
        "linkedin": "https://www.linkedin.com/in/anushree-raj-s-r-291668414/",
        "photo":    "anushree.jpg",
        "color":    "#FBBF24",
    },
    {
        "name":     "Sharanya K",
        "email":    "sharanyaacharya1410@gmail.com",
        "phone":    "9731069161",
        "role":     "Evaluation & Citation Specialist",
        "bio":      "Sharanya K is a Computer Science and Engineering student at "
                    "RV Institute of Technology and Management, Bangalore. She is "
                    "passionate about software development, Artificial Intelligence, "
                    "and emerging technologies. She has hands-on experience in "
                    "Python, Java, and Agentic AI through projects and internships.",
        "github":   "https://github.com/sharanya14-bit",
        "linkedin": "https://www.linkedin.com/in/sharanya-k-a29080450/",
        "photo":    "sharanya.jpg",
        "color":    "#F87171",
    },
]


# ── Scoped CSS ────────────────────────────────────────────────────────

_ABOUT_CSS = """
<style>
.about-header {
    text-align: center;
    padding: 1rem 0 0.5rem 0;
}
.about-title {
    font-weight: 800;
    font-size: 2rem;
    letter-spacing: -0.5px;
    color: #00D2FF;
    margin: 0;
}
.about-subtitle {
    color: #64748B;
    font-size: 0.92rem;
    margin-top: 0.3rem;
}
.about-divider {
    border: none;
    border-top: 1px solid #2D3748;
    margin: 1.5rem 0;
}

/* ── CSS Grid for equal-height cards ─────────────────────────── */
.dev-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.2rem;
    margin-bottom: 1rem;
}

/* ── Profile card ─────────────────────────────────────────────── */
.dev-profile-card {
    background: #1A1C23;
    border: 1px solid #2D3748;
    border-radius: 12px;
    padding: 1.6rem 1.4rem;
    transition: all 150ms ease;
    display: flex;
    flex-direction: column;
    box-sizing: border-box;
}
.dev-profile-card:hover {
    border-color: #374151;
    box-shadow: 0 4px 16px rgba(0,0,0,0.3);
}

/* ── Avatar ───────────────────────────────────────────────────── */
.dev-avatar {
    width: 90px;
    height: 90px;
    border-radius: 50%;
    object-fit: cover;
    border: 2px solid #2D3748;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    flex-shrink: 0;
}

.dev-profile-name {
    font-weight: 700;
    font-size: 1.15rem;
    color: #FAFAFA;
    margin: 0;
}
.dev-profile-bio {
    color: #A0AEC0;
    font-size: 0.85rem;
    line-height: 1.65;
    margin: 0.8rem 0 0.6rem 0;
    flex: 1 1 auto;
}
.dev-profile-meta {
    font-size: 0.8rem;
    color: #64748B;
    line-height: 1.9;
    margin-top: auto;
}
.dev-profile-meta a {
    color: #00D2FF;
    text-decoration: none;
    font-weight: 500;
}
.dev-profile-meta a:hover {
    text-decoration: underline;
    color: #00B8E6;
}
</style>
"""


def render_about_developers_view():
    """Render the About Developers page with profile cards and photos."""

    st.markdown(_ABOUT_CSS, unsafe_allow_html=True)

    # ── Header ────────────────────────────────────────────────────────
    st.markdown(
        '<div class="about-header">'
        '<p class="about-title">Meet the Team</p>'
        '<p class="about-subtitle">'
        'The engineers and researchers behind MEDRAG'
        '</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="about-divider">', unsafe_allow_html=True)

    # ── Build all cards HTML, then render as a single CSS-Grid block ──
    cards_html = []
    for dev in _DEVELOPERS:
        gh_display = dev["github"].rstrip("/").split("/")[-1]

        photo_b64 = _img_to_base64(dev["photo"])
        if photo_b64:
            avatar_html = (
                f'<img class="dev-avatar" src="{photo_b64}" '
                f'alt="{dev["name"]}">'
            )
        else:
            avatar_html = (
                f'<div style="width:90px; height:90px; border-radius:50%; '
                f'background:{dev["color"]}; display:flex; align-items:center; '
                f'justify-content:center; flex-shrink:0;">'
                f'<span style="color:#0E1117; font-size:2rem; font-weight:700;">'
                f'{dev["name"][0]}</span></div>'
            )

        cards_html.append(
            f'<div class="dev-profile-card">'
            f'<div style="display:flex; align-items:center; gap:1rem;">'
            f'{avatar_html}'
            f'<div>'
            f'<p class="dev-profile-name">{dev["name"]}</p>'
            f'</div></div>'
            f'<p class="dev-profile-bio">{dev["bio"]}</p>'
            f'<div class="dev-profile-meta">'
            f'{dev["email"]}<br>'
            f'{dev["phone"]}<br>'
            f'<a href="{dev["github"]}" target="_blank">'
            f'GitHub/{gh_display}</a>&nbsp;&nbsp;'
            f'<a href="{dev["linkedin"]}" target="_blank">'
            f'LinkedIn</a>'
            f'</div>'
            f'</div>'
        )

    st.markdown(
        '<div class="dev-grid">' + ''.join(cards_html) + '</div>',
        unsafe_allow_html=True,
    )

    # ── Footer ────────────────────────────────────────────────────────
    st.markdown(
        '<div style="text-align:center; margin-top:2rem; padding:1rem; '
        'border-top:1px solid #2D3748;">'
        '<p style="color:#64748B; font-size:0.78rem;">'
        'MEDRAG — An Agent-Based Hybrid RAG System for '
        'Exploring Healthcare Research Papers</p></div>',
        unsafe_allow_html=True,
    )
