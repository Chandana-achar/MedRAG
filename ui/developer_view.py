"""
ui/developer_view.py — Developer Administrative Portal

Restricted to users whose email appears in the `developers` table.
Provides:
  - Metric bar (Users, Developers, Agent Executions)
  - Tab 1: Registered Users — searchable table + CSV export
  - Tab 2: Agent Usage Logs — filterable table + CSV export
"""

import io
import streamlit as st
import pandas as pd
from database import (
    get_all_users,
    get_all_activity_logs,
    get_all_developers,
    get_user_count_by_role,
    get_total_activity_count,
    is_developer,
)


# ── Scoped CSS for the portal ─────────────────────────────────────────

_PORTAL_CSS = """
<style>
.dev-portal-header {
    text-align: center;
    padding: 1.5rem 0 0.5rem 0;
}
.dev-portal-title {
    font-weight: 800;
    font-size: 2rem;
    letter-spacing: -0.5px;
    color: #00D2FF;
    margin: 0;
}
.dev-portal-subtitle {
    color: #64748B;
    font-size: 0.9rem;
    margin-top: 0.3rem;
}

/* ── Metric tiles ─────────────────────────────────────────────── */
.dev-metric {
    background: #1A1C23;
    border: 1px solid #2D3748;
    border-radius: 10px;
    padding: 1.2rem 1rem;
    text-align: center;
}
.dev-metric-value {
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -1px;
    font-family: Consolas, monospace;
}
.dev-metric-label {
    font-size: 0.72rem;
    color: #A0AEC0;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.25rem;
    font-weight: 600;
}
.dev-metric-sub {
    font-size: 0.72rem;
    color: #64748B;
    margin-top: 0.15rem;
}

/* ── Divider ──────────────────────────────────────────────────── */
.dev-divider {
    border: none;
    border-top: 1px solid #2D3748;
    margin: 1.5rem 0;
}
</style>
"""


def render_developer_view():
    """Render the Developer Administrative Portal (access-controlled)."""

    # ── Access Gate ────────────────────────────────────────────────────
    user = st.session_state.get("authenticated_user")
    if not user or not is_developer(user.get("email", "")):
        st.error("**Access Denied** — This portal is restricted to authorised developers.")
        return

    st.markdown(_PORTAL_CSS, unsafe_allow_html=True)

    # ── Header ────────────────────────────────────────────────────────
    st.markdown(
        '<div class="dev-portal-header">'
        '<p class="dev-portal-title">Developer Portal</p>'
        '<p class="dev-portal-subtitle">'
        'Administration dashboard — user management and agent usage analytics'
        '</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<hr class="dev-divider">', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════
    #  METRICS BAR
    # ══════════════════════════════════════════════════════════════════

    role_counts = get_user_count_by_role()
    total_users = sum(role_counts.values())
    students = role_counts.get("Student", 0)
    researchers = role_counts.get("Researcher", 0)
    total_devs = len(get_all_developers())
    total_executions = get_total_activity_count()

    mc1, mc2, mc3 = st.columns(3)

    with mc1:
        st.markdown(
            f'<div class="dev-metric">'
            f'<div class="dev-metric-value" style="color:#00D2FF;">{total_users}</div>'
            f'<div class="dev-metric-label">Registered Users</div>'
            f'<div class="dev-metric-sub">{students} Students · {researchers} Researchers</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with mc2:
        st.markdown(
            f'<div class="dev-metric">'
            f'<div class="dev-metric-value" style="color:#00B8E6;">{total_devs}</div>'
            f'<div class="dev-metric-label">Developer Accounts</div>'
            f'<div class="dev-metric-sub">Full admin access</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with mc3:
        st.markdown(
            f'<div class="dev-metric">'
            f'<div class="dev-metric-value" style="color:#34D399;">{total_executions}</div>'
            f'<div class="dev-metric-label">Agent Executions</div>'
            f'<div class="dev-metric-sub">Total logged interactions</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="dev-divider">', unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════
    #  INTERACTIVE TABS
    # ══════════════════════════════════════════════════════════════════

    tab_users, tab_logs = st.tabs([
        "Registered Users",
        "Agent Usage Logs",
    ])

    with tab_users:
        _render_users_tab()

    with tab_logs:
        _render_logs_tab()


# ══════════════════════════════════════════════════════════════════════
#  TAB RENDERERS
# ══════════════════════════════════════════════════════════════════════

def _render_users_tab():
    """Searchable user table with CSV export."""

    st.markdown(
        '<h3 style="color:#00D2FF; font-weight:700; margin-bottom:0.8rem;">'
        'Registered Users</h3>',
        unsafe_allow_html=True,
    )

    users = get_all_users()

    if not users:
        st.info("No users have registered yet.")
        return

    df = pd.DataFrame(users)
    df.columns = ["User ID", "Full Name", "Email", "Role", "Joined"]
    df["Joined"] = pd.to_datetime(df["Joined"]).dt.strftime("%b %d, %Y %H:%M")

    search = st.text_input(
        "Search users by name or email",
        key="dev_user_search",
        placeholder="Type to filter...",
    )
    if search:
        mask = (
            df["Full Name"].str.contains(search, case=False, na=False)
            | df["Email"].str.contains(search, case=False, na=False)
        )
        df = df[mask]

    st.dataframe(df, use_container_width=True, hide_index=True)

    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button(
        label="Export Users CSV",
        data=csv_buf.getvalue(),
        file_name="medrag_users.csv",
        mime="text/csv",
        key="export_users_csv",
    )


def _render_logs_tab():
    """Filterable activity-log table with CSV export."""

    st.markdown(
        '<h3 style="color:#00D2FF; font-weight:700; margin-bottom:0.8rem;">'
        'Agent Usage Logs</h3>',
        unsafe_allow_html=True,
    )

    logs = get_all_activity_logs()

    if not logs:
        st.info("No agent executions have been logged yet.")
        return

    df = pd.DataFrame(logs)
    df.columns = [
        "Log ID", "User Name", "User Role", "Agent Used",
        "Query", "Description", "Papers Referenced", "Timestamp",
    ]
    df["Timestamp"] = pd.to_datetime(df["Timestamp"]).dt.strftime("%b %d, %Y %H:%M")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        agent_options = sorted(df["Agent Used"].unique().tolist())
        selected_agents = st.multiselect(
            "Filter by Agent",
            options=agent_options,
            default=agent_options,
            key="dev_log_agent_filter",
        )
    with col_f2:
        role_options = sorted(df["User Role"].unique().tolist())
        selected_roles = st.multiselect(
            "Filter by User Role",
            options=role_options,
            default=role_options,
            key="dev_log_role_filter",
        )

    filtered = df[
        df["Agent Used"].isin(selected_agents)
        & df["User Role"].isin(selected_roles)
    ]

    st.dataframe(filtered, use_container_width=True, hide_index=True)

    csv_buf = io.StringIO()
    filtered.to_csv(csv_buf, index=False)
    st.download_button(
        label="Export Activity Logs CSV",
        data=csv_buf.getvalue(),
        file_name="medrag_activity_logs.csv",
        mime="text/csv",
        key="export_logs_csv",
    )
