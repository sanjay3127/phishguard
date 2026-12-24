"""PhishGuard Streamlit application."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from src.authentication import login_user, register_user
from src.database import (
    add_scan,
    clear_scan_history,
    delete_scan,
    get_daily_scan_counts,
    get_scan_stats,
    get_user_by_id,
    initialize_database,
    list_scans,
)
from src.feature_extraction import extract_url_features, validate_url
from src.prediction import DEFAULT_MODEL_PATH, load_model, predict_url
from src.visualization import (
    classification_pie,
    confusion_matrix_figure,
    daily_activity,
    model_comparison,
)

ROOT = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.environ.get("PHISHGUARD_DB_PATH", ROOT / "data" / "phishguard.sqlite3"))
METRICS_PATH = ROOT / "models" / "model_metrics.json"

st.set_page_config(
    page_title="PhishGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: radial-gradient(ellipse at 75% 0%, #142544 0, #0b1220 43%, #080d17 100%); }
    [data-testid="stSidebar"] { background: #0c1422; border-right: 1px solid #1e2c43; }
    .block-container { max-width: 1280px; padding-top: 2rem; }
    .brand { color: #e8f0fc; font-size: 2.45rem; line-height: 1.1; font-weight: 750; letter-spacing: -.04em; }
    .tagline { color: #31d9a1; font-weight: 600; letter-spacing: .12em; text-transform: uppercase; }
    .muted { color: #93a4bd; }
    .metric-card { background: linear-gradient(145deg,#142139,#101929); border: 1px solid #233550; border-radius: 16px; padding: 18px 20px; }
    .status-safe { background: #103528; border: 1px solid #24d18f; border-radius: 14px; padding: 22px; color: #baf7dd; }
    .status-phishing { background: #3a1721; border: 1px solid #ff5d73; border-radius: 14px; padding: 22px; color: #ffd2d9; }
    div.stButton > button[kind="primary"] { background: #17a978; border-color: #17a978; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init() -> None:
    initialize_database(DATABASE_PATH)


def _load_metrics() -> dict | None:
    if not METRICS_PATH.is_file():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def _render_auth() -> None:
    st.markdown('<div class="brand">PhishGuard</div>', unsafe_allow_html=True)
    st.markdown('<div class="tagline">Detect. Warn. Protect.</div>', unsafe_allow_html=True)
    st.write("")
    st.write("A URL-focused phishing risk advisory. PhishGuard never opens or visits submitted websites.")
    login_tab, register_tab = st.tabs(["Sign in", "Create account"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)
        if submitted:
            user = login_user(DATABASE_PATH, username, password)
            if user:
                st.session_state["user_id"] = user["id"]
                st.rerun()
            st.error("The username or password is incorrect.")

    with register_tab:
        with st.form("register_form"):
            username = st.text_input("Username", key="register_username")
            email = st.text_input("Email", key="register_email")
            password = st.text_input("Password (10+ characters)", type="password", key="register_password")
            confirmation = st.text_input("Confirm password", type="password", key="register_confirmation")
            submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)
        if submitted:
            try:
                register_user(DATABASE_PATH, username, email, password, confirmation)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.success("Account created. Sign in to continue.")

    st.caption("Password hashes use PBKDF2-SHA256. Use a unique password for this application.")


def _show_metric(label: str, value: int | str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def _page_dashboard(user: dict) -> None:
    st.title(f"Welcome back, {user['username']}")
    st.caption("Your personal URL scan overview")
    stats = get_scan_stats(DATABASE_PATH, user["id"])
    col1, col2, col3 = st.columns(3)
    with col1:
        _show_metric("URLs scanned", stats["total"])
    with col2:
        _show_metric("Safe detections", stats["safe"])
    with col3:
        _show_metric("Phishing detections", stats["phishing"])

    chart_col, activity_col = st.columns([0.85, 1.35])
    with chart_col:
        st.subheader("Classification split")
        if stats["total"]:
            st.plotly_chart(
                classification_pie(stats["safe"], stats["phishing"]),
                use_container_width=True,
                key="dashboard_pie",
            )
        else:
            st.info("Your scan breakdown will appear here after your first scan.")
    with activity_col:
        st.subheader("Recent scan activity")
        recent = list_scans(DATABASE_PATH, user["id"], limit=8)
        if recent:
            frame = pd.DataFrame(recent)[["url", "prediction", "created_at"]]
            frame.columns = ["URL", "Result", "Scanned (UTC)"]
            st.dataframe(frame, hide_index=True, use_container_width=True)
        else:
            st.info("No scan activity yet. Start with a URL you want to assess.")

    if st.button("Scan a website", type="primary"):
        st.session_state["page"] = "Scan Website"
        st.rerun()
    st.caption("URL analysis is advisory, not a guarantee of safety. Keep browser protections enabled.")


def _page_scan(user: dict, model_bundle: dict | None, model_error: str | None) -> None:
    st.title("Scan Website")
    st.write("Inspect a URL's lexical characteristics using the locally trained model.")
    st.warning(
        "Never enter personal information on a site based only on this result. "
        "PhishGuard does not visit the URL and cannot guarantee a site is safe.",
        icon="⚠️",
    )
    if model_bundle is None:
        st.info(
            "Model unavailable — this is feature-inspection demonstration mode, not a classifier. "
            "No Safe/Phishing prediction will be made or recorded until a model has been trained."
        )
        with st.expander("How to enable classification"):
            st.code(
                "python -m src.model_training --dataset data/your_dataset.csv "
                "--url-column URL --label-column label",
                language="bash",
            )
        if model_error:
            st.caption(model_error)

    with st.form("scan_form"):
        url = st.text_input("Website URL", placeholder="https://example.com")
        submitted = st.form_submit_button("Scan Website", type="primary", use_container_width=True)

    if submitted:
        try:
            validated_url = validate_url(url)
            characteristics = extract_url_features(validated_url)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.subheader("URL characteristics")
        st.dataframe(
            pd.DataFrame(
                [{"Characteristic": key.replace("_", " ").title(), "Value": value}
                 for key, value in characteristics.items()]
            ),
            hide_index=True,
            use_container_width=True,
        )
        if model_bundle is None:
            st.info("Features were extracted locally; a classification was not produced.")
            return

        try:
            result = predict_url(validated_url, model_bundle)
            add_scan(
                DATABASE_PATH,
                user["id"],
                validated_url,
                result["prediction"],
                result["confidence"],
                result["model_version"],
            )
        except (ValueError, OSError, sqlite3.Error) as exc:
            st.error(f"Scan could not be completed: {exc}")
            return

        if result["prediction"] == "Safe":
            st.markdown(
                '<div class="status-safe"><h2>SAFE WEBSITE</h2>'
                '<p>This website appears to be legitimate based on the URL analysis. '
                'This is not a guarantee of safety.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-phishing"><h2>PHISHING WEBSITE DETECTED!</h2>'
                '<p><strong>Warning:</strong> This URL contains suspicious characteristics. '
                'Avoid entering passwords, personal information or banking details.</p></div>',
                unsafe_allow_html=True,
            )
        st.write(f"**Predicted classification:** {result['prediction']}")
        if result["confidence"] is not None:
            st.write(f"**Calibrated model confidence:** {result['confidence']:.1%}")
        st.write(f"**Model:** {result['model_name']} · **Scanned (UTC):** {pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M:%S}")


def _page_history(user: dict) -> None:
    st.title("Scan History")
    search_col, filter_col = st.columns([2, 1])
    with search_col:
        search = st.text_input("Search scanned URLs", placeholder="Search by URL")
    with filter_col:
        classification = st.selectbox("Classification", ["All", "Safe", "Phishing"])
    scans = list_scans(
        DATABASE_PATH,
        user["id"],
        search=search.strip(),
        prediction=classification,
        limit=1000,
    )
    if not scans:
        st.info("No matching records in your scan history.")
    for scan in scans:
        with st.container(border=True):
            result_col, url_col, time_col, action_col = st.columns([1.0, 3.3, 1.8, 0.8])
            with result_col:
                color = "🟢" if scan["prediction"] == "Safe" else "🔴"
                st.write(f"{color} **{scan['prediction']}**")
            with url_col:
                st.write(scan["url"])
            with time_col:
                st.caption(f"{scan['created_at']} · UTC")
                if scan["confidence"] is not None:
                    st.caption(f"Calibrated score: {scan['confidence']:.1%}")
            with action_col:
                if st.button("Delete", key=f"delete_scan_{scan['id']}"):
                    delete_scan(DATABASE_PATH, user["id"], scan["id"])
                    st.rerun()
    st.divider()
    confirm_clear = st.checkbox("I understand this permanently deletes my scan records.")
    if st.button("Clear my history", disabled=not confirm_clear):
        clear_scan_history(DATABASE_PATH, user["id"])
        st.success("Your scan history was cleared.")
        st.rerun()


def _page_analytics(user: dict) -> None:
    st.title("Analytics")
    stats = get_scan_stats(DATABASE_PATH, user["id"])
    left, right = st.columns(2)
    with left:
        st.subheader("Safe vs phishing")
        if stats["total"]:
            st.plotly_chart(
                classification_pie(stats["safe"], stats["phishing"]),
                use_container_width=True,
                key="analytics_pie",
            )
        else:
            st.info("Scan data will appear here after your first model-backed scan.")
    with right:
        st.subheader("Daily scanning activity")
        daily = get_daily_scan_counts(DATABASE_PATH, user["id"])
        if daily:
            st.plotly_chart(daily_activity(daily), use_container_width=True, key="activity_chart")
        else:
            st.info("No daily activity to show yet.")

    st.subheader("Model performance comparison")
    try:
        metrics = _load_metrics()
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Model evaluation results could not be read: {exc}")
        return
    if not metrics or not metrics.get("models"):
        st.info("No evaluation results are available. Train and evaluate models with a real dataset.")
        return
    st.caption(
        f"Held-out test set: {metrics['test_rows']} URLs · selected model: {metrics['best_model']} · "
        f"positive class: {metrics['positive_class']}"
    )
    st.plotly_chart(model_comparison(metrics), use_container_width=True, key="model_comparison")
    st.subheader("Selected model confusion matrix")
    st.pyplot(
        confusion_matrix_figure(
            metrics["models"][metrics["best_model"]]["confusion_matrix"], metrics["best_model"]
        ),
        clear_figure=True,
    )


def _page_about() -> None:
    st.title("About PhishGuard")
    st.markdown(
        """
        **Detect. Warn. Protect.** PhishGuard extracts lexical characteristics from a URL and,
        after a real dataset has been used to train the application, asks a locally loaded
        Random Forest or Decision Tree model to estimate its class.

        - Submitted URLs are parsed locally; PhishGuard never opens them or fetches their content.
        - Safe/Phishing results are model estimates, not guarantees. Keep browser and endpoint protections enabled.
        - A new installation intentionally has no trained model. Training data is not fabricated or bundled.
        - User accounts and scan history are private to the account in this application's SQLite database.
        - Do not use this student project as a production identity system or as the sole security control.
        """
    )
    st.subheader("Current model")
    if not DEFAULT_MODEL_PATH.is_file():
        st.info("No model artifact is installed. See the training instructions in README.md.")
    else:
        try:
            bundle = load_model()
            st.write(f"**{bundle['model_name']}** · version `{bundle['model_version']}`")
        except (OSError, ValueError) as exc:
            st.error(f"Model artifact could not be loaded: {exc}")


def main() -> None:
    _init()
    user_id = st.session_state.get("user_id")
    user = get_user_by_id(DATABASE_PATH, user_id) if user_id else None
    if user is None:
        st.session_state.pop("user_id", None)
        _render_auth()
        return

    with st.sidebar:
        st.markdown('<div class="brand">PhishGuard</div>', unsafe_allow_html=True)
        st.markdown('<div class="tagline">Detect. Warn. Protect.</div>', unsafe_allow_html=True)
        st.write("")
        st.caption(f"Signed in as **{user['username']}**")
        page = st.radio(
            "Navigation",
            ["Dashboard", "Scan Website", "Scan History", "Analytics", "About PhishGuard", "Logout"],
            key="page",
            label_visibility="collapsed",
        )

    if page == "Logout":
        st.session_state.pop("user_id", None)
        st.session_state.pop("page", None)
        st.rerun()
    if page == "Dashboard":
        _page_dashboard(user)
    elif page == "Scan Website":
        try:
            model_bundle, model_error = load_model(), None
        except (FileNotFoundError, ValueError, OSError) as exc:
            model_bundle, model_error = None, str(exc)
        _page_scan(user, model_bundle, model_error)
    elif page == "Scan History":
        _page_history(user)
    elif page == "Analytics":
        _page_analytics(user)
    else:
        _page_about()


if __name__ == "__main__":
    main()
