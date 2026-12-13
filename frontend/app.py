import os
from collections import deque
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component
from streamlit.errors import StreamlitSecretNotFoundError

from bridge import request_id, upstream

HERE = Path(__file__).resolve().parent
st.set_page_config(
    page_title="RainSight — Weather & Rainfall Intelligence",
    page_icon=str(HERE / "build/favicon.png"),
    layout="wide",
)

st.html("""
<style>
[data-testid="stAppViewContainer"], [data-testid="stApp"] { background: #f5eedc; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { overflow: hidden; }
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMainBlockContainer"] {
    max-width: none; padding: 0; width: 100%; margin: 0;
}
iframe[title$=".rainsight"] {
    position: fixed; inset: 0; z-index: 10;
    display: block; width: 100%; height: 100vh !important; height: 100dvh !important;
    border: 0; background: #f5eedc;
}
</style>
""")


def api_base_url():
    if configured := os.getenv("API_BASE_URL"):
        return configured.strip()
    try:
        return str(st.secrets.get("API_BASE_URL", "")).strip()
    except StreamlitSecretNotFoundError:
        return ""


render = declare_component("rainsight", path=str(HERE / "build"))
processed = st.session_state.setdefault("rainsight_processed", deque(maxlen=32))
message = render(
    key="rainsight-app",
    default=None,
    response=st.session_state.get("rainsight_response"),
)
identifier = request_id(message)
if identifier and identifier not in processed:
    st.session_state.rainsight_response = upstream(message, api_base_url())
    processed.append(identifier)
    st.rerun()
