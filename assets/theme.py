import streamlit as st


PALETTES = {
    "screening": ("#B91C3B", "#FFF0F3"),
    "investigation": ("#A65312", "#FFF3E3"),
    "intelligence": ("#7544B5", "#F3EDFC"),
    "model": ("#087E87", "#E7F6F7"),
    "quality": ("#16805B", "#E8F7F0"),
    "operations": ("#536580", "#EEF2F7"),
}


def apply_theme(section="screening"):
    accent, tint = PALETTES.get(section, PALETTES["screening"])
    st.markdown("""
    <style>
    :root {
        --bg: #F4F5F7;
        --surface: #FFFFFF;
        --sidebar: #20242C;
        --text: #252B36;
        --muted: #687080;
        --accent: ACCENT;
        --accent-tint: TINT;
        --border: #E1E3E8;
    }

    .stApp, [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {
        background-color: var(--bg);
        color: var(--text);
    }
    .stApp h1, .stApp h2, .stApp h3 {
        color: var(--text);
    }
    .stApp h1 { border-left: 5px solid var(--accent); padding-left: 14px; }
    .stApp h2 { border-bottom: 2px solid var(--accent-tint); padding-bottom: 8px; }
    .stApp p, .stApp label { color: var(--text); }

    [data-testid="stSidebar"] { background-color: var(--sidebar) !important; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] a {
        color: #F4F4F5 !important;
    }

    [data-baseweb="select"] > div, [data-baseweb="input"],
    [data-baseweb="textarea"] {
        background-color: #FFFFFF !important;
        color: #252B36 !important;
        border-color: #D7DAE0 !important;
    }
    [data-baseweb="select"] span, [data-baseweb="select"] svg,
    [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {
        color: #252B36 !important;
        fill: #252B36;
        -webkit-text-fill-color: #252B36;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #FFFFFF, var(--accent-tint));
        border: 1px solid var(--border);
        border-top: 4px solid var(--accent);
        padding: 18px;
        border-radius: 10px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: var(--text) !important;
    }

    .stButton > button[kind="primary"] {
        background-color: var(--accent) !important;
        color: #FFFFFF !important;
        border-color: var(--accent) !important;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: var(--accent) !important;
    }
    [data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom-color: var(--accent) !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 8px;
    }
    </style>
    """.replace("ACCENT", accent).replace("TINT", tint),
    unsafe_allow_html=True)
