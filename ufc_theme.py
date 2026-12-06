import streamlit as st


def apply_theme():
    """Shared UFC Edge visual system for every page."""
    st.markdown(
        """
        <style>
        :root {
            --ufc-bg: #080a0e;
            --ufc-panel: #11151c;
            --ufc-panel-2: #171d26;
            --ufc-line: rgba(255,255,255,.09);
            --ufc-muted: #9ba6b5;
            --ufc-red: #e11d2e;
            --ufc-red-soft: rgba(225,29,46,.14);
        }
        html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
        .stApp { color: #f4f6f8; }
        [data-testid="stAppViewContainer"] { background: radial-gradient(ellipse at 50% -12%, rgba(225,29,46,.13), transparent 42%), var(--ufc-bg); }
        .block-container { max-width: 1460px; padding-top: 1.65rem; padding-bottom: 4rem; }
        h1, h2, h3 { color: #fff !important; letter-spacing: -.035em !important; }
        h2 { margin-top: 1.35rem !important; }
        p, label, .stMarkdown, [data-testid="stCaptionContainer"] { color: #c4ccd6; }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(25,31,41,.98), rgba(14,18,25,.98));
            border: 1px solid var(--ufc-line); border-top: 2px solid rgba(225,29,46,.72);
            border-radius: 15px; padding: 16px 18px; box-shadow: 0 12px 28px rgba(0,0,0,.16);
        }
        [data-testid="stMetricLabel"] { color: #9ba6b5 !important; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }
        [data-testid="stMetricValue"] { color: #fff !important; font-weight: 800; }
        div.stButton > button, div[data-testid="stDownloadButton"] button {
            background: linear-gradient(135deg, #ed2638, #b91020); color: white;
            border: 1px solid rgba(255,255,255,.12); border-radius: 10px;
            font-weight: 750; min-height: 2.65rem; transition: transform .15s ease, filter .15s ease;
        }
        div.stButton > button:hover, div[data-testid="stDownloadButton"] button:hover { filter: brightness(1.12); transform: translateY(-1px); border-color: rgba(255,255,255,.2); color: white; }
        [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div {
            background: #111720; border-color: #303947; border-radius: 10px; color: #f4f6f8;
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--ufc-line); border-radius: 13px; overflow: hidden;
        }
        [data-testid="stExpander"] { background: rgba(17,21,28,.82); border: 1px solid var(--ufc-line); border-radius: 12px; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 7px; border-bottom: 1px solid var(--ufc-line); }
        [data-testid="stTabs"] button[role="tab"] { background: #111720; border: 1px solid var(--ufc-line); border-radius: 9px 9px 0 0; padding: .55rem 1rem; }
        [data-testid="stTabs"] button[aria-selected="true"] { background: var(--ufc-red-soft); border-bottom: 2px solid var(--ufc-red); color: white; }
        hr { border-color: rgba(255,255,255,.10) !important; }
        [data-testid="stSidebar"] { background: #0d1117; border-right: 1px solid var(--ufc-line); }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #c4ccd6; }
        .ufc-hero, .fc-hero, .mp-hero, .pr-hero {
            position: relative; overflow: hidden;
            border: 1px solid rgba(225,29,46,.28); border-radius: 19px;
            padding: clamp(20px, 3vw, 34px); margin-bottom: 22px;
            background: linear-gradient(112deg, rgba(225,29,46,.17), rgba(19,24,33,.96) 48%, rgba(9,12,17,.98));
            box-shadow: 0 18px 45px rgba(0,0,0,.22);
        }
        .ufc-hero:after, .fc-hero:after, .mp-hero:after, .pr-hero:after {
            content: ""; position: absolute; width: 210px; height: 210px; right: -72px; top: -92px;
            border: 1px solid rgba(255,255,255,.08); border-radius: 50%;
            box-shadow: 0 0 0 22px rgba(255,255,255,.018), 0 0 0 46px rgba(255,255,255,.012);
            pointer-events: none;
        }
        .ufc-kicker, .fc-kicker, .mp-kicker, .pr-kicker {
            color: #ff6875 !important; font-size: .7rem; letter-spacing: .19em;
            font-weight: 850; text-transform: uppercase;
        }
        .ufc-title, .fc-title, .mp-title, .pr-title {
            color: #fff !important; font-size: clamp(2rem, 5vw, 3.2rem) !important;
            font-weight: 900 !important; letter-spacing: -.065em !important; line-height: 1.02;
            margin: .45rem 0 .55rem !important;
        }
        .ufc-subtitle, .fc-sub, .mp-sub, .pr-sub { color: #b5bfcb !important; max-width: 760px; }
        @media (max-width: 700px) {
            .block-container { padding: 1rem .8rem 3rem; }
            [data-testid="stMetric"] { padding: 12px 13px; }
            [data-testid="stMetricValue"] { font-size: 1.35rem; }
            .ufc-hero, .fc-hero, .mp-hero, .pr-hero { border-radius: 14px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
