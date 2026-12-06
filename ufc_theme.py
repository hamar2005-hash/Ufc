import streamlit as st


def apply_theme():
    """Shared restrained visual system for the UFC analytics app."""
    st.markdown(
        """
        <style>
        :root {
            --ufc-bg: #0b0d10;
            --ufc-panel: #14171c;
            --ufc-panel-2: #1b2027;
            --ufc-line: #30363f;
            --ufc-muted: #a3aab4;
            --ufc-red: #c62836;
            --ufc-red-soft: rgba(198,40,54,.12);
        }
        html, body, [class*="css"] {
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        .stApp {
            color: #e8ebef;
            background: var(--ufc-bg) !important;
        }
        [data-testid="stAppViewContainer"] {
            background: var(--ufc-bg) !important;
        }
        .block-container {
            max-width: 1320px;
            padding-top: 1.5rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: #f3f4f6 !important;
            letter-spacing: -.02em !important;
            font-weight: 650 !important;
        }
        h2 { margin-top: 1.5rem !important; }
        p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
            color: #c0c6ce;
        }
        [data-testid="stMetric"] {
            background: var(--ufc-panel);
            border: 1px solid var(--ufc-line);
            border-left: 3px solid var(--ufc-red);
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: none;
        }
        [data-testid="stMetricLabel"] {
            color: var(--ufc-muted) !important;
            font-size: .76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: .07em;
        }
        [data-testid="stMetricValue"] {
            color: #f4f5f6 !important;
            font-weight: 700;
        }
        div.stButton > button, div[data-testid="stDownloadButton"] button {
            background: var(--ufc-red);
            color: #fff;
            border: 1px solid #a91f2b;
            border-radius: 6px;
            font-weight: 600;
            min-height: 2.55rem;
            box-shadow: none;
            transition: background .15s ease;
        }
        div.stButton > button:hover, div[data-testid="stDownloadButton"] button:hover {
            background: #a91f2b;
            border-color: #a91f2b;
            color: #fff;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="textarea"] > div {
            background: #15191f;
            border-color: #3a414b;
            border-radius: 6px;
            color: #eef0f3;
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--ufc-line);
            border-radius: 7px;
            overflow: hidden;
        }
        [data-testid="stExpander"] {
            background: #12161b;
            border: 1px solid var(--ufc-line);
            border-radius: 7px;
        }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 5px;
            border-bottom: 1px solid var(--ufc-line);
        }
        [data-testid="stTabs"] button[role="tab"] {
            background: transparent;
            border-radius: 4px 4px 0 0;
            padding: .55rem .9rem;
        }
        [data-testid="stTabs"] button[aria-selected="true"] {
            background: var(--ufc-red-soft);
            border-bottom: 2px solid var(--ufc-red);
            color: #fff;
        }
        hr { border-color: #30363f !important; }
        [data-testid="stSidebar"] {
            background: #101317;
            border-right: 1px solid var(--ufc-line);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: #c0c6ce;
        }
        .ufc-hero, .fc-hero, .mp-hero, .pr-hero {
            border: 1px solid #343a43;
            border-left: 4px solid var(--ufc-red);
            border-radius: 8px;
            padding: 22px 25px;
            margin-bottom: 22px;
            background: #14181e;
            box-shadow: none;
        }
        .ufc-hero:after, .fc-hero:after, .mp-hero:after, .pr-hero:after {
            display: none !important;
        }
        .ufc-kicker, .fc-kicker, .mp-kicker, .pr-kicker {
            color: #d66a73 !important;
            font-size: .7rem;
            letter-spacing: .13em;
            font-weight: 700;
            text-transform: uppercase;
        }
        .ufc-title, .fc-title, .mp-title, .pr-title {
            color: #f4f5f6 !important;
            font-size: clamp(1.8rem, 4vw, 2.55rem) !important;
            font-weight: 700 !important;
            letter-spacing: -.035em !important;
            line-height: 1.1;
            margin: .4rem 0 .5rem !important;
        }
        .ufc-subtitle, .fc-sub, .mp-sub, .pr-sub {
            color: #aeb6c0 !important;
            max-width: 760px;
        }
        @media (max-width: 700px) {
            .block-container { padding: 1rem .8rem 2.5rem; }
            [data-testid="stMetric"] { padding: 11px 12px; }
            [data-testid="stMetricValue"] { font-size: 1.25rem; }
            .ufc-hero, .fc-hero, .mp-hero, .pr-hero {
                border-radius: 6px;
                padding: 17px 16px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
