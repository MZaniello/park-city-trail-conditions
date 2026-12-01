import streamlit as st


def render_brand():
    st.markdown(
        """
        <style>
        .stApp { background: #101b1c; }
        [data-testid="stMainBlockContainer"] {
            max-width: 1160px;
            padding-top: clamp(1.5rem, 4vw, 3rem) !important;
        }
        .park-city-brand {
            display: flex;
            align-items: center;
            gap: .85rem;
            width: 100%;
            padding: .75rem 0;
            border-bottom: 1px solid #41615b;
            color: #f2f7f2;
            font-size: clamp(1.15rem, 3vw, 1.7rem);
            font-weight: 750;
            letter-spacing: -.025em;
        }
        .park-city-brand span {
            color: #a8e4ba;
            line-height: 1;
            font-size: 1.7rem;
        }
        .st-key-trail_navigation label { font-size: .95rem !important; }
        .st-key-trail_navigation [data-testid="stHorizontalBlock"] {
            flex-wrap: wrap;
        }
        .st-key-trail_navigation [data-testid="stColumn"] {
            min-width: min(100%, 13rem);
        }
        .trail-weather, .score-card.matched-hero-card {
            background: #172827 !important;
            color: #f2f7f2;
            border: 1px solid #41615b !important;
            border-radius: 1rem;
            padding: 1.15rem !important;
            min-height: 0 !important;
        }
        .trail-weather h3 { font-size: 1.1rem; margin: 0 0 .55rem; }
        .trail-weather p { margin: .35rem 0; }
        .score-card.matched-hero-card { margin-bottom: 0; }
        .score-card .score-summary { font-size: .95rem; }
        .score-card .tag { font-size: .8rem; }
        .trail-weather .weather-reading {
            color: #bdeace;
            font-size: 1.35rem;
            font-weight: 700;
        }
        .trail-title { font-size: clamp(1.8rem, 5vw, 3rem) !important; }
        .weather-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 120px), 1fr));
            gap: .55rem;
        }
        .weather-grid .weather-native-card { min-width: 0; }
        .weather-grid .weather-high,
        .weather-grid .weather-low,
        .weather-grid .weather-rain,
        .weather-grid .weather-name {
            font-size: .875rem;
        }
        @media (max-width: 640px) {
            .weather-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .st-key-current_conditions [data-testid="stHorizontalBlock"] {
                flex-direction: column;
            }
            .st-key-current_conditions [data-testid="stColumn"] {
                width: 100%;
                flex: 1 1 auto;
            }
            .score-card .condition-label { display: block; margin-bottom: .15rem; }
        }
        .condition-label {
            display: inline-block;
            color: #d6e6de;
            font-size: .9rem;
            margin-right: .45rem;
        }
        </style>
        <div class="park-city-brand">
            <span aria-hidden="true">△</span>Park City Trail Conditions
        </div>
        """,
        unsafe_allow_html=True,
    )
