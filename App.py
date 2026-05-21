"""
U.S. Crude Oil Maturity Predictor, Streamlit App Loads the trained Random 
Forest and the proccessed dataframe, lets a users pick any reporting state and see its 12 months ahead stage.
"""

from pathlib import Path

import joblib
import pandas as pd 
import numpy as np
import plotly.express as px
import streamlit as st
import plotly.graph_objects as go


# Page config 

st.set_page_config(
    page_title="U.S. Crude Oil Maturity Predictor", 
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Constants must match the notebook

GROUP_B_FEATURES = [
    'rm_3m', 'rm_12m', 'rm_36m',
    'rstd_12m', 'cv_12m',
    'slope_12m', 'slope_36m', 'slope_60m',
    'cagr_1y', 'cagr_3y', 'cagr_5y',
    'mom_pct', 'mom_pct_smooth',
    'vs_trailing_max',
    'months_reporting',
    'acf_lag12',
    'Production',  # Raw current level — observable at t, safe
]

STAGE_COLORS = {
    'GROWING': '#2ecc71',
    'PLATEAU': '#3498db',
    'MATURING': '#f39c12',
    'DECLINING': '#e74c3c',
    'MATURE': '#7f8c8d',
    'REBORN': '#9b59b6',
}

STAGE_DESC = {
    'GROWING': 'Production rising — recent peak (≤ 3 yrs) and near peak.',
    'PLATEAU': 'Sustained near-peak output (≥ 90 % of all-time peak).',
    'MATURING': 'Past peak (50–90 %) with stable or slow-changing trend.',
    'DECLINING': 'Past peak (50–90 %) with clearly negative 36-month slope.',
    'MATURE': 'Long past peak (< 50 %) — low, slow output.',
    'REBORN': 'Returned to ≥ 95 % of peak after > 10 years (shale resurgence).',
}

# Load model and data

MODEL_PATH = Path("models/rf_model.joblib")
DATA_PATH = Path("data/processed_data.parquet")

# Loader (cached)

@st.cache_resource(show_spinner='Loading model ...')
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found at `{MODEL_PATH}`."
                 "Run the *save artifacts* cell at the end of `Analysis.ipynb` and commit the file."
        )
        st.stop()
    return joblib.load(MODEL_PATH)

@st.cache_data(show_spinner='Loading data ...')
def load_data():
    if not DATA_PATH.exists():
        st.error(f"Data file not found at `{DATA_PATH}`."
                 "Run the *save artifacts* cell at the end of `Analysis.ipynb` and commit the file."
        )
        st.stop()
    df = pd.read_parquet(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df

model = load_model()
df = load_data()


# Only rows with all features available model can  predicit for these

predictable = df.dropna(subset=GROUP_B_FEATURES)
latest_per_state = predictable.sort_values("Date").groupby("State").tail(1)
available_states = sorted(latest_per_state["State"].unique())

# Sidebar

st.sidebar.title("🛢️ Crude Oil Maturity")
st.sidebar.markdown(
     "Predicting each state's crude oil **production lifecycle stage 12 months ahead**"
     "using only only public EIA data and trailing only features."
)

default_idx = available_states.index("Texas") if "Texas" in available_states else 0
state = st.sidebar.selectbox("Select a state / region", available_states, index=default_idx)
 
st.sidebar.markdown("---")
st.sidebar.markdown("**Model:** Random Forest Classifier")
st.sidebar.markdown("**Test accuracy:** 63.4 %")
st.sidebar.markdown("**Macro-F1:** 0.385")
st.sidebar.caption("Trained on EIA monthly data, 1981 – 2025.")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "[Source data (EIA)](https://www.eia.gov/dnav/pet/pet_crd_crpdn_adc_mbbl_m.htm)"
)


#------------------------------------------------------
#Header — selected state
# -----------------------------------------------------
st.title(f"Maturity outlook — {state}")
 
state_df = df[df["State"] == state].sort_values("Date").copy()
latest = state_df.dropna(subset=GROUP_B_FEATURES).iloc[-1]
features = latest[GROUP_B_FEATURES].values.reshape(1, -1)
predicted_stage = model.predict(features)[0]
 
current_stage = latest["maturity_stage"]
latest_date = latest["Date"]
predicted_date = latest_date + pd.DateOffset(months=12)
 
 
def stage_badge(stage: str) -> str:
    return (
        f"<div style='background-color:{STAGE_COLORS[stage]};"
        f"color:white;padding:10px 14px;border-radius:8px;"
        f"font-weight:700;text-align:center;font-size:18px;'>"
        f"{stage}</div>"
    )
 
 
col1, col2, col3 = st.columns(3)
with col1:
    st.metric(
        label="Latest production",
        value=f"{latest['Production']:,.0f} kbbl/mo",
        delta=f"as of {latest_date.strftime('%b %Y')}",
        delta_color="off",
    )
with col2:
    st.markdown("**Current stage**")
    st.markdown(stage_badge(current_stage), unsafe_allow_html=True)
    st.caption(STAGE_DESC[current_stage])
with col3:
    st.markdown(f"**Predicted stage ({predicted_date.strftime('%b %Y')})**")
    st.markdown(stage_badge(predicted_stage), unsafe_allow_html=True)
    st.caption(STAGE_DESC[predicted_stage])
 
if current_stage != predicted_stage:
    st.info(
        f"⚠️  Stage change predicted: **{current_stage} → {predicted_stage}** within 12 months."
    )
 
st.markdown("---")
 
 
# -----------------------------------------------------------------------------
# Time series with stage coloring
# -----------------------------------------------------------------------------
st.subheader("Production history & maturity labels")
 
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=state_df["Date"], y=state_df["Production"],
    mode="lines", line=dict(color="#222", width=1.0),
    name="Production",
    hovertemplate="%{x|%b %Y}<br>%{y:,.0f} kbbl<extra></extra>",
))
for stage, color in STAGE_COLORS.items():
    sub = state_df[state_df["maturity_stage"] == stage]
    if len(sub):
        fig.add_trace(go.Scatter(
            x=sub["Date"], y=sub["Production"],
            mode="markers", marker=dict(color=color, size=5),
            name=stage,
            hovertemplate="%{x|%b %Y}<br>%{y:,.0f} kbbl<br><b>" + stage + "</b><extra></extra>",
        ))
fig.update_layout(
    height=440, template="plotly_white",
    xaxis_title=None, yaxis_title="Production (kbbl/month)",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(t=30, b=10, l=10, r=10),
)
st.plotly_chart(fig, use_container_width=True)
 
 
# -----------------------------------------------------------------------------
# Predicted-stage probabilities
# -----------------------------------------------------------------------------
try:
    proba = model.predict_proba(features)[0]
    proba_df = pd.DataFrame({
        "Stage": model.classes_,
        "Probability": proba,
    }).sort_values("Probability", ascending=True)
 
    st.subheader("Predicted-stage probabilities")
    fig2 = px.bar(
        proba_df, x="Probability", y="Stage", orientation="h",
        color="Stage", color_discrete_map=STAGE_COLORS,
        text=proba_df["Probability"].apply(lambda v: f"{v:.1%}"),
    )
    fig2.update_layout(
        height=320, template="plotly_white",
        showlegend=False,
        margin=dict(t=10, b=10, l=10, r=10),
        xaxis_tickformat=".0%",
        yaxis_title=None, xaxis_title=None,
    )
    fig2.update_traces(textposition="outside")
    st.plotly_chart(fig2, use_container_width=True)
except Exception:
    pass  # Some classifiers may not expose predict_proba
 
 
# -----------------------------------------------------------------------------
# Forward predictions across all states
# -----------------------------------------------------------------------------
st.markdown("---")
st.subheader("Forward predictions — every reporting state")
 
forward = latest_per_state.copy()
forward["predicted"] = model.predict(forward[GROUP_B_FEATURES])
forward["change"] = forward["maturity_stage"] != forward["predicted"]
 
display = forward[
    ["State", "Date", "Production", "maturity_stage", "predicted", "change"]
].copy()
display.columns = [
    "State", "As of", "Production (kbbl/mo)",
    "Current stage", "Predicted (t+12)", "Change?",
]
display = display.sort_values(
    ["Change?", "Production (kbbl/mo)"], ascending=[False, False]
)
display["As of"] = display["As of"].dt.strftime("%b %Y")
display["Production (kbbl/mo)"] = display["Production (kbbl/mo)"].apply(lambda v: f"{v:,.0f}")
 
st.dataframe(display, use_container_width=True, hide_index=True)
 
n_change = int(forward["change"].sum())
st.caption(
    f"{n_change} of {len(forward)} states are flagged for a stage change within "
    f"the next 12 months. Predictions target {predicted_date.strftime('%B %Y')}."
)
 
# Footer
st.markdown("---")
st.markdown(
    "Built with [Streamlit](https://streamlit.io). "
    "Data: [U.S. Energy Information Administration](https://www.eia.gov/dnav/pet/pet_crd_crpdn_adc_mbbl_m.htm)."
)
 