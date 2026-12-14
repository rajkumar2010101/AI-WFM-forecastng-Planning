"""Connect Center AI - call volume forecasting and workforce planning.

Install: pip install streamlit pandas numpy plotly statsmodels scikit-learn openpyxl anthropic
Run:     streamlit run connect_center_ai.py
"""
import io
import math
import os
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Connect Center AI", page_icon="🎧", layout="wide")

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
TEAL, AMBER, CORAL, MUTED = "#2DD4BF", "#FBBF24", "#FB7185", "#94A3B8"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;700&display=swap');
.stApp {background:#0C1626; font-family:'IBM Plex Sans',sans-serif;}
[data-testid="stSidebar"] {background:#111F35;}
h1,h2,h3,p,label {color:#E8EEF7 !important; font-family:'IBM Plex Sans',sans-serif;}
[data-testid="stMetric"] {background:#132440; border-top:3px solid #2DD4BF; border-radius:8px; padding:16px;}
[data-testid="stMetricValue"] {color:#FFFFFF; font-variant-numeric:tabular-nums;}
.hero {padding:24px 28px; border-radius:12px; margin-bottom:20px;
       background:linear-gradient(105deg,#134E4A 0%,#132440 60%);}
.hero h1 {margin:0; padding:0; font-size:2rem;}
.hero p {margin:6px 0 0; opacity:.8;}
.stButton>button, .stDownloadButton>button {background:#2DD4BF; color:#06201D; border:0; font-weight:700;}
.stButton>button p, .stDownloadButton>button p {color:#06201D !important;}
</style>""", unsafe_allow_html=True)


def style(fig, height=380):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=height, margin=dict(l=10, r=10, t=30, b=10),
                      font_family="IBM Plex Sans", legend=dict(orientation="h", y=1.12))
    return fig


# ---------- Data ----------
@st.cache_data
def load_data(content, name):
    buf = io.BytesIO(content)
    df = pd.read_csv(buf) if name.lower().endswith(".csv") else pd.read_excel(buf)
    missing = [c for c in ["Year", "Week"] + DAYS if c not in df.columns]
    if missing:
        raise ValueError(f"Add these columns to your file: {', '.join(missing)}")
    key = df["Year"].astype(int).astype(str) + "-W" + df["Week"].astype(int).astype(str).str.zfill(2) + "-1"
    df["Date"] = pd.to_datetime(key, format="%G-W%V-%u", errors="coerce")
    df[DAYS] = df[DAYS].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Date"] + DAYS).sort_values("Date").drop_duplicates("Date", keep="last")
    return df.set_index("Date")


@st.cache_data
def demo_data():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-06", periods=100, freq="W-MON")
    season = 1 + 0.12 * np.sin(np.arange(100) * 2 * np.pi / 52)
    data = {d: (b * season + np.arange(100) * 1.2 + rng.normal(0, 35, 100)).round()
            for d, b in zip(DAYS, [1250, 1100, 1040, 1000, 920])}
    df = pd.DataFrame(data, index=pd.Index(dates, name="Date"))
    df.iloc[60] *= 1.35  # a spike for the anomaly detector to find
    return df.round()


# ---------- Forecasting ----------
def predict(y, model):
    """One-week-ahead forecast from a 1-D array of history."""
    if model == "4-week average":
        return float(np.mean(y[-4:]))
    if model == "ARIMA":
        return float(ARIMA(y, order=(1, 1, 1)).fit().forecast(1)[0])
    if model == "Holt-Winters":
        seasonal = "add" if len(y) >= 104 else None
        fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal=seasonal,
                                   seasonal_periods=52 if seasonal else None).fit()
        return float(fit.forecast(1)[0])
    lags = 4  # Random Forest trained on the previous four weeks
    X = np.array([y[i - lags:i] for i in range(lags, len(y))])
    rf = RandomForestRegressor(n_estimators=80, min_samples_leaf=2, random_state=42).fit(X, y[lags:])
    return float(rf.predict([y[-lags:]])[0])


MODELS = ["ARIMA", "Holt-Winters", "Random Forest", "4-week average"]


@st.cache_data(show_spinner="Testing models on recent weeks...")
def run_forecast(df, choice):
    """Walk-forward backtest, then forecast. 'Auto' picks the lowest-error model per day."""
    folds = min(8, len(df) - 8)
    rows = []
    for day in DAYS:
        y = df[day].to_numpy(float)
        scores = {}
        for m in (MODELS if choice == "Auto (AI picks best)" else [choice]):
            try:
                preds = np.array([predict(y[:i], m) for i in range(len(y) - folds, len(y))])
                actual = y[-folds:]
                mape = np.mean(np.abs(actual - preds)[actual != 0] / actual[actual != 0]) * 100
                scores[m] = (mape, np.std(actual - preds), predict(y, m))
            except Exception:
                continue
        if not scores:
            raise ValueError(f"No model could fit {day}. Try another forecast engine.")
        best = min(scores, key=lambda k: scores[k][0])
        mape, sd, fc = scores[best]
        fc = max(fc, 0)
        rows.append({"Day": day, "Model": best, "Forecast": round(fc), "Low": round(max(fc - 1.28 * sd, 0)),
                     "High": round(fc + 1.28 * sd), "Error %": round(float(mape), 1)})
    return pd.DataFrame(rows)


@st.cache_data
def anomalies(df):
    flags = IsolationForest(contamination=0.05, random_state=42).fit_predict(df[DAYS])
    out = df.loc[flags == -1, DAYS].copy()
    out["vs typical %"] = ((out.sum(axis=1) / df[DAYS].sum(axis=1).median() - 1) * 100).round(1)
    return out


# ---------- Staffing (Erlang C) ----------
def erlang_c(calls_per_hour, aht, target_sl, answer_sec, max_occ):
    load = calls_per_hour * aht / 3600
    if load <= 0:
        return 0, 1.0, 0.0
    b, n = 1.0, 0
    while True:
        n += 1
        b = load * b / (n + load * b)  # Erlang B recursion
        if n <= load:
            continue
        wait_prob = n * b / (n - load * (1 - b))
        sl = 1 - wait_prob * math.exp(-(n - load) * answer_sec / aht)
        if sl >= target_sl and load / n <= max_occ:
            return n, sl, load / n


def staffing(fc, p):
    rows = []
    for _, r in fc.iterrows():
        calls = r["Forecast"] * (1 + p["change"] / 100)
        agents, sl, occ = erlang_c(calls / p["open"], p["aht"], p["sl"], p["asa"], p["occ"])
        fte = agents * p["open"] / p["shift"] / (1 - p["shrink"])
        rows.append({"Day": r["Day"], "Calls": round(calls), "Agents on phones": agents,
                     "FTE required": round(fte, 1), "Service level %": round(sl * 100, 1),
                     "Occupancy %": round(occ * 100, 1)})
    return pd.DataFrame(rows)


# ---------- AI analyst ----------
def ask_claude(key, question, context):
    import anthropic
    msg = anthropic.Anthropic(api_key=key).messages.create(
        model="claude-sonnet-5-5", max_tokens=4000,
        system="You are a contact center workforce analyst. Use only the data given. Be concise and actionable.",
        messages=[{"role": "user", "content": f"{context}\n\nQuestion: {question}"}])
    return "".join(b.text for b in msg.content if b.type == "text")


# ---------- Login ----------
if not st.session_state.get("logged_in"):
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.markdown('<div class="hero"><h1>🎧 Connect Center AI</h1><p>Forecast calls. Plan your team.</p></div>',
                    unsafe_allow_html=True)
        user = st.text_input("Username")
        pw = st.text_input("Password", type="password")
        if st.button("Sign in"):
            # Set APP_USER and APP_PASSWORD before sharing this app
            if user == os.getenv("APP_USER", "admin") and pw == os.getenv("APP_PASSWORD", "password123"):
                st.session_state.logged_in = True
                st.rerun()
            st.error("Wrong username or password.")
    st.stop()

# ---------- Dashboard ----------
with st.sidebar:
    st.header("Data and forecast")
    file = st.file_uploader("Call volume file", type=["csv", "xlsx"])
    demo = st.toggle("Use demo data", value=False)
    choice = st.selectbox("Forecast engine", ["Auto (AI picks best)"] + MODELS)
    st.header("Staffing assumptions")
    p = dict(
        aht=st.number_input("Average handle time (sec)", 30, 3600, 300),
        open=st.number_input("Hours open per day", 1.0, 24.0, 10.0),
        shift=st.number_input("Paid hours per FTE per day", 1.0, 12.0, 8.0),
        sl=st.slider("Service level target %", 50, 99, 80) / 100,
        asa=st.number_input("Answer within (sec)", 1, 600, 20),
        shrink=st.slider("Shrinkage %", 0, 60, 30) / 100,
        occ=st.slider("Maximum occupancy %", 60, 95, 85) / 100,
        change=st.slider("What-if: volume change %", -30, 50, 0),
    )
    api_key = st.text_input("Anthropic API key (optional)", type="password") or os.getenv("ANTHROPIC_API_KEY")
    if st.button("Sign out"):
        st.session_state.logged_in = False
        st.rerun()

st.markdown('<div class="hero"><h1>Workforce intelligence</h1>'
            '<p>Next week’s call volume, the people it needs, and what looks unusual.</p></div>',
            unsafe_allow_html=True)

if not file and not demo:
    st.info("Upload a file with Year, Week and Mon–Fri columns, or turn on demo data.")
    st.stop()
try:
    df = demo_data() if demo else load_data(file.getvalue(), file.name)
    if len(df) < 6:
        raise ValueError("At least 6 weeks of history are needed.")
    fc = run_forecast(df, choice)
except Exception as e:
    st.error(str(e))
    st.stop()

plan = staffing(fc, p)
odd = anomalies(df)
week_start = df.index[-1] + pd.Timedelta(weeks=1)
last_total = df[DAYS].iloc[-1].sum()

k = st.columns(4)
k[0].metric("Forecast calls", f"{plan['Calls'].sum():,}",
            f"{(plan['Calls'].sum() / last_total - 1) * 100:+.1f}% vs last week" if last_total else None)
k[1].metric("Average FTE per day", f"{plan['FTE required'].mean():.1f}")
k[2].metric("Peak day", plan.loc[plan["Calls"].idxmax(), "Day"])
k[3].metric("Typical forecast error", f"{fc['Error %'].mean():.1f}%")

t1, t2, t3, t4 = st.tabs(["Forecast", "FTE plan", "Patterns and anomalies", "AI analyst"])

with t1:
    st.subheader(f"Week of {week_start:%d %b %Y}")
    hist = df[DAYS].sum(axis=1).tail(52)
    total = fc["Forecast"].sum()
    fig = go.Figure(go.Scatter(x=hist.index, y=hist, name="Actual", fill="tozeroy",
                               line=dict(color=TEAL, width=2), fillcolor="rgba(45,212,191,.12)"))
    fig.add_trace(go.Scatter(x=[hist.index[-1], week_start], y=[hist.iloc[-1], total], name="Forecast",
                             mode="lines+markers", line=dict(color=AMBER, width=3, dash="dot")))
    st.plotly_chart(style(fig), use_container_width=True)
    daily = go.Figure(go.Bar(x=fc["Day"], y=fc["Forecast"], marker_color=TEAL, text=fc["Forecast"],
                             error_y=dict(type="data", array=fc["High"] - fc["Forecast"], color=MUTED)))
    st.plotly_chart(style(daily, 320), use_container_width=True)
    st.dataframe(fc, hide_index=True, use_container_width=True)
    st.caption("Low and High are an approximate 80% range based on recent backtest errors.")

with t2:
    fig = go.Figure(go.Bar(x=plan["Day"], y=plan["FTE required"], name="FTE required",
                           marker_color=TEAL, text=plan["FTE required"]))
    fig.add_trace(go.Scatter(x=plan["Day"], y=plan["Agents on phones"], name="Agents on phones",
                             line=dict(color=AMBER, width=3)))
    st.plotly_chart(style(fig), use_container_width=True)
    st.dataframe(plan, hide_index=True, use_container_width=True)
    st.caption("Erlang C, assuming calls arrive evenly through the day. Peak intervals may need more agents.")
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        fc.to_excel(w, sheet_name="Forecast", index=False)
        plan.to_excel(w, sheet_name="FTE plan", index=False)
        pd.DataFrame(p.items(), columns=["Assumption", "Value"]).to_excel(w, sheet_name="Assumptions", index=False)
    st.download_button("Download plan (Excel)", out.getvalue(), f"fte_plan_{week_start:%Y_%m_%d}.xlsx")

with t3:
    heat = df[DAYS].tail(26)
    fig = px.imshow(heat.T, x=heat.index, aspect="auto", color_continuous_scale="Teal")
    st.plotly_chart(style(fig, 300), use_container_width=True)
    st.subheader("Unusual weeks")
    st.caption("Isolation Forest flags about 5% of weeks as the most unusual. Check for holidays or outages.")
    st.dataframe(odd, use_container_width=True)

with t4:
    st.write("Ask about your forecast. Summary figures (not your file) are sent to Anthropic’s API.")
    question = st.text_area("Question", "What are the staffing risks next week and what should I do?")
    if st.button("Ask the analyst"):
        if not api_key:
            st.warning("Add an Anthropic API key in the sidebar.")
        else:
            context = (f"Forecast:\n{fc.to_csv(index=False)}\nStaffing:\n{plan.to_csv(index=False)}\n"
                       f"Last 8 weeks:\n{df[DAYS].tail(8).to_csv()}\nUnusual weeks:\n{odd.tail(5).to_csv()}\n"
                       f"Assumptions: {p}")
            try:
                with st.spinner("Analyzing..."):
                    st.session_state.answer = ask_claude(api_key, question, context)
            except Exception as e:
                st.error(f"The AI request failed: {e}")
    if "answer" in st.session_state:
        st.markdown(st.session_state.answer)