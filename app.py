import streamlit as st
import pandas as pd
import numpy as np
import pickle, os, time
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Digital Twin — Asset Health Monitor",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = os.path.dirname(os.path.abspath(__file__))
FEATURES = ['temperature', 'vibration', 'pressure', 'current', 'rpm']
HEALTH_MAP = {0: "🟢 Normal", 1: "🟡 Warning", 2: "🔴 Critical"}
HEALTH_COLOR = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c"}

# ── Load Models ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    m = {}
    for name in ['scaler', 'iso_forest', 'rf_classifier', 'gb_regressor']:
        with open(f'{BASE}/models/{name}.pkl', 'rb') as f:
            m[name] = pickle.load(f)
    return m

@st.cache_data
def load_data():
    return pd.read_csv(f'{BASE}/data/sensor_data.csv', parse_dates=['timestamp'])

models = load_models()
df_full = load_data()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/factory.png", width=80)
    st.title("Digital Twin Control")
    st.divider()

    selected_asset = st.selectbox("🏭 Select Asset", df_full['asset_id'].unique())
    st.divider()

    st.subheader("🔧 Live Sensor Input")
    temp  = st.slider("Temperature (°C)",  50.0, 150.0, 76.0, 0.5)
    vib   = st.slider("Vibration (mm/s)",  0.5,  12.0,  2.5,  0.1)
    pres  = st.slider("Pressure (PSI)",    80.0, 220.0, 121.0, 1.0)
    curr  = st.slider("Current (Amps)",    5.0,  35.0,  15.0,  0.5)
    rpm_v = st.slider("RPM",               800.0,2200.0,1500.0,10.0)

    st.divider()
    simulate = st.toggle("▶ Live Simulation", value=False)

# ── Real-time Prediction ──────────────────────────────────────────────────────
def predict(t, v, p, c, r):
    X = np.array([[t, v, p, c, r]])
    Xs = models['scaler'].transform(X)
    health  = models['rf_classifier'].predict(Xs)[0]
    rul     = max(0, models['gb_regressor'].predict(Xs)[0])
    anomaly = models['iso_forest'].predict(Xs)[0] == -1
    score   = models['iso_forest'].decision_function(Xs)[0]
    return health, rul, anomaly, score

health, rul, is_anomaly, a_score = predict(temp, vib, pres, curr, rpm_v)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(f"""
<h1 style='text-align:center; color:#1a73e8;'>
  🏭 AI-Powered Digital Twin Platform
</h1>
<p style='text-align:center; color:gray; font-size:16px;'>
  Real-Time Asset Health Monitoring | Predictive Maintenance | Anomaly Detection
</p>
""", unsafe_allow_html=True)
st.divider()

# ── KPI Cards ─────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
h_color = HEALTH_COLOR[health]
h_label = HEALTH_MAP[health]

with c1:
    st.metric("🌡️ Temperature", f"{temp:.1f} °C", delta=f"{temp-75:.1f} from baseline")
with c2:
    st.metric("📳 Vibration", f"{vib:.2f} mm/s", delta=f"{vib-2.5:.2f} from baseline")
with c3:
    st.metric("💨 Pressure", f"{pres:.0f} PSI", delta=f"{pres-120:.0f} from baseline")
with c4:
    rul_color = "normal" if rul > 300 else ("off" if rul > 100 else "inverse")
    st.metric("⏱️ RUL Estimate", f"{rul:.0f} hrs", delta=None)
with c5:
    anom_txt = "⚠️ ANOMALY" if is_anomaly else "✅ Normal"
    st.metric("🔍 Anomaly Status", anom_txt)

st.divider()

# ── Health Status Banner ──────────────────────────────────────────────────────
st.markdown(f"""
<div style='background:{h_color}22; border-left:6px solid {h_color};
            padding:16px 24px; border-radius:8px; margin-bottom:20px;'>
  <h3 style='color:{h_color}; margin:0;'>{h_label} — {selected_asset}</h3>
  <p style='margin:4px 0 0 0; color:#555;'>
    Remaining Useful Life: <b>{rul:.0f} hours</b> &nbsp;|&nbsp;
    Anomaly Score: <b>{a_score:.3f}</b> &nbsp;|&nbsp;
    {'⚠️ Anomalous behaviour detected — maintenance recommended!' if is_anomaly else '✅ Operating within normal parameters.'}
  </p>
</div>
""", unsafe_allow_html=True)

# ── Main Charts ───────────────────────────────────────────────────────────────
df_asset = df_full[df_full['asset_id'] == selected_asset].tail(200).copy()
df_asset['health_str'] = df_asset['health_label'].map({0:'Normal', 1:'Warning', 2:'Critical'})

tab1, tab2, tab3, tab4 = st.tabs(["📈 Sensor Trends", "🔍 Anomaly Detection", "⏱️ RUL Prediction", "📊 Asset Overview"])

with tab1:
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True,
                        subplot_titles=("Temperature (°C)", "Vibration (mm/s)", "Pressure (PSI)"),
                        vertical_spacing=0.08)
    
    for row, col, color in [(1,'temperature','#e74c3c'), (2,'vibration','#3498db'), (3,'pressure','#2ecc71')]:
        fig.add_trace(go.Scatter(x=df_asset['timestamp'], y=df_asset[col],
                                  mode='lines', line=dict(color=color, width=1.5),
                                  name=col.capitalize()), row=row, col=1)
        # Anomaly markers
        anom = df_asset[df_asset['is_anomaly']==1] if 'is_anomaly' in df_asset else pd.DataFrame()

    fig.update_layout(height=500, showlegend=False,
                      paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0.02)')
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    # Recalculate anomaly scores for asset data
    X_asset = df_asset[FEATURES].values
    X_scaled = models['scaler'].transform(X_asset)
    df_asset['anomaly_score'] = models['iso_forest'].decision_function(X_scaled)
    df_asset['is_anomaly']    = (models['iso_forest'].predict(X_scaled) == -1).astype(int)

    col_a, col_b = st.columns([2, 1])
    with col_a:
        fig2 = go.Figure()
        normal = df_asset[df_asset['is_anomaly']==0]
        anomalies = df_asset[df_asset['is_anomaly']==1]
        fig2.add_trace(go.Scatter(x=normal['timestamp'], y=normal['anomaly_score'],
                                   mode='markers', marker=dict(color='#2ecc71', size=4), name='Normal'))
        fig2.add_trace(go.Scatter(x=anomalies['timestamp'], y=anomalies['anomaly_score'],
                                   mode='markers', marker=dict(color='#e74c3c', size=7, symbol='x'), name='Anomaly'))
        fig2.add_hline(y=0, line_dash='dash', line_color='orange', annotation_text='Decision Boundary')
        fig2.update_layout(title="Isolation Forest Anomaly Score Over Time",
                           xaxis_title="Time", yaxis_title="Anomaly Score",
                           height=350, paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig2, use_container_width=True)

    with col_b:
        n_anom = df_asset['is_anomaly'].sum()
        pct = n_anom / len(df_asset) * 100
        fig3 = go.Figure(go.Pie(
            values=[len(df_asset)-n_anom, n_anom],
            labels=['Normal', 'Anomaly'],
            hole=0.5,
            marker_colors=['#2ecc71', '#e74c3c']
        ))
        fig3.update_layout(title=f"Anomaly Rate: {pct:.1f}%", height=300,
                           paper_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig3, use_container_width=True)

with tab3:
    # RUL prediction over time
    rul_preds = models['gb_regressor'].predict(X_scaled)
    df_asset['rul_predicted'] = rul_preds

    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=df_asset['timestamp'], y=df_asset['rul'],
                               mode='lines', line=dict(color='#3498db', width=2), name='Actual RUL'))
    fig4.add_trace(go.Scatter(x=df_asset['timestamp'], y=df_asset['rul_predicted'],
                               mode='lines', line=dict(color='#e74c3c', width=2, dash='dot'), name='Predicted RUL'))
    fig4.add_hrect(y0=0, y1=200, fillcolor='red', opacity=0.1, annotation_text="Critical Zone")
    fig4.add_hrect(y0=200, y1=400, fillcolor='orange', opacity=0.08, annotation_text="Warning Zone")
    fig4.update_layout(title="Remaining Useful Life (RUL) — Actual vs Predicted",
                       xaxis_title="Time", yaxis_title="RUL (hours)",
                       height=400, paper_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig4, use_container_width=True)

    col_m1, col_m2 = st.columns(2)
    with col_m1:
        mae = np.mean(np.abs(df_asset['rul'] - df_asset['rul_predicted']))
        st.metric("MAE (hours)", f"{mae:.1f}")
    with col_m2:
        from sklearn.metrics import r2_score
        r2 = r2_score(df_asset['rul'], df_asset['rul_predicted'])
        st.metric("R² Score", f"{r2:.4f}")

with tab4:
    all_assets = []
    for aid in df_full['asset_id'].unique():
        sub = df_full[df_full['asset_id']==aid].tail(100)
        X_s = models['scaler'].transform(sub[FEATURES])
        h = models['rf_classifier'].predict(X_s)
        r = models['gb_regressor'].predict(X_s)
        a = (models['iso_forest'].predict(X_s) == -1).astype(int)
        all_assets.append({
            'Asset': aid,
            'Avg Temp (°C)': sub['temperature'].mean().round(1),
            'Avg Vibration': sub['vibration'].mean().round(3),
            'Health Status': HEALTH_MAP[int(np.bincount(h).argmax())],
            'Avg RUL (hrs)': np.mean(r).round(0),
            'Anomaly Rate': f"{a.mean()*100:.1f}%"
        })
    
    df_summary = pd.DataFrame(all_assets)
    st.dataframe(df_summary, use_container_width=True, hide_index=True)

    fig5 = px.bar(df_summary, x='Asset', y='Avg RUL (hrs)',
                   color='Avg RUL (hrs)', color_continuous_scale='RdYlGn',
                   title="Average Remaining Useful Life by Asset")
    fig5.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=350)
    st.plotly_chart(fig5, use_container_width=True)

# ── Live Simulation ───────────────────────────────────────────────────────────
if simulate:
    st.divider()
    st.subheader("▶ Live Simulation — Real-Time Sensor Feed")
    placeholder = st.empty()
    for i in range(30):
        t = 75 + np.random.normal(0, 3) + i * 0.5
        v = 2.5 + np.random.normal(0, 0.2) + i * 0.05
        p = 120 + np.random.normal(0, 5)
        c = 15 + np.random.normal(0, 1)
        r = 1500 + np.random.normal(0, 30)
        h, rul_s, anom, sc = predict(t, v, p, c, r)
        with placeholder.container():
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("🌡️ Temp", f"{t:.1f}°C")
            col2.metric("📳 Vibration", f"{v:.2f} mm/s")
            col3.metric("⏱️ RUL", f"{rul_s:.0f} hrs")
            col4.metric("Status", HEALTH_MAP[h])
        time.sleep(0.5)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<p style='text-align:center; color:gray; font-size:13px;'>
  AI Digital Twin Platform | Built with Python · Scikit-learn · Streamlit · Plotly<br>
  Models: Isolation Forest (Anomaly) · Random Forest (Health) · Gradient Boosting (RUL)
</p>
""", unsafe_allow_html=True)
