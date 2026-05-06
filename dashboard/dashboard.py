import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import requests
import time
from datetime import datetime, timedelta

# Page config
st.set_page_config(
    page_title="Water Quality Monitoring Dashboard",
    page_icon="💧",
    layout="wide"
)

# Title
st.title("💧 Water Quality Monitoring System")
st.markdown("Real-time water quality monitoring with fuzzy logic and neural network predictions")

# Sidebar
st.sidebar.header("Configuration")
api_url = st.sidebar.text_input("API URL", "http://localhost:5000")
update_interval = st.sidebar.slider("Update Interval (seconds)", 5, 60, 10)

# Initialize session state for historical data
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = pd.DataFrame(columns=[
        'timestamp', 'ph', 'temperature', 'turbidity', 
        'dissolved_oxygen', 'conductivity', 'total_dissolved_solids',
        'quality_score', 'quality_category'
    ])

# Initialize session state for mock weather
if 'mock_weather' not in st.session_state:
    st.session_state.mock_weather = pd.DataFrame(np.random.rand(48, 6), columns=[
        'temperature', 'humidity', 'pressure', 'wind_speed', 'precipitation', 'cloud_cover'
    ])

# Main layout with tabs
tab1, tab2 = st.tabs(["🔍 Real-time Assessment", "🔮 Quality Forecasting"])

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    # Current parameters inputs
    with col1:
        st.subheader("pH Level")
        ph = st.number_input("pH Value", min_value=0.0, max_value=14.0, value=7.2, step=0.1, key="assess_ph")
    with col2:
        st.subheader("Temperature")
        temperature = st.number_input("Temp (°C)", min_value=0.0, max_value=40.0, value=22.5, step=0.1, key="assess_temp")
    with col3:
        st.subheader("Turbidity")
        turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, max_value=10.0, value=2.3, step=0.1, key="assess_turb")
    with col4:
        st.subheader("Dissolved Oxygen")
        do = st.number_input("DO (mg/L)", min_value=0.0, max_value=15.0, value=6.8, step=0.1, key="assess_do")

    if st.button("Assess Water Quality", type="primary"):
        with st.spinner("Assessing..."):
            try:
                response = requests.post(
                    f"{api_url}/api/assess",
                    json={"ph": ph, "temperature": temperature, "turbidity": turbidity, "dissolved_oxygen": do}
                )
                if response.status_code == 200:
                    result = response.json()
                    st.success("Assessment Complete!")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Quality Score", f"{result['assessment']['score']:.1f}")
                    c2.metric("Category", result['assessment']['category'])
                    c3.metric("Confidence", "High")
                    
                    st.subheader("Recommendations")
                    for rec in result['recommendations']: st.info(rec)
                    
                    # Add to historical data
                    new_row = pd.DataFrame([{
                        'timestamp': datetime.now(), 'ph': ph, 'temperature': temperature,
                        'turbidity': turbidity, 'dissolved_oxygen': do,
                        'conductivity': 350.0, 'total_dissolved_solids': 250.0, # Default mocks
                        'quality_score': result['assessment']['score'],
                        'quality_category': result['assessment']['category']
                    }])
                    st.session_state.historical_data = pd.concat([st.session_state.historical_data, new_row], ignore_index=True)
            except Exception as e: st.error(f"Error: {e}")

    st.divider()
    if not st.session_state.historical_data.empty:
        st.subheader("Recent Parameters History")
        st.dataframe(st.session_state.historical_data.sort_values('timestamp', ascending=False).head(10), use_container_width=True)

with tab2:
    st.subheader("Future Water Quality Forecasting")
    forecast_hours = st.slider("Forecast Horizon (Hours)", 6, 48, 24)
    
    if st.button("Generate Forecast"):
        if len(st.session_state.historical_data) < 5:
            st.warning("Needs at least 5 assessment points for meaningful forecast (demo uses mocks if empty)")
            # Add some mock history if empty
            if st.session_state.historical_data.empty:
                mock_hist = []
                for i in range(24):
                    mock_hist.append({
                        'timestamp': datetime.now() - timedelta(hours=24-i),
                        'ph': 7.0 + np.random.rand()*0.5, 'temperature': 20.0 + np.random.rand()*5,
                        'turbidity': 1.0 + np.random.rand()*2, 'dissolved_oxygen': 7.0 + np.random.rand()*2,
                        'conductivity': 300, 'total_dissolved_solids': 200,
                        'quality_score': 80.0 - i*0.2, 'quality_category': 'Good'
                    })
                st.session_state.historical_data = pd.DataFrame(mock_hist)

        with st.spinner("Running forecast models..."):
            try:
                # Prepare data for API
                payload = {
                    "historical_weather": st.session_state.mock_weather.iloc[-24:].values.tolist(),
                    "historical_water_quality": st.session_state.historical_data.iloc[-24:].copy().to_dict('records'),
                    "forecast_hours": forecast_hours
                }
                # Fix timestamp for JSON serialization
                for d in payload['historical_water_quality']:
                   if isinstance(d['timestamp'], datetime):
                       d['timestamp'] = d['timestamp'].isoformat()

                response = requests.post(f"{api_url}/api/forecast", json=payload)
                if response.status_code == 200:
                    res = response.json()
                    st.success("Forecast Model Execution Successful")
                    
                    # Alerts section
                    if res.get('alerts'):
                        st.subheader("⚠️ Alerts")
                        for alert in res['alerts']:
                            if alert['level'] == 'critical': st.error(alert['message'])
                            else: st.warning(alert['message'])
                    
                    # Plotly chart
                    preds = res['predictions']
                    future_times = [datetime.now() + timedelta(hours=i+1) for i in range(len(preds))]
                    
                    fig = go.Figure()
                    # Historical line
                    fig.add_trace(go.Scatter(
                        x=st.session_state.historical_data['timestamp'], 
                        y=st.session_state.historical_data['quality_score'],
                        name="Historical Quality", line=dict(color='blue')
                    ))
                    # Forecast line
                    fig.add_trace(go.Scatter(
                        x=future_times, y=preds,
                        name="Predicted Quality", line=dict(color='orange', dash='dash', width=3)
                    ))
                    fig.update_layout(title=f"{forecast_hours}h Water Quality Forecast", xaxis_title="Time", yaxis_title="Quality Score")
                    st.plotly_chart(fig, use_container_width=True)
            except Exception as e: st.error(f"Error in forecast: {e}")

# Auto-refresh
if st.sidebar.checkbox("Enable Auto-refresh"):
    st.sidebar.info(f"Rerunning dashboard every {update_interval}s")
    time.sleep(update_interval)
    st.rerun()