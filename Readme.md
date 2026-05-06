# Water Quality Monitoring Project - AI & Soft Computing

This project monitors water quality in real-time and provides future forecasts using a hybrid model that combines **Fuzzy Logic** and **LSTM Neural Networks**.

## Installation

1.  Clone the repository and ensure you have Python 3.10+ installed.
2.  Set up a virtual environment:
    ```powershell
    python -m venv venv
    .\venv\Scripts\activate
    ```
3.  Install dependencies:
    ```powershell
    pip install numpy pandas tensorflow scikit-learn joblib matplotlib seaborn plotly streamlit flask flask-cors requests
    ```

## Usage

### 1. Training (Generate Synthetic Data & Models)
To generate the necessary datasets and train the AI models:
```powershell
# Set environment for terminal compatibility
$env:PYTHONUTF8=1; $env:TF_ENABLE_ONEDNN_OPTS=0

# Run training
.\venv\Scripts\python.exe src/neural_network/train.py
```

### 2. Run the Backend API
Start the Flask server to handle calculation and forecast processing:
```powershell
$env:PYTHONPATH="."; $env:PYTHONUTF8=1
.\venv\Scripts\python.exe api/app.py
```

### 3. Start the Interactive Dashboard
Launch the Streamlit web interface:
```powershell
.\venv\Scripts\python.exe -m streamlit run dashboard/dashboard.py
```

### 4. System Diagnostics
To verify all models and integrations are working:
```powershell
.\venv\Scripts\python.exe diagnose.py
```

## Features
- **Fuzzy Inference**: Mamdani-style scoring for current water parameters.
- **LSTM Forecasting**: Weather-aware time-series predictions for the next 48 hours.
- **Interactive Visuals**: Real-time trend graphs and alerts.
- **Automated Data**: Synthetic generator for simulation.