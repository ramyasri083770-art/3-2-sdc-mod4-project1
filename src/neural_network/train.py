"""
Training script for all Water Quality Monitoring models.
Run from project root:  python src/neural_network/train.py
"""

import sys
import os

# ── Windows UTF-8 fix: prevent UnicodeEncodeError when stdout is redirected ──
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf8'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        pass  # Python < 3.7

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')      # suppress TF info spam
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')     # suppress oneDNN fp warnings

from src.neural_network.weather_lstm   import WeatherLSTM
from src.neural_network.water_quality_nn import WaterQualityNN
from src.neural_network.hybrid_model   import HybridWaterQualityModel
from src.fuzzy_logic.water_quality_fuzzy import WaterQualityFuzzySystem
from src.utils.metrics import calculate_metrics
from src.utils.visualization import plot_training_history


# ──────────────────────────────────────────────────────────────────────────────
def _check_data():
    """Verify that processed CSV files exist and are non-empty."""
    required = [
        'data/processed/training_data.csv',
        'data/processed/training_weather.csv',
        'data/processed/validation_data.csv',
        'data/processed/validation_weather.csv',
    ]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        print("[train.py] Missing data files — generating synthetic data ...")
        import subprocess, sys
        subprocess.check_call([sys.executable, 'data/synthetic_data_generator.py'])
    for p in required:
        if os.stat(p).st_size < 100:
            raise ValueError(f"Data file is empty or too small: {p}")


# ──────────────────────────────────────────────────────────────────────────────
def train_weather_model():
    """Train LSTM model for weather forecasting."""
    print("\n🌤️  Training Weather LSTM Model...")

    train_data = pd.read_csv('data/processed/training_weather.csv')
    val_data   = pd.read_csv('data/processed/validation_weather.csv')

    feature_cols = ['temperature', 'humidity', 'pressure',
                    'wind_speed', 'precipitation', 'cloud_cover']

    model = WeatherLSTM(sequence_length=24, n_features=len(feature_cols))

    X_train, y_train = model.prepare_sequences(
        train_data[feature_cols].values, fit=True)
    X_val,   y_val   = model.prepare_sequences(
        val_data[feature_cols].values,  fit=False)

    model.build_model(lstm_units=[64, 32], dropout=0.2)
    history = model.train(X_train, y_train, X_val, y_val,
                          epochs=30, batch_size=64)

    os.makedirs('models', exist_ok=True)
    model.save_model('models/lstm_weather.keras', 'models/weather_scaler.pkl')

    print("✅ Weather model trained and saved")
    return model, history


# ──────────────────────────────────────────────────────────────────────────────
def train_water_quality_model():
    """Train LSTM-based neural network for water quality prediction."""
    print("\n💧 Training Water Quality Neural Network...")

    train_data = pd.read_csv('data/processed/training_data.csv')
    val_data   = pd.read_csv('data/processed/validation_data.csv')

    model = WaterQualityNN(sequence_length=24, n_features=6)

    X_train, y_train = model.prepare_sequences(train_data, fit=True)
    X_val,   y_val   = model.prepare_sequences(val_data,  fit=False)

    model.build_model(layers=[128, 64, 32], dropout=0.2)
    history = model.train(X_train, y_train, X_val, y_val,
                          epochs=30, batch_size=64)

    model.save_model(
        'models/water_quality_nn.keras',
        'models/water_scaler.pkl',
        'models/water_target_scaler.pkl'
    )

    print("✅ Water quality model trained and saved")
    return model, history


# ──────────────────────────────────────────────────────────────────────────────
def train_fuzzy_system():
    """Create and save the fuzzy logic system (no training required)."""
    print("\n🔮 Creating Fuzzy Logic System...")

    fuzzy_system = WaterQualityFuzzySystem()

    # Quick sanity check
    result = fuzzy_system.assess_water_quality(
        ph=7.0, temperature=20.0, turbidity=1.5, dissolved_oxygen=8.0)
    print(f"   Fuzzy check → score={result['score']:.1f}, "
          f"category={result['category']}")

    os.makedirs('models', exist_ok=True)
    fuzzy_system.save_model('models/fuzzy_model.pkl')

    print("✅ Fuzzy system created and saved")
    return fuzzy_system


# ──────────────────────────────────────────────────────────────────────────────
def train_hybrid_model():
    """Build and save the hybrid model architecture."""
    print("\n🤝 Building Hybrid Model...")

    hybrid_model = HybridWaterQualityModel(
        weather_sequence_length=24,
        water_sequence_length=24
    )
    hybrid_model.build_model(weather_features=6, water_features=6)

    os.makedirs('models', exist_ok=True)
    hybrid_model.save_model('models/hybrid_model.keras')

    print("✅ Hybrid model architecture saved")
    return hybrid_model


# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  WATER QUALITY MONITORING — MODEL TRAINING")
    print("=" * 55)

    # 1. Ensure data exists
    _check_data()

    # 2. Fuzzy system (fast — no training needed)
    fuzzy_system = train_fuzzy_system()

    # 3. Weather LSTM
    weather_model, weather_history = train_weather_model()

    # 4. Water-quality NN
    water_model, water_history = train_water_quality_model()

    # 5. Hybrid model (architecture only — training needs aligned sequences)
    hybrid_model = train_hybrid_model()

    # 6. Plot training curves
    try:
        plot_training_history(weather_history, "Weather LSTM")
        plot_training_history(water_history,   "Water Quality NN")
    except Exception as e:
        print(f"[Warning] Could not plot training history: {e}")

    print("\n" + "=" * 55)
    print("✅  All models trained and saved successfully!")
    print("Models saved in 'models/' directory:")
    for f in [
        'models/fuzzy_model.pkl',
        'models/lstm_weather.keras',
        'models/weather_scaler.pkl',
        'models/water_quality_nn.keras',
        'models/water_scaler.pkl',
        'models/water_target_scaler.pkl',
        'models/hybrid_model.keras',
    ]:
        status = "✔" if os.path.exists(f) else "✗ MISSING"
        print(f"  {status}  {f}")
    print("=" * 55)


if __name__ == "__main__":
    main()