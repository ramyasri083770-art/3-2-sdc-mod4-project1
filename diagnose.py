"""
Diagnostic: captures all warnings and errors from the training pipeline.
"""
import warnings
import sys
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'
os.environ['PYTHONUTF8'] = '1'

# Capture all warnings
warnings.filterwarnings('always')

import logging
logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, os.path.abspath('.'))

print("=" * 60)
print("DIAGNOSTIC REPORT")
print("=" * 60)

# 1) Test fuzzy system
print("\n[1] Testing Fuzzy System...")
try:
    from src.fuzzy_logic.water_quality_fuzzy import WaterQualityFuzzySystem
    fs = WaterQualityFuzzySystem()
    r = fs.assess_water_quality(ph=7.0, temperature=20.0, turbidity=1.5, dissolved_oxygen=8.0)
    print(f"    OK -> score={r['score']}, category={r['category']}")
except Exception as e:
    print(f"    ERROR: {e}")
    import traceback; traceback.print_exc()

# 2) Test feature_engineering fillna deprecation
print("\n[2] Testing FeatureEngineer (FutureWarning check)...")
try:
    import pandas as pd
    import numpy as np
    from src.data_preprocessing.feature_engineering import FeatureEngineer
    fe = FeatureEngineer()
    dummy = pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=100, freq='h'),
        'ph': np.random.uniform(6, 8, 100),
        'turbidity': np.random.uniform(0, 5, 100),
        'dissolved_oxygen': np.random.uniform(5, 10, 100),
        'quality_score': np.random.uniform(30, 90, 100),
        'temperature': np.random.uniform(15, 30, 100),
    })
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        result = fe.engineer_water_features(dummy)
        if w:
            for warning in w:
                print(f"    WARNING [{warning.category.__name__}]: {warning.message}")
        else:
            print("    OK -> no warnings")
except Exception as e:
    print(f"    ERROR: {e}")
    import traceback; traceback.print_exc()

# 3) Test WeatherLSTM build_model (input_shape warning)
print("\n[3] Testing WeatherLSTM build_model (input_shape deprecation check)...")
try:
    import tensorflow as tf
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        from src.neural_network.weather_lstm import WeatherLSTM
        wm = WeatherLSTM(sequence_length=10, n_features=6)
        wm.build_model()
        if w:
            for warning in w:
                print(f"    WARNING [{warning.category.__name__}]: {warning.message}")
        else:
            print("    OK -> no warnings")
except Exception as e:
    print(f"    ERROR: {e}")
    import traceback; traceback.print_exc()

# 4) Test WaterQualityNN build_model
print("\n[4] Testing WaterQualityNN build_model...")
try:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        from src.neural_network.water_quality_nn import WaterQualityNN
        wqnn = WaterQualityNN(sequence_length=10, n_features=6)
        wqnn.build_model()
        if w:
            for warning in w:
                print(f"    WARNING [{warning.category.__name__}]: {warning.message}")
        else:
            print("    OK -> no warnings")
except Exception as e:
    print(f"    ERROR: {e}")
    import traceback; traceback.print_exc()

# 5) Test DecisionMaker
print("\n[5] Testing DecisionMaker...")
try:
    from src.integration.decision_maker import DecisionMaker
    dm = DecisionMaker()
    result = dm.combine(fuzzy_score=70.0, neural_score=65.0)
    print(f"    OK -> {result}")
except Exception as e:
    print(f"    ERROR: {e}")
    import traceback; traceback.print_exc()

# 6) Check metrics.py for MAPE zero division
print("\n[6] Testing metrics (MAPE zero-division check)...")
try:
    import numpy as np
    from src.utils.metrics import calculate_metrics
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 2.1, 3.1])
    m = calculate_metrics(y_true, y_pred)
    print(f"    OK -> {m}")
    # test with zeros
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        y_true_zero = np.array([0.0, 2.0, 3.0])
        m2 = calculate_metrics(y_true_zero, y_pred)
        if w:
            for warning in w:
                print(f"    WARNING [{warning.category.__name__}]: {warning.message}")
        else:
            print("    Metrics with zeros: OK (no warnings)")
except Exception as e:
    print(f"    ERROR: {e}")
    import traceback; traceback.print_exc()

# 7) Check visualization
print("\n[7] Checking visualization imports...")
try:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        from src.utils import visualization
        if w:
            for warning in w:
                print(f"    WARNING [{warning.category.__name__}]: {warning.message}")
        else:
            print("    OK -> no warnings on import")
except Exception as e:
    print(f"    ERROR: {e}")
    import traceback; traceback.print_exc()

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)
