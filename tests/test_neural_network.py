"""
Unit tests for the neural network components.
Uses simple smoke / shape tests so they run quickly without a GPU.
"""

import sys, os, unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress TF verbose output during tests
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import warnings
warnings.filterwarnings('ignore')


class TestWeatherLSTM(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.neural_network.weather_lstm import WeatherLSTM
        cls.model = WeatherLSTM(sequence_length=12, n_features=6)
        cls.model.build_model(lstm_units=[32, 16], dropout=0.1)

    def test_model_built(self):
        self.assertIsNotNone(self.model.model)

    def test_prepare_sequences_shape(self):
        data = np.random.rand(100, 6).astype(np.float32)
        X, y = self.model.prepare_sequences(data, fit=True)
        self.assertEqual(X.shape, (88, 12, 6))   # 100-12 = 88
        self.assertEqual(y.shape, (88, 6))

    def test_predict_shape(self):
        data = np.random.rand(100, 6).astype(np.float32)
        X, y = self.model.prepare_sequences(data, fit=True)
        preds = self.model.predict(X[:4])
        self.assertEqual(preds.shape[1], 6)


class TestWaterQualityNN(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import pandas as pd
        from src.neural_network.water_quality_nn import WaterQualityNN

        # Build a minimal valid DataFrame
        np.random.seed(0)
        n = 200
        cls.df = pd.DataFrame({
            'ph':                  np.random.uniform(6.5, 8.5, n),
            'temperature':         np.random.uniform(15, 30, n),
            'turbidity':           np.random.uniform(0.5, 5, n),
            'dissolved_oxygen':    np.random.uniform(5, 12, n),
            'conductivity':        np.random.uniform(200, 400, n),
            'total_dissolved_solids': np.random.uniform(150, 350, n),
            'quality_score':       np.random.uniform(30, 90, n),
        })

        cls.nn = WaterQualityNN(sequence_length=24, n_features=6)
        cls.nn.build_model(layers=[64, 32, 16], dropout=0.1)

    def test_model_built(self):
        self.assertIsNotNone(self.nn.model)

    def test_n_features(self):
        # feature_cols should exclude quality_score (target) and non-numeric
        feature_cols = [c for c in self.df.columns
                        if c not in ['timestamp', 'quality_score']
                        and self.df[c].dtype in ['float64', 'int64']]
        self.assertEqual(len(feature_cols), 6)

    def test_prepare_sequences_shape(self):
        X, y = self.nn.prepare_sequences(self.df, fit=True)
        expected_n = len(self.df) - 24   # 200 - 24 = 176
        self.assertEqual(X.shape[0], expected_n)
        self.assertEqual(X.shape[1], 24)
        self.assertEqual(X.shape[2], 6)
        self.assertEqual(y.shape[0], expected_n)

    def test_predict_shape(self):
        X, _ = self.nn.prepare_sequences(self.df, fit=True)
        preds = self.nn.predict(X[:5])
        self.assertEqual(preds.shape[0], 5)


class TestHybridModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.neural_network.hybrid_model import HybridWaterQualityModel
        cls.model = HybridWaterQualityModel(
            weather_sequence_length=12,
            water_sequence_length=12
        )
        cls.model.build_model(weather_features=6, water_features=6)

    def test_model_built(self):
        self.assertIsNotNone(self.model.model)

    def test_predict_output_count(self):
        X_w = np.random.rand(4, 12, 6).astype(np.float32)
        X_wq = np.random.rand(4, 12, 6).astype(np.float32)
        outputs = self.model.predict(X_w, X_wq)
        # Should return 3 output tensors (quality_score, ph_output, do_output)
        self.assertEqual(len(outputs), 3)
        self.assertEqual(outputs[0].shape[0], 4)


if __name__ == '__main__':
    unittest.main(verbosity=2)
