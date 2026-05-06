import unittest
import numpy as np
from src.fuzzy_logic.water_quality_fuzzy import WaterQualityFuzzySystem
from src.neural_network.weather_lstm import WeatherLSTM
from src.integration.fuzzy_nn_integrator import FuzzyNNIntegrator

class TestIntegration(unittest.TestCase):
    
    def setUp(self):
        self.integrator = FuzzyNNIntegrator()
        self.fuzzy_system = WaterQualityFuzzySystem()
        
    def test_fuzzy_assessment(self):
        """Test fuzzy logic assessment"""
        # Test good water quality
        result = self.fuzzy_system.assess_water_quality(
            ph=7.2,
            temperature=22.0,
            turbidity=1.5,
            dissolved_oxygen=8.0
        )
        self.assertIsNotNone(result)
        self.assertIn(result['category'], ['Good', 'Moderate', 'Poor'])
        self.assertTrue(0 <= result['score'] <= 100)
        
        # Test poor water quality
        result = self.fuzzy_system.assess_water_quality(
            ph=4.5,
            temperature=35.0,
            turbidity=8.0,
            dissolved_oxygen=2.0
        )
        self.assertEqual(result['category'], 'Poor')
        
    def test_integrator_alerts(self):
        """Test alert generation"""
        current = {
            'score': 45,
            'category': 'Moderate',
            'ph': 6.8,
            'temperature': 23.0,
            'turbidity': 3.5,
            'dissolved_oxygen': 4.5
        }
        
        predictions = [42, 38, 35, 32, 30, 28]
        thresholds = {'warning': 40, 'critical': 30}
        
        alerts = self.integrator.generate_alerts(current, predictions, thresholds)
        
        self.assertTrue(len(alerts) > 0)
        
    def test_recommendations(self):
        """Test recommendation generation"""
        assessment = {
            'score': 35,
            'category': 'Poor',
            'ph': 5.5,
            'temperature': 28.0,
            'turbidity': 6.0,
            'dissolved_oxygen': 3.0
        }
        
        recommendations = self.integrator.get_recommendations(assessment)
        self.assertTrue(len(recommendations) > 0)
        self.assertTrue(any('acidic' in rec.lower() for rec in recommendations))
        self.assertTrue(any('oxygen' in rec.lower() for rec in recommendations))

if __name__ == '__main__':
    unittest.main()