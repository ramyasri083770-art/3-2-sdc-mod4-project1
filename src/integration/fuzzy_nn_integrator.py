import numpy as np
import pandas as pd
import os
from typing import Dict, List, Tuple
from ..fuzzy_logic.water_quality_fuzzy import WaterQualityFuzzySystem
from ..neural_network.weather_lstm import WeatherLSTM
from ..neural_network.water_quality_nn import WaterQualityNN

class FuzzyNNIntegrator:
    def __init__(self):
        self.fuzzy_system = WaterQualityFuzzySystem()
        self.weather_model = WeatherLSTM()
        self.water_quality_model = WaterQualityNN()
        self.integration_weights = {
            'fuzzy': 0.4,
            'neural': 0.6
        }
    
    def load_models(self, fuzzy_path, weather_path, water_quality_path):
        """Load all trained models"""
        if os.path.exists(fuzzy_path):
            self.fuzzy_system = WaterQualityFuzzySystem.load_model(fuzzy_path)
        
        # LSTM models use their internal load_model
        if os.path.exists(weather_path):
            # Try specific name from train.py first, then fallback to derived name
            dir_name = os.path.dirname(weather_path)
            scaler_path = os.path.join(dir_name, 'weather_scaler.pkl')
            if not os.path.exists(scaler_path):
                scaler_path = weather_path.replace('.keras', '').replace('.h5', '') + '_scaler.pkl'
            
            self.weather_model.load_model(weather_path, scaler_path)
            
        if os.path.exists(water_quality_path):
            dir_name = os.path.dirname(water_quality_path)
            scaler_path = os.path.join(dir_name, 'water_scaler.pkl')
            target_scaler_path = os.path.join(dir_name, 'water_target_scaler.pkl')
            
            if not os.path.exists(scaler_path):
                scaler_path = water_quality_path.replace('.keras', '').replace('.h5', '') + '_scaler.pkl'
            if not os.path.exists(target_scaler_path):
                target_scaler_path = water_quality_path.replace('.keras', '').replace('.h5', '') + '_target_scaler.pkl'
                
            self.water_quality_model.load_model(water_quality_path, scaler_path, target_scaler_path)
    
    def get_weather_forecast(self, historical_weather, forecast_hours=24):
        """Get weather forecast using LSTM"""
        forecast = self.weather_model.forecast_weather(
            historical_weather, 
            n_steps=forecast_hours
        )
        return forecast
    
    def assess_current_quality(self, water_parameters):
        """Assess current water quality using fuzzy logic"""
        fuzzy_assessment = self.fuzzy_system.assess_water_quality(
            ph=water_parameters['ph'],
            temperature=water_parameters['temperature'],
            turbidity=water_parameters['turbidity'],
            dissolved_oxygen=water_parameters['dissolved_oxygen']
        )
        return fuzzy_assessment
    
    def predict_future_quality(self, historical_data, weather_forecast):
        """Predict future water quality using hybrid approach"""
        
        # Get neural network prediction
        nn_prediction = self.water_quality_model.predict_future_quality(
            historical_data, 
            weather_forecast
        )
        
        # Get fuzzy assessment for current conditions
        current_params = {
            'ph': historical_data[-1]['ph'],
            'temperature': historical_data[-1]['temperature'],
            'turbidity': historical_data[-1]['turbidity'],
            'dissolved_oxygen': historical_data[-1]['dissolved_oxygen']
        }
        fuzzy_current = self.assess_current_quality(current_params)
        
        # Combine predictions (weighted average)
        integrated_scores = []
        for i, nn_score in enumerate(nn_prediction):
            # Fuzzy score decreases with time (less certainty)
            time_factor = np.exp(-0.1 * i)
            fuzzy_score = fuzzy_current['score'] * time_factor
            
            # Weighted combination
            integrated_score = (
                self.integration_weights['neural'] * nn_score +
                self.integration_weights['fuzzy'] * fuzzy_score
            )
            integrated_scores.append(integrated_score)
        
        return integrated_scores
    
    def generate_alerts(self, current_quality, predictions, thresholds):
        """Generate alerts based on current and predicted quality"""
        
        alerts = []
        
        # Check current quality
        if current_quality['score'] < thresholds['warning']:
            alerts.append({
                'level': 'warning',
                'message': f"Current water quality is {current_quality['category']}",
                'score': current_quality['score']
            })
        
        # Check predictions
        for i, pred_score in enumerate(predictions):
            if pred_score < thresholds['critical']:
                alerts.append({
                    'level': 'critical',
                    'message': f"Critical water quality predicted in {i+1} hours",
                    'time_hours': i+1,
                    'predicted_score': pred_score
                })
                break
            elif pred_score < thresholds['warning']:
                alerts.append({
                    'level': 'warning',
                    'message': f"Warning: Water quality may decline in {i+1} hours",
                    'time_hours': i+1,
                    'predicted_score': pred_score
                })
                break
        
        return alerts
    
    def get_recommendations(self, assessment_result):
        """Generate recommendations based on assessment"""
        
        recommendations = []
        score = assessment_result['score']
        category = assessment_result['category']
        
        if category == 'Poor':
            recommendations.extend([
                "Immediate action required - water quality is poor",
                "Check for pollution sources",
                "Consider water treatment",
                "Notify relevant authorities"
            ])
        elif category == 'Moderate':
            recommendations.extend([
                "Monitor water quality closely",
                "Check for potential contamination sources",
                "Consider preventive measures"
            ])
        else:
            recommendations.extend([
                "Water quality is good - continue regular monitoring",
                "Maintain current practices"
            ])
        
        # Parameter-specific recommendations
        if assessment_result['ph'] < 6.5:
            recommendations.append("pH is too acidic - check for acid pollution")
        elif assessment_result['ph'] > 8.5:
            recommendations.append("pH is too alkaline - check for alkaline pollution")
        
        if assessment_result['dissolved_oxygen'] < 5:
            recommendations.append("Low dissolved oxygen - consider aeration")
        
        if assessment_result['turbidity'] > 5:
            recommendations.append("High turbidity - check for sediment runoff")
        
        return recommendations