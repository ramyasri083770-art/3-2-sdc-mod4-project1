from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import joblib
import os
from src.integration.fuzzy_nn_integrator import FuzzyNNIntegrator
from src.utils.logger import setup_logger

app = Flask(__name__)
CORS(app)
logger = setup_logger('water_quality_api')

# Initialize integrator
integrator = FuzzyNNIntegrator()

# Load models on startup
MODELS_PATH = 'models/'
try:
    integrator.load_models(
        fuzzy_path=os.path.join(MODELS_PATH, 'fuzzy_model.pkl'),
        weather_path=os.path.join(MODELS_PATH, 'lstm_weather.keras'),
        water_quality_path=os.path.join(MODELS_PATH, 'water_quality_nn.keras')
    )
    logger.info("Models loaded successfully")
except Exception as e:
    logger.warning(f"Models not loaded (run train.py first): {e}")

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'message': 'Water Quality API is running'})

@app.route('/api/assess', methods=['POST'])
def assess_water_quality():
    """Assess current water quality"""
    try:
        data = request.json
        
        # Extract parameters
        water_params = {
            'ph': data['ph'],
            'temperature': data['temperature'],
            'turbidity': data['turbidity'],
            'dissolved_oxygen': data['dissolved_oxygen']
        }
        
        # Get fuzzy assessment
        assessment = integrator.assess_current_quality(water_params)
        
        # Get recommendations
        recommendations = integrator.get_recommendations(assessment)
        
        response = {
            'status': 'success',
            'assessment': assessment,
            'recommendations': recommendations
        }
        
        logger.info(f"Water quality assessed: {assessment['category']}")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error in assessment: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/forecast', methods=['POST'])
def forecast_water_quality():
    """Forecast future water quality"""
    try:
        data = request.json
        
        # Get weather forecast
        weather_forecast = integrator.get_weather_forecast(
            np.array(data['historical_weather']),
            forecast_hours=data.get('forecast_hours', 24)
        )
        
        # Get future quality predictions
        predictions = integrator.predict_future_quality(
            data['historical_water_quality'],
            weather_forecast
        )
        
        # Generate alerts
        thresholds = data.get('thresholds', {
            'warning': 50,
            'critical': 30
        })
        
        current_assessment = integrator.assess_current_quality(
            data['historical_water_quality'][-1]
        )
        
        alerts = integrator.generate_alerts(
            current_assessment,
            predictions,
            thresholds
        )
        
        response = {
            'status': 'success',
            'current_quality': current_assessment,
            'predictions': predictions,
            'alerts': alerts,
            'weather_forecast': weather_forecast.tolist()
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error in forecast: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/monitor', methods=['POST'])
def monitor_water_quality():
    """Continuous monitoring endpoint"""
    try:
        data = request.json
        
        # Get current assessment
        current = integrator.assess_current_quality(data['current_parameters'])
        
        # Get short-term forecast
        weather_forecast = integrator.get_weather_forecast(
            np.array(data['historical_weather']),
            forecast_hours=6
        )
        
        predictions = integrator.predict_future_quality(
            data['historical_water_quality'],
            weather_forecast
        )
        
        # Check for immediate alerts
        alerts = []
        if current['score'] < 40:
            alerts.append({
                'level': 'critical',
                'message': 'Critical water quality detected!',
                'timestamp': data.get('timestamp')
            })
        
        response = {
            'status': 'success',
            'current_quality': current,
            'short_term_forecast': predictions[:6],
            'alerts': alerts
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error in monitoring: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)