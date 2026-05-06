from flask import Blueprint, request, jsonify
from .schemas import (
    WaterQualityRequest, WaterQualityResponse,
    ForecastRequest, ForecastResponse,
    MonitoringRequest, MonitoringResponse,
    HealthResponse
)
from src.integration.fuzzy_nn_integrator import FuzzyNNIntegrator
from src.utils.logger import logger
import numpy as np
from datetime import datetime

# Create blueprint
api_bp = Blueprint('api', __name__)

# Initialize integrator
integrator = FuzzyNNIntegrator()

# Load models on startup
try:
    integrator.load_models(
        fuzzy_path='models/fuzzy_model.pkl',
        weather_path='models/lstm_weather.h5',
        water_quality_path='models/water_quality_nn.h5'
    )
    logger.info("Models loaded successfully")
    models_loaded = True
except Exception as e:
    logger.error(f"Error loading models: {e}")
    models_loaded = False

@api_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    response = HealthResponse(
        status='healthy',
        message='Water Quality API is running',
        models_loaded=models_loaded
    )
    return jsonify(response.dict())

@api_bp.route('/assess', methods=['POST'])
def assess_water_quality():
    """Assess current water quality"""
    try:
        # Validate request
        data = WaterQualityRequest(**request.json)
        
        # Get fuzzy assessment
        assessment = integrator.assess_current_quality(data.dict())
        
        # Get recommendations
        recommendations = integrator.get_recommendations(assessment)
        
        response = WaterQualityResponse(
            status='success',
            assessment=assessment,
            recommendations=recommendations
        )
        
        logger.info(f"Water quality assessed: {assessment['category']}")
        return jsonify(response.dict())
        
    except Exception as e:
        logger.error(f"Error in assessment: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@api_bp.route('/forecast', methods=['POST'])
def forecast_water_quality():
    """Forecast future water quality"""
    try:
        # Validate request
        data = ForecastRequest(**request.json)
        
        # Get weather forecast
        weather_forecast = integrator.get_weather_forecast(
            np.array(data.historical_weather),
            forecast_hours=data.forecast_hours
        )
        
        # Get future quality predictions
        predictions = integrator.predict_future_quality(
            data.historical_water_quality,
            weather_forecast
        )
        
        # Generate alerts
        current_assessment = integrator.assess_current_quality(
            data.historical_water_quality[-1]
        )
        
        alerts = integrator.generate_alerts(
            current_assessment,
            predictions,
            data.thresholds
        )
        
        response = ForecastResponse(
            status='success',
            current_quality=current_assessment,
            predictions=predictions.tolist(),
            alerts=alerts,
            weather_forecast=weather_forecast.tolist()
        )
        
        return jsonify(response.dict())
        
    except Exception as e:
        logger.error(f"Error in forecast: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@api_bp.route('/monitor', methods=['POST'])
def monitor_water_quality():
    """Continuous monitoring endpoint"""
    try:
        # Validate request
        data = MonitoringRequest(**request.json)
        
        # Get current assessment
        current = integrator.assess_current_quality(data.current_parameters)
        
        # Get short-term forecast
        weather_forecast = integrator.get_weather_forecast(
            np.array(data.historical_weather),
            forecast_hours=6
        )
        
        predictions = integrator.predict_future_quality(
            data.historical_water_quality,
            weather_forecast
        )
        
        # Check for immediate alerts
        alerts = []
        if current['score'] < 40:
            alerts.append({
                'level': 'critical',
                'message': 'Critical water quality detected!',
                'timestamp': data.timestamp or datetime.now().isoformat()
            })
        
        response = MonitoringResponse(
            status='success',
            current_quality=current,
            short_term_forecast=predictions[:6].tolist(),
            alerts=alerts
        )
        
        return jsonify(response.dict())
        
    except Exception as e:
        logger.error(f"Error in monitoring: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

@api_bp.route('/models', methods=['GET'])
def get_models_info():
    """Get information about loaded models"""
    models_info = [
        {
            'name': 'Fuzzy Logic System',
            'type': 'Rule-based',
            'version': '1.0',
            'status': 'loaded' if models_loaded else 'not loaded'
        },
        {
            'name': 'Weather LSTM',
            'type': 'Neural Network',
            'version': '1.0',
            'status': 'loaded' if models_loaded else 'not loaded'
        },
        {
            'name': 'Water Quality NN',
            'type': 'Neural Network',
            'version': '1.0',
            'status': 'loaded' if models_loaded else 'not loaded'
        }
    ]
    return jsonify({'models': models_info})