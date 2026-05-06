import requests
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

BASE_URL = "http://127.0.0.1:5000"

def test_assess():
    print("\n[Test] Testing /api/assess...")
    data = {
        "ph": 7.5,
        "temperature": 22.0,
        "turbidity": 0.5,
        "dissolved_oxygen": 8.5
    }
    response = requests.post(f"{BASE_URL}/api/assess", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")

def test_forecast():
    print("\n[Test] Testing /api/forecast...")
    
    # Create 24 hours of mock data
    hours = 24
    historical_weather = np.random.rand(hours, 6).tolist()
    historical_water_quality = []
    
    start_time = datetime.now() - timedelta(hours=hours)
    for i in range(hours):
        historical_water_quality.append({
            "timestamp": (start_time + timedelta(hours=i)).isoformat(),
            "ph": 7.0 + np.random.rand() * 0.5,
            "temperature": 20.0 + np.random.rand() * 5,
            "turbidity": 1.0 + np.random.rand() * 2,
            "dissolved_oxygen": 7.0 + np.random.rand() * 2,
            "conductivity": 200 + np.random.rand() * 100,
            "total_dissolved_solids": 150 + np.random.rand() * 50,
            "quality_score": 85.0 - i * 0.5
        })
    
    data = {
        "historical_weather": historical_weather,
        "historical_water_quality": historical_water_quality,
        "forecast_hours": 6
    }
    
    response = requests.post(f"{BASE_URL}/api/forecast", json=data)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        res_json = response.json()
        print(f"Predictions: {res_json.get('predictions')}")
        print(f"Alerts: {res_json.get('alerts')}")
    else:
        print(f"Error: {response.text}")

if __name__ == "__main__":
    try:
        test_assess()
        test_forecast()
    except Exception as e:
        print(f"Connection failed: {e}")
