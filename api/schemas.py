from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
from datetime import datetime

class WaterQualityRequest(BaseModel):
    """Request schema for water quality assessment"""
    ph: float = Field(..., ge=0, le=14, description="pH value (0-14)")
    temperature: float = Field(..., ge=0, le=40, description="Temperature in °C")
    turbidity: float = Field(..., ge=0, le=10, description="Turbidity in NTU")
    dissolved_oxygen: float = Field(..., ge=0, le=15, description="Dissolved oxygen in mg/L")
    
    @validator('ph')
    def validate_ph(cls, v):
        if v < 0 or v > 14:
            raise ValueError('pH must be between 0 and 14')
        return v

class WaterQualityResponse(BaseModel):
    """Response schema for water quality assessment"""
    status: str
    assessment: Dict
    recommendations: List[str]

class ForecastRequest(BaseModel):
    """Request schema for water quality forecast"""
    historical_weather: List[List[float]]
    historical_water_quality: List[Dict]
    forecast_hours: Optional[int] = 24
    thresholds: Optional[Dict] = {
        'warning': 50,
        'critical': 30
    }

class ForecastResponse(BaseModel):
    """Response schema for water quality forecast"""
    status: str
    current_quality: Dict
    predictions: List[float]
    alerts: List[Dict]
    weather_forecast: List[List[float]]

class MonitoringRequest(BaseModel):
    """Request schema for continuous monitoring"""
    current_parameters: Dict
    historical_weather: List[List[float]]
    historical_water_quality: List[Dict]
    timestamp: Optional[str] = None

class MonitoringResponse(BaseModel):
    """Response schema for continuous monitoring"""
    status: str
    current_quality: Dict
    short_term_forecast: List[float]
    alerts: List[Dict]

class ModelInfo(BaseModel):
    """Model information schema"""
    name: str
    type: str
    version: str
    metrics: Optional[Dict] = None
    last_trained: Optional[str] = None

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    message: str
    timestamp: datetime = Field(default_factory=datetime.now)
    models_loaded: Optional[bool] = None