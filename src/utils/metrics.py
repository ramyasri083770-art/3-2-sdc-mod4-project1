import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def calculate_metrics(y_true, y_pred):
    """Calculate various performance metrics"""
    
    metrics = {
        'mse': mean_squared_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mae': mean_absolute_error(y_true, y_pred),
        'r2': r2_score(y_true, y_pred)
    }
    
    # Calculate MAPE (Mean Absolute Percentage Error) — skip zero true values
    mask = y_true != 0
    if mask.any():
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = float('nan')
    metrics['mape'] = mape
    
    return metrics

def calculate_water_quality_metrics(assessments):
    """Calculate metrics specific to water quality assessment"""
    
    metrics = {}
    
    # Calculate distribution of quality categories
    categories = [a['category'] for a in assessments]
    metrics['good_percentage'] = (categories.count('Good') / len(categories)) * 100
    metrics['moderate_percentage'] = (categories.count('Moderate') / len(categories)) * 100
    metrics['poor_percentage'] = (categories.count('Poor') / len(categories)) * 100
    
    # Average scores
    scores = [a['score'] for a in assessments]
    metrics['avg_score'] = np.mean(scores)
    metrics['min_score'] = np.min(scores)
    metrics['max_score'] = np.max(scores)
    metrics['std_score'] = np.std(scores)
    
    return metrics

def calculate_forecast_accuracy(forecasts, actuals, thresholds):
    """Calculate forecast accuracy at different thresholds"""
    
    accuracy = {}
    
    for threshold_name, threshold_value in thresholds.items():
        correct = 0
        for forecast, actual in zip(forecasts, actuals):
            if abs(forecast - actual) <= threshold_value:
                correct += 1
        accuracy[f'within_{threshold_name}'] = (correct / len(forecasts)) * 100
    
    return accuracy