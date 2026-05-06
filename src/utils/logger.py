import logging
import os
from datetime import datetime

def setup_logger(name='water_quality_monitoring', log_file='logs/app.log'):
    """Setup logger with file and console handlers"""
    
    # Create logs directory if it doesn't exist
    os.makedirs('logs', exist_ok=True)
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # Create formatters
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(file_formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(console_formatter)
    
    # Add handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

class MetricsLogger:
    def __init__(self, log_file='logs/metrics.csv'):
        self.log_file = log_file
        os.makedirs('logs', exist_ok=True)
        
        # Create file with headers if it doesn't exist
        if not os.path.exists(log_file):
            with open(log_file, 'w') as f:
                f.write('timestamp,metric_name,value,unit\n')
    
    def log_metric(self, name, value, unit=''):
        """Log a metric value"""
        timestamp = datetime.now().isoformat()
        with open(self.log_file, 'a') as f:
            f.write(f'{timestamp},{name},{value},{unit}\n')
    
    def log_model_performance(self, model_name, metrics):
        """Log model performance metrics"""
        for metric_name, value in metrics.items():
            self.log_metric(f'{model_name}_{metric_name}', value)

# Create default logger
logger = setup_logger()