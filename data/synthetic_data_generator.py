import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

class SyntheticDataGenerator:
    def __init__(self, start_date="2024-01-01", days=365):
        self.start_date = datetime.strptime(start_date, "%Y-%m-%d")
        self.days = days
        self.timestamps = [self.start_date + timedelta(hours=i) for i in range(days*24)]
        
    def generate_weather_data(self):
        """Generate synthetic weather data"""
        print("Generating weather data...")
        
        data = []
        for ts in self.timestamps:
            # Seasonal patterns
            month = ts.month
            hour = ts.hour
            
            # Temperature with daily and seasonal patterns
            base_temp = 15 + 10 * np.sin(2 * np.pi * (month - 1) / 12)  # Seasonal
            daily_variation = 5 * np.sin(2 * np.pi * (hour - 6) / 24)  # Daily
            temperature = base_temp + daily_variation + np.random.normal(0, 2)
            
            # Humidity (inverse relationship with temperature)
            humidity = 70 - 0.5 * (temperature - 15) + np.random.normal(0, 10)
            humidity = np.clip(humidity, 30, 100)
            
            # Pressure
            pressure = 1013 + np.random.normal(0, 10) + 5 * np.sin(2 * np.pi * month / 12)
            
            # Wind speed
            wind_speed = 5 + 3 * np.sin(2 * np.pi * month / 6) + np.random.exponential(2)
            
            # Precipitation (more in winter/spring)
            precip_prob = 0.3 if month in [3,4,5,6] else 0.2
            precipitation = np.random.exponential(2) if np.random.random() < precip_prob else 0
            
            # Cloud cover
            cloud_cover = np.clip(30 + 40 * np.random.random() + 20 * np.sin(2 * np.pi * hour / 24), 0, 100)
            
            data.append({
                'timestamp': ts,
                'temperature': round(temperature, 2),
                'humidity': round(humidity, 2),
                'pressure': round(pressure, 2),
                'wind_speed': round(wind_speed, 2),
                'precipitation': round(precipitation, 2),
                'cloud_cover': round(cloud_cover, 2)
            })
        
        df = pd.DataFrame(data)
        df.to_csv('data/raw/weather_data.csv', index=False)
        print(f"Weather data saved: {len(df)} records")
        return df
    
    def generate_water_quality_data(self, weather_df):
        """Generate synthetic water quality data based on weather patterns"""
        print("Generating water quality data...")
        
        data = []
        
        for i, ts in enumerate(self.timestamps):
            # Get corresponding weather
            weather = weather_df.iloc[i]
            
            # pH (normally around 7, affected by precipitation)
            ph = 7.0 + 0.5 * np.sin(2 * np.pi * ts.month / 6) + 0.2 * (weather['precipitation'] > 0)
            ph += np.random.normal(0, 0.3)
            ph = np.clip(ph, 6.0, 8.5)
            
            # Temperature (correlated with air temperature but more stable)
            temp = weather['temperature'] * 0.8 + 5 + np.random.normal(0, 1)
            
            # Turbidity (increased by precipitation and wind)
            turbidity = 2.0 + 3 * (weather['precipitation'] > 0) + 0.2 * weather['wind_speed']
            turbidity += np.random.exponential(1)
            turbidity = np.clip(turbidity, 0.5, 10)
            
            # Dissolved oxygen (inversely related to temperature)
            do = 12 - 0.2 * temp + 2 * np.random.random()
            do = np.clip(do, 4, 12)
            
            # Conductivity
            conductivity = 300 + 50 * np.sin(2 * np.pi * ts.month / 12) + 30 * np.random.random()
            
            # Total dissolved solids
            tds = 200 + 30 * np.sin(2 * np.pi * ts.month / 12) + 20 * np.random.random()
            
            # Calculate quality score (0-100)
            quality_score = self._calculate_quality_score(ph, temp, turbidity, do)
            
            # Determine category
            if quality_score >= 70:
                category = "Good"
            elif quality_score >= 40:
                category = "Moderate"
            else:
                category = "Poor"
            
            data.append({
                'timestamp': ts,
                'ph': round(ph, 2),
                'temperature': round(temp, 2),
                'turbidity': round(turbidity, 2),
                'dissolved_oxygen': round(do, 2),
                'conductivity': round(conductivity, 2),
                'total_dissolved_solids': round(tds, 2),
                'quality_score': round(quality_score, 2),
                'quality_category': category
            })
        
        df = pd.DataFrame(data)
        df.to_csv('data/raw/water_quality_data.csv', index=False)
        print(f"Water quality data saved: {len(df)} records")
        return df
    
    def _calculate_quality_score(self, ph, temp, turbidity, do):
        """Calculate water quality score based on parameters"""
        score = 0
        
        # pH score (optimal 6.5-8.5)
        if 6.5 <= ph <= 8.5:
            score += 25
        elif 5.5 <= ph <= 9.5:
            score += 15
        else:
            score += 5
        
        # Temperature score (optimal 15-25°C)
        if 15 <= temp <= 25:
            score += 25
        elif 10 <= temp <= 30:
            score += 15
        else:
            score += 5
        
        # Turbidity score (lower is better)
        if turbidity <= 2:
            score += 25
        elif turbidity <= 5:
            score += 15
        else:
            score += 5
        
        # Dissolved oxygen score (higher is better)
        if do >= 8:
            score += 25
        elif do >= 5:
            score += 15
        else:
            score += 5
        
        return score
    
    def split_data(self, water_df, weather_df, train_ratio=0.8):
        """Split data into training and validation sets"""
        print("Splitting data into training and validation sets...")
        
        split_idx = int(len(water_df) * train_ratio)
        
        # Save training data
        water_df.iloc[:split_idx].to_csv('data/processed/training_data.csv', index=False)
        weather_df.iloc[:split_idx].to_csv('data/processed/training_weather.csv', index=False)
        
        # Save validation data
        water_df.iloc[split_idx:].to_csv('data/processed/validation_data.csv', index=False)
        weather_df.iloc[split_idx:].to_csv('data/processed/validation_weather.csv', index=False)
        
        print(f"Training data: {split_idx} records")
        print(f"Validation data: {len(water_df) - split_idx} records")

if __name__ == "__main__":
    # Create directories if they don't exist
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    # Generate synthetic data
    generator = SyntheticDataGenerator(start_date="2024-01-01", days=365)
    
    # Generate weather data
    weather_df = generator.generate_weather_data()
    
    # Generate water quality data
    water_df = generator.generate_water_quality_data(weather_df)
    
    # Split data
    generator.split_data(water_df, weather_df)
    
    print("\n✅ Data generation complete!")
    print(f"Files created:")
    print("  - data/raw/weather_data.csv")
    print("  - data/raw/water_quality_data.csv")
    print("  - data/processed/training_data.csv")
    print("  - data/processed/training_weather.csv")
    print("  - data/processed/validation_data.csv")
    print("  - data/processed/validation_weather.csv")