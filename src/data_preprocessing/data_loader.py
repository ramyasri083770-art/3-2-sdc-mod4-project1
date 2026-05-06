"""
Data Loader — reads raw CSVs and validates them.
"""

import pandas as pd
import numpy as np
import os


class DataLoader:
    """Loads water quality and weather datasets from CSV files."""

    WEATHER_COLS = ['timestamp', 'temperature', 'humidity', 'pressure',
                    'wind_speed', 'precipitation', 'cloud_cover']
    WATER_COLS   = ['timestamp', 'ph', 'temperature', 'turbidity',
                    'dissolved_oxygen', 'conductivity', 'total_dissolved_solids',
                    'quality_score', 'quality_category']

    def __init__(self, data_dir: str = 'data'):
        self.data_dir = data_dir

    # ------------------------------------------------------------------ #
    def load_weather_data(self, filename: str = 'raw/weather_data.csv') -> pd.DataFrame:
        """Load and validate weather data."""
        path = os.path.join(self.data_dir, filename)
        df = self._read_csv(path)
        df = self._parse_timestamp(df)
        df = self._fill_missing_numeric(df)
        print(f"[DataLoader] Weather data loaded: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    def load_water_quality_data(self, filename: str = 'raw/water_quality_data.csv') -> pd.DataFrame:
        """Load and validate water quality data."""
        path = os.path.join(self.data_dir, filename)
        df = self._read_csv(path)
        df = self._parse_timestamp(df)
        df = self._fill_missing_numeric(df)
        print(f"[DataLoader] Water quality data loaded: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    def load_training_data(self) -> tuple:
        """Return (water_train, weather_train) DataFrames."""
        w_train   = self._read_csv(os.path.join(self.data_dir, 'processed/training_data.csv'))
        wth_train = self._read_csv(os.path.join(self.data_dir, 'processed/training_weather.csv'))
        return w_train, wth_train

    def load_validation_data(self) -> tuple:
        """Return (water_val, weather_val) DataFrames."""
        w_val   = self._read_csv(os.path.join(self.data_dir, 'processed/validation_data.csv'))
        wth_val = self._read_csv(os.path.join(self.data_dir, 'processed/validation_weather.csv'))
        return w_val, wth_val

    # ------------------------------------------------------------------ #
    def _read_csv(self, path: str) -> pd.DataFrame:
        if not os.path.exists(path):
            raise FileNotFoundError(f"CSV not found: {path}")
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError(f"CSV is empty: {path}")
        return df

    def _parse_timestamp(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        return df

    def _fill_missing_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
        return df

    def summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return descriptive summary of a DataFrame."""
        return df.describe()
