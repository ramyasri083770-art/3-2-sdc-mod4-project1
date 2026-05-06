"""
Feature Engineering for Water Quality Monitoring.

Adds time-based features, rolling statistics, interaction terms,
and lag features to enhance model inputs.
"""

import numpy as np
import pandas as pd


class FeatureEngineer:
    """Generates engineered features from raw water quality / weather data."""

    def __init__(self, rolling_windows: list = None):
        self.rolling_windows = rolling_windows or [3, 6, 12, 24]

    # ------------------------------------------------------------------ #
    def engineer_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time + rolling features to weather DataFrame."""
        df = df.copy()
        df = self._add_time_features(df)
        for col in ['temperature', 'humidity', 'wind_speed', 'precipitation']:
            if col in df.columns:
                df = self._add_rolling_stats(df, col)
        df = self._add_weather_interactions(df)
        return df

    def engineer_water_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time + rolling + lag features to water quality DataFrame."""
        df = df.copy()
        df = self._add_time_features(df)
        for col in ['ph', 'turbidity', 'dissolved_oxygen', 'quality_score']:
            if col in df.columns:
                df = self._add_rolling_stats(df, col)
                df = self._add_lag_features(df, col, lags=[1, 6, 24])
        df = self._add_water_interactions(df)
        df = df.bfill().ffill().fillna(0)
        return df

    # ------------------------------------------------------------------ #
    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'timestamp' not in df.columns:
            return df
        ts = pd.to_datetime(df['timestamp'], errors='coerce')
        df['hour']          = ts.dt.hour
        df['day_of_week']   = ts.dt.dayofweek
        df['month']         = ts.dt.month
        df['day_of_year']   = ts.dt.dayofyear
        df['hour_sin']      = np.sin(2 * np.pi * df['hour']        / 24)
        df['hour_cos']      = np.cos(2 * np.pi * df['hour']        / 24)
        df['month_sin']     = np.sin(2 * np.pi * df['month']       / 12)
        df['month_cos']     = np.cos(2 * np.pi * df['month']       / 12)
        df['dow_sin']       = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos']       = np.cos(2 * np.pi * df['day_of_week'] / 7)
        return df

    def _add_rolling_stats(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        for w in self.rolling_windows:
            df[f'{col}_roll_mean_{w}h'] = df[col].rolling(w, min_periods=1).mean()
            df[f'{col}_roll_std_{w}h']  = df[col].rolling(w, min_periods=1).std().fillna(0)
        df[f'{col}_diff1'] = df[col].diff(1).fillna(0)
        return df

    def _add_lag_features(self, df: pd.DataFrame, col: str,
                          lags: list = None) -> pd.DataFrame:
        for lag in (lags or [1, 6, 24]):
            df[f'{col}_lag_{lag}h'] = df[col].shift(lag).fillna(df[col].iloc[0])
        return df

    def _add_weather_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'temperature' in df.columns and 'humidity' in df.columns:
            df['heat_index'] = df['temperature'] + 0.33 * df['humidity'] * 0.01 * 6.105
        if 'wind_speed' in df.columns and 'precipitation' in df.columns:
            df['storm_index'] = df['wind_speed'] * (1 + df['precipitation'])
        return df

    def _add_water_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'temperature' in df.columns and 'dissolved_oxygen' in df.columns:
            df['temp_do_ratio'] = df['dissolved_oxygen'] / (df['temperature'] + 1)
        if 'ph' in df.columns and 'turbidity' in df.columns:
            ph_deviation = (df['ph'] - 7.0).abs()
            df['pollution_index'] = ph_deviation * df['turbidity']
        return df

    def get_numeric_feature_cols(self, df: pd.DataFrame,
                                  exclude: list = None) -> list:
        """Return list of numeric column names (excluding specified ones)."""
        exclude = exclude or ['quality_score', 'timestamp']
        return [c for c in df.select_dtypes(include=[np.number]).columns
                if c not in exclude]
