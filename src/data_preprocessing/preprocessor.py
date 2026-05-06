"""
Data Preprocessor — handles outlier removal, normalization,
sequence creation, and train/val splitting.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler
import joblib
import os


class DataPreprocessor:
    """Preprocessing pipeline for water quality and weather data."""

    def __init__(self, scaler_type: str = 'minmax'):
        if scaler_type == 'robust':
            self.feature_scaler = RobustScaler()
            self.target_scaler  = RobustScaler()
        else:
            self.feature_scaler = MinMaxScaler()
            self.target_scaler  = MinMaxScaler()
        self._fitted = False

    # ------------------------------------------------------------------ #
    def remove_outliers(self, df: pd.DataFrame,
                        cols: list = None,
                        n_std: float = 3.5) -> pd.DataFrame:
        """Remove rows where any specified column > n_std standard deviations."""
        df = df.copy()
        if cols is None:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
        for col in cols:
            mean, std = df[col].mean(), df[col].std()
            if std > 0:
                df = df[np.abs(df[col] - mean) <= n_std * std]
        df = df.reset_index(drop=True)
        return df

    def fit_transform(self, df: pd.DataFrame,
                      feature_cols: list,
                      target_col: str = 'quality_score') -> tuple:
        """Fit scalers on df and return (X_scaled, y_scaled)."""
        X = df[feature_cols].values.astype(np.float32)
        y = df[[target_col]].values.astype(np.float32)
        X_scaled = self.feature_scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y)
        self._fitted = True
        return X_scaled, y_scaled

    def transform(self, df: pd.DataFrame,
                  feature_cols: list,
                  target_col: str = 'quality_score') -> tuple:
        """Transform df using already-fitted scalers."""
        if not self._fitted:
            raise RuntimeError("Preprocessor not fitted yet. Call fit_transform first.")
        X = df[feature_cols].values.astype(np.float32)
        y = df[[target_col]].values.astype(np.float32)
        X_scaled = self.feature_scaler.transform(X)
        y_scaled = self.target_scaler.transform(y)
        return X_scaled, y_scaled

    def inverse_transform_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Inverse-transform predicted scores back to original scale."""
        return self.target_scaler.inverse_transform(y_scaled)

    def create_sequences(self, X: np.ndarray, y: np.ndarray,
                         seq_len: int = 24) -> tuple:
        """
        Create (X_seq, y_seq) from 2-D arrays.

        Parameters
        ----------
        X      : (N, n_features) scaled feature array
        y      : (N, 1)          scaled target array
        seq_len: look-back window

        Returns
        -------
        X_seq  : (N-seq_len, seq_len, n_features)
        y_seq  : (N-seq_len, 1)
        """
        Xs, ys = [], []
        for i in range(len(X) - seq_len):
            Xs.append(X[i: i + seq_len])
            ys.append(y[i + seq_len])
        return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)

    def split_data(self, df: pd.DataFrame,
                   train_ratio: float = 0.8) -> tuple:
        """Split DataFrame into train/val preserving time order."""
        split_idx = int(len(df) * train_ratio)
        return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    # ------------------------------------------------------------------ #
    def save(self, path: str):
        """Save preprocessor (scalers) to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True) if os.path.dirname(path) else None
        joblib.dump(self, path)
        print(f"[DataPreprocessor] Saved to {path}")

    @staticmethod
    def load(path: str) -> 'DataPreprocessor':
        """Load preprocessor from disk."""
        return joblib.load(path)
