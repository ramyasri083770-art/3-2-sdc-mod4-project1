import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

class WeatherLSTM:
    def __init__(self, sequence_length=24, n_features=6):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.scaler = MinMaxScaler()
        self.target_scaler = MinMaxScaler()
        self.model_path = None
        
    def build_model(self, lstm_units=[64, 32], dropout=0.2):
        """Build LSTM model for weather forecasting"""
        
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
        ])
        
        # First LSTM layer
        model.add(LSTM(
            units=lstm_units[0],
            return_sequences=True,
        ))
        model.add(Dropout(dropout))
        
        # Second LSTM layer
        model.add(LSTM(units=lstm_units[1], return_sequences=False))
        model.add(Dropout(dropout))
        
        # Dense layers
        model.add(Dense(units=32, activation='relu'))
        model.add(Dense(units=self.n_features))
        
        # Compile model
        optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        self.model = model
        return model
    
    def prepare_sequences(self, data, fit=True):
        """Prepare sequences for LSTM training"""
        
        # Scaling
        if fit:
            data_scaled = self.scaler.fit_transform(data)
        else:
            data_scaled = self.scaler.transform(data)
            
        X, y = [], []
        for i in range(len(data_scaled) - self.sequence_length):
            X.append(data_scaled[i:i + self.sequence_length])
            y.append(data_scaled[i + self.sequence_length])
        return np.array(X), np.array(y)
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=100, batch_size=32, validation_split=0.2):
        """Train the LSTM model"""
        
        if X_val is None or y_val is None:
            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                verbose=1
            )
        else:
            history = self.model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_val, y_val),
                verbose=1
            )
        
        return history
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def forecast_weather(self, recent_data, n_steps=24):
        """Forecast weather for next n_steps hours"""
        
        # Scale input data
        recent_data_scaled = self.scaler.transform(recent_data)
        
        predictions_scaled = []
        current_sequence = recent_data_scaled[-self.sequence_length:].copy()
        
        for _ in range(n_steps):
            # Reshape for prediction
            current_input = current_sequence.reshape(1, self.sequence_length, self.n_features)
            
            # Make prediction
            next_pred = self.model.predict(current_input, verbose=0)
            predictions_scaled.append(next_pred[0])
            
            # Update sequence
            current_sequence = np.vstack([current_sequence[1:], next_pred])
        
        # Inverse transform results
        predictions = self.scaler.inverse_transform(np.array(predictions_scaled))
        return predictions
    
    def save_model(self, model_path, scaler_path=None):
        """Save model and scaler (supports .keras and .h5 formats)"""
        self.model.save(model_path)
        if scaler_path:
            joblib.dump(self.scaler, scaler_path)
        print(f"[WeatherLSTM] Model saved to {model_path}")

    def load_model(self, model_path, scaler_path=None):
        """Load model and scaler"""
        import tensorflow as tf
        self.model = tf.keras.models.load_model(model_path)
        if scaler_path and os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)