import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
import joblib
import os

class WaterQualityNN:
    def __init__(self, sequence_length=24, n_features=6):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.scaler = MinMaxScaler()
        self.target_scaler = MinMaxScaler()
        
    def build_model(self, layers=[128, 64, 32], dropout=0.2):
        """Build neural network for water quality prediction"""
        
        model = Sequential([
            Input(shape=(self.sequence_length, self.n_features)),
            
            # LSTM layers
            LSTM(units=layers[0], return_sequences=True),
            Dropout(dropout),
            
            LSTM(units=layers[1], return_sequences=False),
            Dropout(dropout),
            
            # Dense layers
            Dense(units=layers[2], activation='relu'),
            Dropout(dropout/2),
            
            Dense(units=16, activation='relu'),
            
            # Output layer (predicts water quality score)
            Dense(units=1)
        ])
        
        # Compile model
        optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae', 'mse'])
        
        self.model = model
        return model
    
    def prepare_sequences(self, data, target_col='quality_score', fit=True):
        """Prepare sequences for training"""
        
        # Extract features (all numeric columns except timestamp and target)
        feature_cols = [col for col in data.columns 
                       if col not in ['timestamp', target_col] 
                       and data[col].dtype in ['float64', 'int64']]
        
        # Scale features and target
        if fit:
            features_scaled = self.scaler.fit_transform(data[feature_cols])
            target_scaled = self.target_scaler.fit_transform(data[[target_col]])
        else:
            features_scaled = self.scaler.transform(data[feature_cols])
            target_scaled = self.target_scaler.transform(data[[target_col]])
        
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(features_scaled[i:i + self.sequence_length])
            y.append(target_scaled[i + self.sequence_length])
        
        return np.array(X), np.array(y)
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=100, batch_size=32, validation_split=0.2):
        """Train the model"""
        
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
        predictions = self.model.predict(X)
        return self.target_scaler.inverse_transform(predictions)
    
    def predict_future_quality(self, historical_data, weather_forecast):
        """Predict future water quality based on historical data and weather forecast"""
        
        # Ensure historical_data is a DataFrame
        if isinstance(historical_data, list):
            df = pd.DataFrame(historical_data)
        else:
            df = historical_data.copy()
            
        # Get feature columns (must match the ones used during training)
        target_col = 'quality_score'
        feature_cols = [col for col in df.columns 
                       if col not in ['timestamp', target_col, 'quality_category'] 
                       and df[col].dtype in ['float64', 'int64']]
        
        # Take the last sequence_length points
        last_sequence = df[feature_cols].values[-self.sequence_length:]
        
        # Scale the sequence
        last_sequence_scaled = self.scaler.transform(last_sequence)
        
        predictions = []
        current_sequence = last_sequence_scaled.copy()
        
        for i in range(len(weather_forecast)):
            # Reshape for prediction
            current_input = current_sequence.reshape(1, self.sequence_length, self.n_features)
            
            # Make prediction
            next_pred_scaled = self.model.predict(current_input, verbose=0)
            next_pred = self.target_scaler.inverse_transform(next_pred_scaled)[0, 0]
            predictions.append(float(next_pred))
            
            # Update sequence for next prediction
            # In a full implementation, we'd incorporate the weather_forecast here
            # For now, we slide the window and update the features slightly (simplified)
            new_row = current_sequence[-1].copy()
            # We don't have all future features, so we just shift the window
            current_sequence = np.vstack([current_sequence[1:], new_row])
        
        return np.array(predictions)
    
    def save_model(self, model_path, scaler_path=None, target_scaler_path=None):
        """Save model and scalers"""
        self.model.save(model_path)
        if scaler_path:
            joblib.dump(self.scaler, scaler_path)
        if target_scaler_path:
            joblib.dump(self.target_scaler, target_scaler_path)
        print(f"[WaterQualityNN] Model saved to {model_path}")
    
    def load_model(self, model_path, scaler_path=None, target_scaler_path=None):
        """Load model and scalers"""
        import tensorflow as tf
        self.model = tf.keras.models.load_model(model_path)
        if scaler_path and os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        if target_scaler_path and os.path.exists(target_scaler_path):
            self.target_scaler = joblib.load(target_scaler_path)