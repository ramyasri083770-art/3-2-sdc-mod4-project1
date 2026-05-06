import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Concatenate, Dropout
from tensorflow.keras.optimizers import Adam

class HybridWaterQualityModel:
    def __init__(self, weather_sequence_length=24, water_sequence_length=24):
        self.weather_sequence_length = weather_sequence_length
        self.water_sequence_length = water_sequence_length
        self.model = None
        
    def build_model(self, weather_features=6, water_features=6):
        """Build hybrid model combining weather and water quality data"""
        
        # Weather input branch
        weather_input = Input(shape=(self.weather_sequence_length, weather_features), 
                              name='weather_input')
        
        weather_lstm = LSTM(64, return_sequences=False, name='weather_lstm')(weather_input)
        weather_dropout = Dropout(0.2)(weather_lstm)
        weather_dense = Dense(32, activation='relu', name='weather_dense')(weather_dropout)
        
        # Water quality input branch
        water_input = Input(shape=(self.water_sequence_length, water_features), 
                           name='water_input')
        
        water_lstm = LSTM(64, return_sequences=False, name='water_lstm')(water_input)
        water_dropout = Dropout(0.2)(water_lstm)
        water_dense = Dense(32, activation='relu', name='water_dense')(water_dropout)
        
        # Combine branches
        combined = Concatenate(name='concatenate')([weather_dense, water_dense])
        
        # Dense layers for combined features
        dense1 = Dense(64, activation='relu')(combined)
        dropout1 = Dropout(0.3)(dense1)
        dense2 = Dense(32, activation='relu')(dropout1)
        
        # Output layers
        quality_score = Dense(1, activation='linear', name='quality_score')(dense2)
        
        # Additional outputs for interpretability
        ph_output = Dense(1, activation='linear', name='ph_output')(dense2)
        do_output = Dense(1, activation='linear', name='do_output')(dense2)
        
        # Create model
        self.model = Model(
            inputs=[weather_input, water_input],
            outputs=[quality_score, ph_output, do_output]
        )
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss={
                'quality_score': 'mse',
                'ph_output': 'mse',
                'do_output': 'mse'
            },
            loss_weights={
                'quality_score': 1.0,
                'ph_output': 0.5,
                'do_output': 0.5
            },
            metrics=['mae']
        )
        
        return self.model
    
    def train(self, X_weather, X_water, y, validation_data=None, 
              epochs=100, batch_size=32):
        """Train the hybrid model"""
        
        history = self.model.fit(
            [X_weather, X_water],
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=validation_data,
            verbose=1
        )
        
        return history
    
    def predict(self, X_weather, X_water):
        """Make predictions using the hybrid model"""
        return self.model.predict([X_weather, X_water])
    
    def save_model(self, filepath):
        """Save the model (.keras or .h5)"""
        self.model.save(filepath)
        print(f"[HybridModel] Model saved to {filepath}")

    def load_model(self, filepath):
        """Load the model"""
        import tensorflow as tf
        self.model = tf.keras.models.load_model(filepath)