"""
Water Quality Fuzzy System — no skfuzzy dependency.
Uses the custom Mamdani inference engine.
"""

import numpy as np
import joblib
import os

from .inference_engine import MamdaniInferenceEngine


class WaterQualityFuzzySystem:
    """Fuzzy logic system for water quality assessment."""

    def __init__(self):
        self.engine = MamdaniInferenceEngine()

    def assess_water_quality(self, ph: float, temperature: float,
                             turbidity: float, dissolved_oxygen: float) -> dict:
        """
        Assess water quality using fuzzy logic.

        Returns
        -------
        dict with keys: score, category, ph, temperature, turbidity,
                        dissolved_oxygen
        """
        try:
            # Clamp inputs to valid ranges
            ph               = float(np.clip(ph,               0,  14))
            temperature      = float(np.clip(temperature,      0,  40))
            turbidity        = float(np.clip(turbidity,        0,  10))
            dissolved_oxygen = float(np.clip(dissolved_oxygen, 0,  15))

            quality_score = self.engine.infer(ph, temperature, turbidity,
                                              dissolved_oxygen)

            # Determine quality category
            if quality_score >= 60:
                category = "Good"
            elif quality_score >= 30:
                category = "Moderate"
            else:
                category = "Poor"

            return {
                'score':            round(quality_score, 2),
                'category':         category,
                'ph':               ph,
                'temperature':      temperature,
                'turbidity':        turbidity,
                'dissolved_oxygen': dissolved_oxygen
            }
        except Exception as e:
            print(f"Error in fuzzy assessment: {e}")
            # Fallback rule-based score
            score = self._rule_based_fallback(ph, temperature, turbidity,
                                              dissolved_oxygen)
            category = "Good" if score >= 60 else "Moderate" if score >= 30 else "Poor"
            return {
                'score':            score,
                'category':         category,
                'ph':               ph,
                'temperature':      temperature,
                'turbidity':        turbidity,
                'dissolved_oxygen': dissolved_oxygen
            }

    def _rule_based_fallback(self, ph, temperature, turbidity,
                             dissolved_oxygen) -> float:
        """Simple scoring fallback if inference engine fails."""
        score = 0
        score += 25 if 6.5 <= ph <= 8.5 else (15 if 5.5 <= ph <= 9.5 else 5)
        score += 25 if 15 <= temperature <= 25 else (15 if 10 <= temperature <= 30 else 5)
        score += 25 if turbidity <= 2 else (15 if turbidity <= 5 else 5)
        score += 25 if dissolved_oxygen >= 8 else (15 if dissolved_oxygen >= 5 else 5)
        return float(score)

    def save_model(self, filepath: str):
        """Save fuzzy model to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True) if os.path.dirname(filepath) else None
        joblib.dump(self, filepath)
        print(f"Fuzzy model saved to {filepath}")

    @staticmethod
    def load_model(filepath: str) -> 'WaterQualityFuzzySystem':
        """Load fuzzy model from disk."""
        return joblib.load(filepath)