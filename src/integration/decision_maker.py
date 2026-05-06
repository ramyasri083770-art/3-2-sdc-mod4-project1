"""
Decision Maker — combines fuzzy and neural-network outputs
to produce a final water quality verdict and action plan.
"""

import numpy as np
from datetime import datetime


# ──────────────────────────────────────────────────────────────────────────────
class DecisionMaker:
    """Weighted decision combiner for fuzzy + NN water quality scores."""

    WEIGHTS = {'fuzzy': 0.4, 'neural': 0.6}

    # ── Public API ────────────────────────────────────────────────────────────
    def combine(self, fuzzy_score: float, neural_score: float) -> dict:
        """
        Weighted combination of fuzzy and neural scores.

        Parameters
        ----------
        fuzzy_score  : float in [0, 100]
        neural_score : float in [0, 100]

        Returns
        -------
        dict with final_score, category, confidence, timestamp
        """
        final_score = (self.WEIGHTS['fuzzy']  * fuzzy_score +
                       self.WEIGHTS['neural'] * neural_score)
        final_score = float(np.clip(final_score, 0, 100))

        category = self._categorize(final_score)
        confidence = self._estimate_confidence(fuzzy_score, neural_score)

        return {
            'final_score': round(final_score, 2),
            'fuzzy_score': round(fuzzy_score, 2),
            'neural_score': round(float(neural_score), 2),
            'category': category,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat()
        }

    def decide_action(self, decision: dict) -> list:
        """
        Return a prioritised list of recommended actions.

        Parameters
        ----------
        decision : output of combine()
        """
        score    = decision['final_score']
        category = decision['category']
        actions  = []

        if category == 'Poor':
            actions += [
                '🚨 URGENT: Halt water usage and notify authorities immediately.',
                'Activate emergency water treatment protocols.',
                'Identify and isolate contamination source.',
                'Deploy mobile testing kits for on-site verification.',
            ]
        elif category == 'Moderate':
            actions += [
                '⚠️  WARNING: Increase monitoring frequency to every 2 hours.',
                'Review upstream activity for pollution sources.',
                'Prepare treatment chemicals as a precaution.',
            ]
        else:
            actions += [
                '✅ Water quality is GOOD. Continue routine monitoring.',
                'Maintain current treatment and maintenance schedules.',
            ]

        if decision.get('confidence') == 'Low':
            actions.append('📊 Confidence is low — collect additional sensor readings.')

        return actions

    def forecast_decision(self, predicted_scores: list,
                          thresholds: dict = None) -> dict:
        """
        Analyse an array of future predictions and decide urgency.

        Parameters
        ----------
        predicted_scores : list of floats
        thresholds       : {'warning': float, 'critical': float}

        Returns
        -------
        dict with trend, earliest_alert_hour, urgency
        """
        thresholds = thresholds or {'warning': 50, 'critical': 30}
        scores     = np.array(predicted_scores, dtype=float)

        # Linear trend
        if len(scores) >= 2:
            slope = float(np.polyfit(range(len(scores)), scores, 1)[0])
            trend = 'improving' if slope > 0.5 else 'declining' if slope < -0.5 else 'stable'
        else:
            trend = 'unknown'

        earliest_critical = next(
            (i for i, s in enumerate(predicted_scores) if s < thresholds['critical']),
            None
        )
        earliest_warning  = next(
            (i for i, s in enumerate(predicted_scores) if s < thresholds['warning']),
            None
        )

        urgency = 'normal'
        if earliest_critical is not None and earliest_critical <= 6:
            urgency = 'critical'
        elif earliest_warning is not None and earliest_warning <= 12:
            urgency = 'warning'

        return {
            'trend':                 trend,
            'slope_per_hour':        round(slope if len(scores) >= 2 else 0, 3),
            'earliest_warning_hour': earliest_warning,
            'earliest_critical_hour': earliest_critical,
            'urgency':               urgency,
            'mean_forecast_score':   round(float(np.mean(scores)), 2),
            'min_forecast_score':    round(float(np.min(scores)),  2),
        }

    # ── Private helpers ───────────────────────────────────────────────────────
    @staticmethod
    def _categorize(score: float) -> str:
        if score >= 60:
            return 'Good'
        elif score >= 30:
            return 'Moderate'
        return 'Poor'

    @staticmethod
    def _estimate_confidence(fuzzy: float, neural: float) -> str:
        agreement = abs(fuzzy - neural)
        if agreement < 10:
            return 'High'
        elif agreement < 25:
            return 'Medium'
        return 'Low'
