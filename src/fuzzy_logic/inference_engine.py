"""
Mamdani Inference Engine for Fuzzy Logic water quality system.

Steps:
  1. Fuzzify inputs via membership functions
  2. Fire rules → get rule strengths
  3. Aggregate outputs (max of clipped output MFs)
  4. Defuzzify via centroid method
"""

import numpy as np
from .membership_functions import (
    trimf, compute_membership, centroid_defuzzify
)
from .fuzzy_rules import apply_rules


class MamdaniInferenceEngine:
    """Mamdani-style fuzzy inference engine."""

    def __init__(self):
        # Universes of discourse
        self.ph_universe   = np.arange(0, 14.1, 0.1)
        self.temp_universe = np.arange(0, 40.1, 0.1)
        self.turb_universe = np.arange(0, 10.1, 0.1)
        self.do_universe   = np.arange(0, 15.1, 0.1)
        self.out_universe  = np.arange(0, 100.1, 0.5)

        # --- Input MFs ---
        # pH
        self.mf_ph_acidic   = trimf(self.ph_universe, [0,   4,   6.5])
        self.mf_ph_neutral  = trimf(self.ph_universe, [6,   7,   8  ])
        self.mf_ph_alkaline = trimf(self.ph_universe, [7.5, 10,  14 ])

        # Temperature
        self.mf_t_cold   = trimf(self.temp_universe, [0,  10, 15])
        self.mf_t_normal = trimf(self.temp_universe, [12, 20, 28])
        self.mf_t_hot    = trimf(self.temp_universe, [25, 35, 40])

        # Turbidity
        self.mf_tb_clear    = trimf(self.turb_universe, [0,   1,   2  ])
        self.mf_tb_moderate = trimf(self.turb_universe, [1.5, 3,   4.5])
        self.mf_tb_turbid   = trimf(self.turb_universe, [4,   7,   10 ])

        # Dissolved Oxygen
        self.mf_do_low    = trimf(self.do_universe, [0, 2, 4 ])
        self.mf_do_medium = trimf(self.do_universe, [3, 5, 7 ])
        self.mf_do_high   = trimf(self.do_universe, [6, 10, 15])

        # --- Output MFs ---
        self.mf_out_poor     = trimf(self.out_universe, [0,  20, 40 ])
        self.mf_out_moderate = trimf(self.out_universe, [30, 50, 70 ])
        self.mf_out_good     = trimf(self.out_universe, [60, 80, 100])

    def fuzzify(self, ph: float, temperature: float,
                turbidity: float, dissolved_oxygen: float) -> dict:
        """Compute membership degrees for all inputs."""
        return {
            'ph_acidic':   compute_membership(ph,            self.ph_universe,   self.mf_ph_acidic),
            'ph_neutral':  compute_membership(ph,            self.ph_universe,   self.mf_ph_neutral),
            'ph_alkaline': compute_membership(ph,            self.ph_universe,   self.mf_ph_alkaline),
            'temp_cold':   compute_membership(temperature,   self.temp_universe, self.mf_t_cold),
            'temp_normal': compute_membership(temperature,   self.temp_universe, self.mf_t_normal),
            'temp_hot':    compute_membership(temperature,   self.temp_universe, self.mf_t_hot),
            'turb_clear':    compute_membership(turbidity,   self.turb_universe, self.mf_tb_clear),
            'turb_moderate': compute_membership(turbidity,   self.turb_universe, self.mf_tb_moderate),
            'turb_turbid':   compute_membership(turbidity,   self.turb_universe, self.mf_tb_turbid),
            'do_low':    compute_membership(dissolved_oxygen, self.do_universe, self.mf_do_low),
            'do_medium': compute_membership(dissolved_oxygen, self.do_universe, self.mf_do_medium),
            'do_high':   compute_membership(dissolved_oxygen, self.do_universe, self.mf_do_high),
        }

    def aggregate(self, fired_rules: list) -> np.ndarray:
        """Aggregate all fired rule outputs (max aggregation)."""
        aggregated = np.zeros_like(self.out_universe)
        for rule in fired_rules:
            strength = rule['strength']
            if strength <= 0:
                continue
            term = rule['output_term']
            if term == 'poor':
                clipped = np.minimum(strength, self.mf_out_poor)
            elif term == 'moderate':
                clipped = np.minimum(strength, self.mf_out_moderate)
            elif term == 'good':
                clipped = np.minimum(strength, self.mf_out_good)
            else:
                continue
            aggregated = np.maximum(aggregated, clipped)
        return aggregated

    def infer(self, ph: float, temperature: float,
              turbidity: float, dissolved_oxygen: float) -> float:
        """
        Run full inference pipeline.

        Returns
        -------
        float : crisp water quality score in [0, 100]
        """
        memberships  = self.fuzzify(ph, temperature, turbidity, dissolved_oxygen)
        fired_rules  = apply_rules(memberships)
        aggregated   = self.aggregate(fired_rules)
        crisp_output = centroid_defuzzify(self.out_universe, aggregated)
        return float(np.clip(crisp_output, 0, 100))
