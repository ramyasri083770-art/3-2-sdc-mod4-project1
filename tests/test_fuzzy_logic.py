"""Unit tests for the fuzzy logic water quality system."""

import sys
import os
import unittest
import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.fuzzy_logic.water_quality_fuzzy import WaterQualityFuzzySystem
from src.fuzzy_logic.membership_functions import trimf, compute_membership, centroid_defuzzify
from src.fuzzy_logic.inference_engine import MamdaniInferenceEngine
from src.fuzzy_logic.fuzzy_rules import apply_rules


class TestMembershipFunctions(unittest.TestCase):
    """Tests for membership_functions.py"""

    def test_trimf_peak(self):
        """Peak of triangular MF should be 1."""
        x = np.array([7.0])
        mf = trimf(x, [6, 7, 8])
        self.assertAlmostEqual(float(mf[0]), 1.0, places=5)

    def test_trimf_outside(self):
        """Values outside the triangle should have membership 0."""
        x = np.array([0.0, 14.0])
        mf = trimf(x, [6, 7, 8])
        np.testing.assert_array_equal(mf, [0.0, 0.0])

    def test_trimf_midpoint(self):
        """Midpoint on rising slope should be 0.5."""
        x = np.array([6.5])
        mf = trimf(x, [6, 7, 8])
        self.assertAlmostEqual(float(mf[0]), 0.5, places=5)

    def test_compute_membership_range(self):
        """Computed membership should be in [0, 1]."""
        universe = np.arange(0, 14.1, 0.1)
        mf = trimf(universe, [6, 7, 8])
        for val in [5.0, 6.5, 7.0, 7.5, 9.0]:
            m = compute_membership(val, universe, mf)
            self.assertGreaterEqual(m, 0.0)
            self.assertLessEqual(m, 1.0)

    def test_centroid_defuzzify(self):
        """Centroid of a symmetric MF should be near its symmetric centre."""
        universe = np.arange(0, 100.5, 0.5)
        mf = trimf(universe, [40, 60, 80])
        centroid = centroid_defuzzify(universe, mf)
        self.assertAlmostEqual(centroid, 60.0, delta=1.0)


class TestFuzzyRules(unittest.TestCase):
    """Tests for fuzzy_rules.py — apply_rules()"""

    def _get_memberships(self, ph_n=0.9, do_h=0.9, tb_cl=0.9, t_n=0.9,
                         ph_a=0, ph_al=0,
                         t_c=0, t_h=0,
                         tb_m=0, tb_t=0,
                         do_m=0, do_l=0):
        return {
            'ph_acidic': ph_a, 'ph_neutral': ph_n, 'ph_alkaline': ph_al,
            'temp_cold': t_c,  'temp_normal': t_n,  'temp_hot': t_h,
            'turb_clear': tb_cl, 'turb_moderate': tb_m, 'turb_turbid': tb_t,
            'do_low': do_l, 'do_medium': do_m, 'do_high': do_h,
        }

    def test_good_conditions_fire(self):
        """Under ideal conditions, at least one 'good' rule should fire."""
        memberships = self._get_memberships()
        fired = apply_rules(memberships)
        good_strengths = [r['strength'] for r in fired if r['output_term'] == 'good']
        self.assertTrue(max(good_strengths) > 0.5)

    def test_acidic_fires_poor(self):
        """Highly acidic pH should trigger a 'poor' rule."""
        memberships = self._get_memberships(ph_n=0, ph_a=0.95, do_h=0, do_m=0.2, do_l=0.8, tb_t=0.7, t_n=0.5)
        fired = apply_rules(memberships)
        poor_strengths = [r['strength'] for r in fired if r['output_term'] == 'poor']
        self.assertTrue(max(poor_strengths) > 0.5)

    def test_returns_list(self):
        """apply_rules should return a non-empty list of dicts."""
        fired = apply_rules(self._get_memberships())
        self.assertIsInstance(fired, list)
        self.assertGreater(len(fired), 0)
        for rule in fired:
            self.assertIn('output_term', rule)
            self.assertIn('strength', rule)


class TestInferenceEngine(unittest.TestCase):
    """Tests for MamdaniInferenceEngine"""

    def setUp(self):
        self.engine = MamdaniInferenceEngine()

    def test_good_quality(self):
        """Ideal parameters should produce high score (>= 55)."""
        score = self.engine.infer(ph=7.0, temperature=20.0,
                                   turbidity=1.0, dissolved_oxygen=9.0)
        self.assertGreaterEqual(score, 55)

    def test_poor_quality(self):
        """Worst-case parameters should produce low score (<= 45)."""
        score = self.engine.infer(ph=4.0, temperature=37.0,
                                   turbidity=9.0, dissolved_oxygen=1.5)
        self.assertLessEqual(score, 45)

    def test_score_range(self):
        """Score must always be in [0, 100]."""
        test_cases = [
            (7.0, 20.0, 1.0, 9.0),
            (4.0, 36.0, 9.0, 1.0),
            (7.5, 15.0, 3.0, 6.0),
            (9.0, 28.0, 5.0, 4.0),
        ]
        for ph, t, tb, do in test_cases:
            s = self.engine.infer(ph=ph, temperature=t, turbidity=tb,
                                   dissolved_oxygen=do)
            self.assertGreaterEqual(s, 0, f"Score below 0 for {(ph,t,tb,do)}")
            self.assertLessEqual(s,  100, f"Score above 100 for {(ph,t,tb,do)}")


class TestWaterQualityFuzzySystem(unittest.TestCase):
    """Integration tests for WaterQualityFuzzySystem"""

    def setUp(self):
        self.system = WaterQualityFuzzySystem()

    def test_returns_dict_keys(self):
        """assess_water_quality must return all required keys."""
        result = self.system.assess_water_quality(
            ph=7.0, temperature=20.0, turbidity=1.0, dissolved_oxygen=8.5)
        for key in ('score', 'category', 'ph', 'temperature',
                    'turbidity', 'dissolved_oxygen'):
            self.assertIn(key, result)

    def test_good_water_category(self):
        result = self.system.assess_water_quality(
            ph=7.0, temperature=20.0, turbidity=1.0, dissolved_oxygen=9.0)
        self.assertIn(result['category'], ['Good', 'Moderate'])
        self.assertGreaterEqual(result['score'], 0)

    def test_poor_water_category(self):
        result = self.system.assess_water_quality(
            ph=4.5, temperature=36.0, turbidity=9.0, dissolved_oxygen=1.5)
        self.assertEqual(result['category'], 'Poor')

    def test_score_range(self):
        result = self.system.assess_water_quality(
            ph=7.2, temperature=22.0, turbidity=1.5, dissolved_oxygen=8.0)
        self.assertGreaterEqual(result['score'], 0)
        self.assertLessEqual(result['score'], 100)

    def test_save_load(self):
        """Model should be saveable and loadable."""
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp:
            path = tmp.name
        try:
            self.system.save_model(path)
            loaded = WaterQualityFuzzySystem.load_model(path)
            result = loaded.assess_water_quality(
                ph=7.0, temperature=20.0, turbidity=1.0, dissolved_oxygen=8.0)
            self.assertIn('score', result)
        finally:
            os.unlink(path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
