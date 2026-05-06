"""
Fuzzy rules for water quality assessment.

Each rule is represented as a function that takes precomputed membership
values and returns a dict:
  {'output_term': str, 'strength': float}

The rules follow the Mamdani inference approach:
  strength = fuzzy AND/OR of antecedent memberships
"""

from .membership_functions import and_mf, or_mf


def apply_rules(memberships: dict) -> list:
    """
    Apply all fuzzy rules and return fired rules list.

    Parameters
    ----------
    memberships : dict
        Keys are 'ph_acidic', 'ph_neutral', 'ph_alkaline',
                  'temp_cold', 'temp_normal', 'temp_hot',
                  'turb_clear', 'turb_moderate', 'turb_turbid',
                  'do_low', 'do_medium', 'do_high'

    Returns
    -------
    list of dicts  [{'output_term': str, 'strength': float}, ...]
    """
    ph_a  = memberships['ph_acidic']
    ph_n  = memberships['ph_neutral']
    ph_al = memberships['ph_alkaline']
    t_c   = memberships['temp_cold']
    t_n   = memberships['temp_normal']
    t_h   = memberships['temp_hot']
    tb_cl = memberships['turb_clear']
    tb_m  = memberships['turb_moderate']
    tb_t  = memberships['turb_turbid']
    do_l  = memberships['do_low']
    do_m  = memberships['do_medium']
    do_h  = memberships['do_high']

    fired = []

    # Rule 1 — Optimal conditions → Good
    fired.append({
        'output_term': 'good',
        'strength': and_mf(ph_n, t_n, tb_cl, do_h)
    })

    # Rule 2 — Acceptable conditions → Moderate/Good
    fired.append({
        'output_term': 'good',
        'strength': and_mf(ph_n, t_n, tb_cl, do_m)
    })

    # Rule 3 — Slightly off → Moderate
    fired.append({
        'output_term': 'moderate',
        'strength': and_mf(ph_n, t_n, tb_m, do_m)
    })

    # Rule 4 — Elevated turbidity with medium DO → Moderate
    fired.append({
        'output_term': 'moderate',
        'strength': and_mf(ph_n, tb_m, do_h)
    })

    # Rule 5 — High temperature + low DO → Poor
    fired.append({
        'output_term': 'poor',
        'strength': and_mf(t_h, do_l)
    })

    # Rule 6 — Acidic pH → Poor
    fired.append({
        'output_term': 'poor',
        'strength': ph_a
    })

    # Rule 7 — Alkaline pH → Poor
    fired.append({
        'output_term': 'poor',
        'strength': ph_al
    })

    # Rule 8 — Very turbid → Poor
    fired.append({
        'output_term': 'poor',
        'strength': tb_t
    })

    # Rule 9 — Very low DO → Poor
    fired.append({
        'output_term': 'poor',
        'strength': do_l
    })

    # Rule 10 — Cold + good pH + clear → Moderate (cold affects aquatic life)
    fired.append({
        'output_term': 'moderate',
        'strength': and_mf(t_c, ph_n, tb_cl)
    })

    return fired
