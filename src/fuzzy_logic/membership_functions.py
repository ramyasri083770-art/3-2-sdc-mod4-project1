import numpy as np

def trimf(x, abc):
    """Triangular membership function.
    
    Parameters:
        x   : array of x-values
        abc : [a, b, c] — left foot, peak, right foot
    Returns:
        y   : membership degrees in [0,1]
    """
    a, b, c = abc
    y = np.zeros_like(x, dtype=float)
    # Rising slope
    idx = (a < x) & (x <= b)
    y[idx] = (x[idx] - a) / (b - a) if b != a else 1.0
    # Falling slope
    idx = (b < x) & (x < c)
    y[idx] = (c - x[idx]) / (c - b) if c != b else 1.0
    # Peak
    y[x == b] = 1.0
    return np.clip(y, 0, 1)


def trapmf(x, abcd):
    """Trapezoidal membership function.
    
    Parameters:
        x    : array of x-values
        abcd : [a, b, c, d] — left foot, left shoulder, right shoulder, right foot
    Returns:
        y    : membership degrees in [0,1]
    """
    a, b, c, d = abcd
    y = np.zeros_like(x, dtype=float)
    # Rising slope
    if b != a:
        idx = (a < x) & (x < b)
        y[idx] = (x[idx] - a) / (b - a)
    # Flat top
    idx = (b <= x) & (x <= c)
    y[idx] = 1.0
    # Falling slope
    if d != c:
        idx = (c < x) & (x < d)
        y[idx] = (d - x[idx]) / (d - c)
    return np.clip(y, 0, 1)


def gaussmf(x, mean, sigma):
    """Gaussian membership function."""
    return np.exp(-((x - mean) ** 2) / (2 * sigma ** 2))


def and_mf(*membership_values):
    """Fuzzy AND (min) of multiple membership values."""
    return min(membership_values)


def or_mf(*membership_values):
    """Fuzzy OR (max) of multiple membership values."""
    return max(membership_values)


def compute_membership(value, universe, mf_values):
    """Compute membership degree for a crisp value via linear interpolation."""
    return float(np.interp(value, universe, mf_values))


def centroid_defuzzify(universe, aggregated):
    """Centroid defuzzification."""
    total = np.sum(aggregated)
    if total == 0:
        return float(np.mean(universe))
    return float(np.sum(universe * aggregated) / total)
