"""Drift statistics written with numpy only. Tests cross-check them against scipy."""
import math
import numpy as np

PSI_EPS = 1e-4


def _gammainc_upper(a: float, x: float) -> float:
    """Regularised upper incomplete gamma Q(a, x)."""
    if x <= 0:
        return 1.0
    if x < a + 1:                      # series for P, then 1 - P
        term = total = 1.0 / a
        n = a
        for _ in range(500):
            n += 1
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-14:
                break
        return max(0.0, 1.0 - total * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    tiny = 1e-300                      # continued fraction (Lentz)
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-14:
            break
    return min(1.0, h * math.exp(-x + a * math.log(x) - math.lgamma(a)))


def chi2_sf(x: float, df: int) -> float:
    return _gammainc_upper(df / 2.0, x / 2.0)


def ks_two_sample(a, b):
    """Two-sample Kolmogorov-Smirnov: statistic D and the asymptotic p-value."""
    a = np.sort(np.asarray(a, float))
    b = np.sort(np.asarray(b, float))
    n, m = len(a), len(b)
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / n
    cdf_b = np.searchsorted(b, allv, side="right") / m
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d      # Stephens' small-sample correction
    if lam < 1e-9:
        return d, 1.0
    s = 0.0
    for k in range(1, 101):
        t = 2 * (-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam)
        s += t
        if abs(t) < 1e-12:
            break
    return d, float(min(1.0, max(0.0, s)))


def quantile_edges(ref, bins=10):
    edges = np.unique(np.quantile(np.asarray(ref, float), np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        lo, hi = float(np.min(ref)), float(np.max(ref))
        edges = np.linspace(lo, hi if hi > lo else lo + 1, 3)
    edges = edges.copy()
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def proportions(x, edges):
    counts, _ = np.histogram(np.asarray(x, float), bins=edges)
    return counts / max(1, counts.sum())


def psi_from_props(p_ref, p_cur):
    r = np.clip(np.asarray(p_ref, float), PSI_EPS, None)
    c = np.clip(np.asarray(p_cur, float), PSI_EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_numeric(ref, cur, bins=10):
    edges = quantile_edges(ref, bins)
    return psi_from_props(proportions(ref, edges), proportions(cur, edges)), edges


def chi2_categorical(ref, cur, cats):
    """Chi-square test of homogeneity on a 2 x k table of counts."""
    r = np.array([sum(1 for v in ref if v == c) for c in cats], float)
    u = np.array([sum(1 for v in cur if v == c) for c in cats], float)
    keep = (r + u) > 0
    r, u = r[keep], u[keep]
    if len(r) < 2:
        return 0.0, 1.0, 0
    n1, n2 = r.sum(), u.sum()
    tot = r + u
    e1 = tot * n1 / (n1 + n2)
    e2 = tot * n2 / (n1 + n2)
    chi = float(np.sum((r - e1) ** 2 / e1) + np.sum((u - e2) ** 2 / e2))
    df = len(r) - 1
    return chi, chi2_sf(chi, df), df


def psi_label(v):
    if v < 0.1:
        return "stable"
    if v < 0.25:
        return "moderate"
    return "significant"
