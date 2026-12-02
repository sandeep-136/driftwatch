"""Fictional tabular data for a made-up loan-scoring model, with drift injected on purpose."""
import numpy as np

CATS = {"region": ["north", "south", "east", "west"], "channel": ["web", "branch", "partner"]}
FEATURES = [
    {"name": "age", "kind": "numeric", "note": "applicant age in years"},
    {"name": "income", "kind": "numeric", "note": "monthly income, skewed"},
    {"name": "utilization", "kind": "numeric", "note": "share of credit limit in use (0 to 1)"},
    {"name": "region", "kind": "categorical", "note": "applicant region"},
    {"name": "channel", "kind": "categorical", "note": "how the application arrived"},
]
SCENARIOS = {
    "stable": {"name": "No drift (control)", "drift": []},
    "income_shift": {"name": "Income level shifts up", "drift": ["income"]},
    "mix_change": {"name": "Channel mix changes", "drift": ["channel"]},
    "multi": {"name": "Several features drift", "drift": ["age", "utilization", "region"]},
}


def _draw(rng, n, shifts, strength):
    s = strength
    age = rng.normal(38 + (7 * s if "age" in shifts else 0), 9, n).clip(18, 80)
    income = rng.lognormal(np.log(52000 * (1 + (0.35 * s if "income" in shifts else 0))) , 0.45, n)
    a, b = (2.0, 5.0) if "utilization" not in shifts else (2.0 + 1.6 * s, 5.0 - 1.4 * s)
    util = rng.beta(a, max(b, 1.2), n)
    rp = np.array([0.30, 0.25, 0.25, 0.20])
    if "region" in shifts:
        rp = rp + s * np.array([-0.10, 0.04, -0.04, 0.10])
    cp = np.array([0.55, 0.30, 0.15])
    if "channel" in shifts:
        cp = cp + s * np.array([-0.25, 0.08, 0.17])
    rp, cp = np.clip(rp, 0.01, None), np.clip(cp, 0.01, None)
    region = rng.choice(CATS["region"], n, p=rp / rp.sum())
    channel = rng.choice(CATS["channel"], n, p=cp / cp.sum())
    return {"age": age, "income": income, "utilization": util,
            "region": [str(x) for x in region], "channel": [str(x) for x in channel]}


def generate(scenario, seed, n=1500, strength=1.0):
    rng = np.random.default_rng(seed)
    ref = _draw(rng, n, [], 0)
    drift = SCENARIOS[scenario]["drift"]
    cur = _draw(rng, n, drift, strength)
    return ref, cur, drift
