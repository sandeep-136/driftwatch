import numpy as np
from . import stats, data

PSI_FLAG = 0.25      # common rule of thumb: 0.25 and above is a large shift
ALPHA = 0.01


def analyze_numeric(ref, cur):
    psi, edges = stats.psi_numeric(ref, cur)
    d, p = stats.ks_two_sample(ref, cur)
    pr, pc = stats.proportions(ref, edges), stats.proportions(cur, edges)
    shown = [{"ref": float(a), "cur": float(b)} for a, b in zip(pr, pc)]
    flagged = psi >= PSI_FLAG or p < ALPHA
    return {"kind": "numeric", "psi": round(psi, 4), "psi_label": stats.psi_label(psi),
            "ks": round(d, 4), "p": p, "test": "KS", "flagged": bool(flagged), "bins": shown,
            "ref_mean": round(float(np.mean(ref)), 3), "cur_mean": round(float(np.mean(cur)), 3)}


def analyze_categorical(ref, cur, cats):
    chi, p, df = stats.chi2_categorical(ref, cur, cats)
    pr = np.array([sum(1 for v in ref if v == c) for c in cats], float)
    pc = np.array([sum(1 for v in cur if v == c) for c in cats], float)
    pr, pc = pr / max(1, pr.sum()), pc / max(1, pc.sum())
    psi = stats.psi_from_props(pr, pc)
    flagged = psi >= PSI_FLAG or p < ALPHA
    return {"kind": "categorical", "psi": round(psi, 4), "psi_label": stats.psi_label(psi),
            "chi2": round(chi, 3), "df": df, "p": p, "test": "chi-square", "flagged": bool(flagged),
            "bins": [{"label": c, "ref": float(a), "cur": float(b)} for c, a, b in zip(cats, pr, pc)]}


def run_scenario(scenario, seed, strength=1.0, n=1500):
    ref, cur, drift = data.generate(scenario, seed, n, strength)
    feats = []
    for f in data.FEATURES:
        nm = f["name"]
        r = analyze_numeric(ref[nm], cur[nm]) if f["kind"] == "numeric" else analyze_categorical(ref[nm], cur[nm], data.CATS[nm])
        r.update(name=nm, note=f["note"], injected=(nm in drift and strength > 0))
        feats.append(r)
    tp = sum(1 for f in feats if f["flagged"] and f["injected"])
    fp = sum(1 for f in feats if f["flagged"] and not f["injected"])
    fn = sum(1 for f in feats if not f["flagged"] and f["injected"])
    return {"scenario": scenario, "seed": seed, "strength": strength, "n": n, "features": feats,
            "summary": {"flagged": tp + fp, "injected": tp + fn, "true_hits": tp, "false_alarms": fp, "missed": fn}}


def analyze_pasted(ref, cur):
    if len(ref) < 30 or len(cur) < 30:
        raise ValueError("Each list needs at least 30 numbers.")
    r = analyze_numeric(np.asarray(ref, float), np.asarray(cur, float))
    r["name"] = "your column"
    return r
