"""Benchmark over generated runs. Writes app/bench.json when run as a module."""
import json
import os
from . import drift, data


def run(seeds=range(1, 31), strength=1.0):
    out = {}
    for sc in data.SCENARIOS:
        tp = fp = fn = 0
        feat_checks = 0
        runs_with_false = 0
        for s in seeds:
            sm = drift.run_scenario(sc, s, strength)["summary"]
            tp += sm["true_hits"]; fp += sm["false_alarms"]; fn += sm["missed"]
            feat_checks += len(data.FEATURES)
            runs_with_false += 1 if sm["false_alarms"] else 0
        out[sc] = {"name": data.SCENARIOS[sc]["name"], "runs": len(list(seeds)), "true_hits": tp,
                   "missed": fn, "false_alarms": fp, "runs_with_false_alarm": runs_with_false,
                   "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    sens = []
    for st in (0.15, 0.3, 0.5, 1.0):
        hit = miss = 0
        for sc in ("income_shift", "mix_change", "multi"):
            for s in seeds:
                sm = drift.run_scenario(sc, s, st)["summary"]
                hit += sm["true_hits"]; miss += sm["missed"]
        sens.append({"strength": st, "recall": round(hit / (hit + miss), 3)})
    return {"strength": strength, "seeds": [min(seeds), max(seeds)], "by_scenario": out, "sensitivity": sens}


if __name__ == "__main__":
    res = run()
    with open(os.path.join(os.path.dirname(__file__), "bench.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
