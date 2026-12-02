import json
import os
import re
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import data, drift, evaluate

BASE = os.path.dirname(os.path.abspath(__file__))
COMMIT = (os.environ.get("RENDER_GIT_COMMIT") or "dev")[:7]
MAX_NUMS = 5000

app = FastAPI(title="DriftWatch", docs_url=None, redoc_url=None)


class PasteIn(BaseModel):
    reference: str
    current: str


def _nums(text):
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text or "")][:MAX_NUMS]


@lru_cache(maxsize=1)
def _bench():
    path = os.path.join(BASE, "bench.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    return evaluate.run()


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {"ok": True, "commit": COMMIT}


@app.get("/api/config")
def config():
    return {"scenarios": {k: v["name"] for k, v in data.SCENARIOS.items()}, "features": data.FEATURES,
            "psi_flag": drift.PSI_FLAG, "alpha": drift.ALPHA}


@app.get("/api/run")
def run(scenario: str = "income_shift", seed: int = 1, strength: float = 1.0):
    if scenario not in data.SCENARIOS:
        raise HTTPException(400, "Unknown scenario.")
    if not 0.0 <= strength <= 1.5:
        raise HTTPException(400, "Strength must be between 0 and 1.5.")
    return drift.run_scenario(scenario, max(1, min(int(seed), 9999)), strength)


@app.post("/api/paste")
def paste(b: PasteIn):
    ref, cur = _nums(b.reference), _nums(b.current)
    try:
        return drift.analyze_pasted(ref, cur)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/benchmark")
def benchmark():
    return _bench()


app.mount("/static", StaticFiles(directory=os.path.join(BASE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))
