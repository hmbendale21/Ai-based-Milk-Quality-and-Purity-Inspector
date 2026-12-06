"""FastAPI backend for the Smart Milk Quality & Purity Inspector.
Synthetic demo readings and future ESP32 hardware readings are stored separately.
"""
import json, sqlite3, time, uuid
from pathlib import Path
from threading import RLock
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import decision as D

BASE = Path(__file__).parent
q = joblib.load(BASE / "models/quality_model.joblib")
a = joblib.load(BASE / "models/adulteration_model.joblib")
FEATURES = q["features"]
DB_PATH = BASE / "milk_history.db"
lock = RLock()

app = FastAPI(title="AI-Based Smart Milk Quality & Purity Inspector", version="2.0")

# Migrate an existing database without deleting its historical readings.
with sqlite3.connect(DB_PATH) as conn:
    conn.execute("""CREATE TABLE IF NOT EXISTS readings(
      id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, device TEXT,
      pH REAL, Temperature REAL, TDS REAL, EC REAL, Turbidity REAL,
      Density REAL, Fat REAL, SNF REAL, grade TEXT, adulteration_risk REAL,
      adulterant TEXT, mqi REAL, freshness REAL, fresh_label TEXT, suitability TEXT)""")
    existing = {row[1] for row in conn.execute("PRAGMA table_info(readings)")}
    additions = {
      "sample_id": "TEXT", "data_source": "TEXT NOT NULL DEFAULT 'synthetic'",
      "measurement_method": "TEXT", "sensor_status": "TEXT",
      "calibration_status": "TEXT NOT NULL DEFAULT 'not_configured'", "device_id": "TEXT",
      "risk_infants": "REAL", "risk_patients": "REAL", "risk_adults": "REAL",
      "suitability_infants": "REAL", "suitability_patients": "REAL", "suitability_adults": "REAL"
    }
    for name, typ in additions.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE readings ADD COLUMN {name} {typ}")
    conn.execute("UPDATE readings SET sample_id = 'LEGACY-' || id WHERE sample_id IS NULL")
    conn.execute("UPDATE readings SET data_source='synthetic' WHERE data_source IS NULL OR data_source=''")
    conn.execute("""CREATE TABLE IF NOT EXISTS calibration(
      sensor TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'not_configured',
      details TEXT, updated_at REAL)""")

# Hardware remains disconnected until an ESP32 heartbeat is received.
device_state = {"connected": False, "device_id": None, "last_seen": None,
                "wifi_connected": False, "sensors": {}}
SENSORS = ["pH", "Temperature", "EC", "TDS", "Turbidity", "Density", "Fat", "SNF"]

class Reading(BaseModel):
    pH: float; Temperature: float; TDS: float; EC: float
    Turbidity: float; Density: float; Fat: float; SNF: float
    device: str = "ESP32-01"

class Heartbeat(BaseModel):
    device_id: str = "ESP32-01"
    wifi_connected: bool = False
    sensors: dict[str, bool] = Field(default_factory=dict)

class CalibrationUpdate(BaseModel):
    sensor: str
    status: str = "configured"
    details: str = ""


def model_dump(model):
    return model.model_dump() if hasattr(model, "model_dump") else model.dict()

def analyse(r: dict) -> dict:
    X = pd.DataFrame([[r[f] for f in FEATURES]], columns=FEATURES)
    pg = q["model"].predict_proba(X)[0]
    proba = {c: float(p) for c, p in zip(q["encoder"].classes_, pg)}
    grade = max(proba, key=proba.get)
    risk = float(a["model"].predict_proba(X)[0][1])
    pt = a["type_model"].predict_proba(X)[0]
    types = {c: float(p) for c, p in zip(a["type_encoder"].classes_, pt)}
    adulterant = max(types, key=types.get)
    group_risk = D.group_risk_scores(risk, types)
    m = D.mqi(r, proba, risk)
    f, fl = D.freshness(r)
    suitability_by_group = D.group_suitability_scores(m, f, group_risk)
    return dict(grade=grade, grade_proba=proba, adulteration_risk=risk,
      risk_by_group=group_risk,
      suitability_by_group=suitability_by_group,
      adulterant=adulterant, adulterant_proba=types, mqi=round(m, 1),
      freshness=round(f, 1), fresh_label=fl, suitability=D.suitability(m, fl, risk),
      status={k: D.param_status(k, r[k]) for k in FEATURES})

def store_reading(d: dict, source: str):
    out = analyse(d)
    sid = f"{'DEMO' if source == 'synthetic' else 'HW'}-{uuid.uuid4().hex[:8].upper()}"
    methods = {"pH":"sensor", "Temperature":"sensor", "EC":"sensor",
      "TDS":"calculated_from_EC (requires milk-specific calibration)",
      "Turbidity":"sensor (milk calibration required)",
      "Density":"estimated_or_load_cell_with_fixed_volume",
      "Fat":"optical_estimate (requires reference validation)",
      "SNF":"calculated_estimate"}
    calibration_status = "not_configured" if source == "hardware" else "not_applicable_demo"
    with lock, sqlite3.connect(DB_PATH) as conn:
        conn.execute("""INSERT INTO readings(ts,device,pH,Temperature,TDS,EC,Turbidity,Density,Fat,SNF,
          grade,adulteration_risk,adulterant,mqi,freshness,fresh_label,suitability,
          sample_id,data_source,measurement_method,sensor_status,calibration_status,device_id,
          risk_infants,risk_patients,risk_adults,suitability_infants,suitability_patients,suitability_adults)
          VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
          (time.time(), d["device"], *[d[f] for f in FEATURES], out["grade"], out["adulteration_risk"],
           out["adulterant"], out["mqi"], out["freshness"], out["fresh_label"], out["suitability"],
           sid, source, json.dumps(methods), json.dumps(device_state["sensors"] if source == "hardware" else {}),
           calibration_status, d["device"] if source == "hardware" else None,
           out["risk_by_group"]["infants"], out["risk_by_group"]["patients"], out["risk_by_group"]["adults"],
           out["suitability_by_group"]["infants"], out["suitability_by_group"]["patients"], out["suitability_by_group"]["adults"]))
    return {"sample_id": sid, "data_source": source, "measurement_method": methods,
            "calibration_status": calibration_status, "reading": d, **out}

@app.post("/api/demo/readings")
def demo_reading(r: Reading):
    d = model_dump(r)
    return store_reading(d, "synthetic")

@app.post("/api/readings")
def hardware_reading(r: Reading):
    if not device_state["connected"]:
        raise HTTPException(503, "ESP32 heartbeat not received. Hardware readings are not accepted until device connection is established.")
    d = model_dump(r)
    device_state["last_seen"] = time.time()
    return store_reading(d, "hardware")

@app.post("/api/analyze")
def preview(r: Reading):
    d = model_dump(r)
    return {"reading": d, **analyse(d), "data_source": "preview_only"}

@app.post("/api/device/heartbeat")
def heartbeat(h: Heartbeat):
    device_state.update(connected=True, device_id=h.device_id, last_seen=time.time(),
                        wifi_connected=h.wifi_connected, sensors=h.sensors)
    return {"ok": True, **device_state}

@app.get("/api/device/status")
def device_status():
    last = device_state["last_seen"]
    connected = bool(last and time.time() - last <= 15)
    device_state["connected"] = connected
    return {**device_state, "connected": connected,
            "last_communication_seconds": round(time.time()-last, 1) if last else None}

@app.get("/api/sensors/status")
def sensor_status():
    return {name: {"available": bool(device_state["sensors"].get(name, False)) if device_state["connected"] else False,
                   "status": "available" if device_state["connected"] and device_state["sensors"].get(name, False) else "not_configured"}
            for name in SENSORS}

@app.get("/api/calibration")
def get_calibration():
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT sensor,status,details,updated_at FROM calibration").fetchall()
    saved = {r[0]: {"status": r[1], "details": r[2], "updated_at": r[3]} for r in rows}
    return {s: saved.get(s, {"status":"not_configured", "details":"Hardware not installed/calibrated"}) for s in SENSORS}

@app.post("/api/calibration")
def save_calibration(c: CalibrationUpdate):
    if c.sensor not in SENSORS: raise HTTPException(400, "Unknown sensor")
    if c.status not in ("configured", "not_configured", "needs_calibration"):
        raise HTTPException(400, "Invalid calibration status")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT OR REPLACE INTO calibration(sensor,status,details,updated_at) VALUES(?,?,?,?)",
                     (c.sensor,c.status,c.details,time.time()))
    return {"ok": True, "sensor": c.sensor, "status": c.status}

@app.get("/api/history")
def history(limit: int = 10, source: str = Query("all", pattern="^(all|synthetic|hardware)$")):
    sql = "SELECT ts,device,pH,Temperature,TDS,EC,Turbidity,Density,Fat,SNF,grade,adulteration_risk,adulterant,mqi,freshness,fresh_label,suitability,sample_id,data_source,measurement_method,calibration_status,device_id,risk_infants,risk_patients,risk_adults,suitability_infants,suitability_patients,suitability_adults FROM readings"
    args = []
    if source != "all": sql += " WHERE data_source=?"; args.append(source)
    sql += " ORDER BY id DESC LIMIT ?"; args.append(min(max(limit,1),500))
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(sql,args).fetchall()]
    for row in rows:
        if row["risk_infants"] is None or row["risk_patients"] is None or row["risk_adults"] is None:
            scores = D.group_risk_scores(row["adulteration_risk"] or 0, row["adulterant"] or "pure")
            row["risk_infants"] = scores["infants"]
            row["risk_patients"] = scores["patients"]
            row["risk_adults"] = scores["adults"]
        if row["suitability_infants"] is None or row["suitability_patients"] is None or row["suitability_adults"] is None:
            scores = D.group_suitability_scores(row["mqi"] or 0, row["freshness"] or 0,
                {"infants": row["risk_infants"], "patients": row["risk_patients"], "adults": row["risk_adults"]})
            row["suitability_infants"] = scores["infants"]
            row["suitability_patients"] = scores["patients"]
            row["suitability_adults"] = scores["adults"]
    return rows

@app.get("/api/ideal")
def ideal(): return {k: {"low": v[0], "high": v[1]} for k, v in D.IDEAL.items()}

@app.get("/api/metrics")
def metrics(): return json.load(open(BASE / "reports/metrics.json"))

app.mount("/reports", StaticFiles(directory=BASE / "reports"), name="reports")
@app.get("/")
def home(): return FileResponse(BASE / "static/index.html")
