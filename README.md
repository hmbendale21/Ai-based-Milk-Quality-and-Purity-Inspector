<<<<<<< HEAD
# AI-Based Smart Milk Quality & Purity Inspector

FastAPI + HTML dashboard prototype using existing Random Forest and XGBoost models.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000.

## Deploy on Render

This repository includes a Render Blueprint (`render.yaml`). To publish the demo:

1. Push the project to a GitHub repository.
2. In Render, choose **New → Blueprint**, connect that repository, then apply the Blueprint.
3. Render builds the Python service and provides its public `onrender.com` URL. The API docs are available at `/docs`.

The Blueprint uses Render's free web service. Its filesystem is temporary, so saved SQLite history may be cleared when the service restarts or redeploys. The local history database and exported CSV are excluded from Git. For durable hosted history, use persistent storage or move the database to a managed database before relying on it.

## Operating modes

- **Demo Mode** generates software-created sample readings and stores them with `data_source=synthetic`.
- **Hardware Mode** waits for an ESP32 heartbeat and real sensor readings. No sensor data is fabricated in Hardware Mode.
- History can be filtered into all, synthetic, or hardware records. Existing legacy database rows are retained and marked synthetic because the original project generated demo/simulated data.

## ESP32 API integration

1. Send a heartbeat periodically (recommended every 5 seconds):

`POST /api/device/heartbeat`

```json
{
  "device_id": "ESP32-01",
  "wifi_connected": true,
  "sensors": {
    "pH": true,
    "Temperature": true,
    "EC": true,
    "TDS": false,
    "Turbidity": true,
    "Density": false,
    "Fat": false,
    "SNF": false
  }
}
```

2. After the device has sent a heartbeat, post a reading to `POST /api/readings`:

```json
{
  "device": "ESP32-01",
  "pH": 6.7,
  "Temperature": 8.0,
  "TDS": 2400,
  "EC": 4.8,
  "Turbidity": 2400,
  "Density": 1.0295,
  "Fat": 4.0,
  "SNF": 8.7
}
```

The eight fields are retained to match the existing ML model's expected features. Values must be actual measurements or transparently documented calculations/estimates from a validated device pipeline. The sample payload above is illustrative only, not a real measurement.

## Additional endpoints

- `GET /api/device/status` – connection and last heartbeat
- `GET /api/sensors/status` – sensor availability
- `GET /api/calibration` – calibration state
- `POST /api/calibration` – save calibration status/details
- `POST /api/demo/readings` – create a synthetic demo record
- `POST /api/analyze` – preview an analysis without storing it
- `GET /api/history?source=all|synthetic|hardware` – separate history
- `GET /api/metrics` – saved model evaluation metrics

## Measurement-source caveats

The current model still expects eight features. The UI/backend identify TDS and SNF as calculated, and density/fat as potentially estimated depending on the final hardware design. EC-to-TDS conversion must be calibrated specifically for milk. Density requires a known fixed-volume chamber and repeatable filling. Low-cost optical fat estimation and turbidity readings need validation against reference instruments. Do not present these estimates as laboratory-grade measurements.

## Model limitations

The supplied models and evaluation metrics are based on the project's synthetic dataset. They have not been validated on real milk samples or physical sensors. Their current scores must not be represented as real-world accuracy. Collect reference-labelled real samples and validate/retrain only after hardware measurements are available.

## Population concern indices

The dashboard reports the model's adulteration likelihood separately from prototype concern indices for infants, patients, and adults. These indices combine that likelihood with the model's adulterant-class probabilities and illustrative concern weights (water 0.20, sugar/starch 0.35, spoilage 0.65, urea 0.75, detergent 0.85), then apply group factors (infants 1.25, patients 1.15, adults 1.0). They are unvalidated prioritization heuristics, not probabilities of illness, measured concentrations, or medical advice. Do not use them to decide whether milk is safe to consume; confirm suspected adulteration with laboratory testing.

## Calibration status

Sensors are shown as `not_configured` until the hardware is installed and calibration information is saved. This software does not perform physical sensor calibration automatically.
=======
# Ai-based-Milk-Quality-and-Purity-Inspector
For Infants , Patient and Adults Milk Purity Inspector 
>>>>>>> aa9d4cca1364ad725ca30f6ce25e69d447041223
