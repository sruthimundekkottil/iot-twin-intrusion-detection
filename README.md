# TwinGuard Digital Twin IDS
An educational IoT digital twin combining flow-based ML detection with twin-state consistency checks.

## Dashboard screenshots
![Dashboard overview](docs/dashboard_overview.png)
![Alert feed and metrics](docs/dashboard_alerts.png)

## Overview
TwinGuard simulates five sensors and one gateway. Each device emits a Ditto-style Thing JSON document with a stable thingId, attributes, and features. Telemetry includes temperature and packet rate; flow data adds packet rate, bytes, distinct ports, and connection count.

The simulator injects configurable DoS floods, port scans, and subtle spoofed sensor data, plus benign firmware-update and maintenance bursts. All simulator data is synthetic. The NSL-KDD experiment is a separate binary normal-versus-attack baseline.

Flow-based detection sees traffic but not falsified sensor values. The twin keeps an expected state per device, so telemetry that looks plausible on the network but is wrong for that device can still be flagged.

## Architecture & How It Works
```mermaid
flowchart LR
    S[Simulator and synthetic run generator] --> J[Thing JSON plus flow features]
    J -->|MQTT mode| Q[(Mosquitto)]
    Q --> T[Twin message processor]
    T --> A[Detector A: flow Random Forest]
    T --> B[Detector B: EWMA consistency]
    J --> F[JSONL and CSV files]
    A --> O[Alert log and metrics]
    B --> O
    T --> O
    F --> D[Streamlit dashboard]
    O --> D
```
- **Simulation:** src/simulator.py writes Thing telemetry to JSONL and labels each device/timestep in a ground-truth CSV. Attack windows use type, target_device, start_time, and duration.
- **Detector A:** src/phase3_ids.py trains a scikit-learn Random Forest on four simulator flow features. Grouped splitting keeps complete attack events out of training.
- **Detector B:** the twin learns per-device normal means and deviation bands, updates them with an EWMA, and flags traffic or temperature that diverges from expected state.
- **Messaging and views:** MQTT topics are twinguard/physical/{device_id}, twinguard/twin/{device_id}, and twinguard/alerts. The dashboard reads generated files.

## Results
The simulator detector results use 12 generated runs and a held-out split of complete event groups. The test set contains eight attack events and 47 labelled attack records.

| Attack type | Held-out events | Records | ML precision | ML recall | ML F1 | Twin precision | Twin recall | Twin F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DoS flood | 5 | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Port scan | 2 | 10 | 1.000 | 1.000 | 1.000 | 0.833 | 1.000 | 0.909 |
| Spoofed sensor data | 1 | 7 | 0.000 | 0.000 | 0.000 | 0.150 | 0.429 | 0.222 |

Spoofed sensor data has only one held-out event (7 records), so its numbers are anecdotal. DoS and port scan results show that a few events were caught, not a proven detection rate.

NSL-KDD is evaluated separately on official KDDTest+ after training on KDDTrain+. Labels are binary: normal or attack.

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Random Forest | 0.969 | 0.641 | 0.772 |
| PyTorch MLP | 0.924 | 0.670 | 0.777 |

Recall is low because KDDTest+ contains attack types absent from KDDTrain+; Random Forest was selected on validation F1, not test F1.

## Quick Start
1. Create a Python 3.11 virtual environment.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
On macOS or Linux, activate it with:
```bash
source .venv/bin/activate
```
2. Install dependencies.
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
3. Download NSL-KDD from the public mirror.
```powershell
New-Item -ItemType Directory -Force data/raw
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt" -OutFile "data/raw/KDDTrain+.txt"
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt" -OutFile "data/raw/KDDTest+.txt"
```
4. Train the NSL-KDD baseline.
```powershell
.\.venv\Scripts\python.exe -m src.train_models
```
5. Generate telemetry, flow features, and ground truth.
```powershell
.\.venv\Scripts\python.exe -m src.simulator
```
6. Train the simulator detector and evaluate both detectors.
```powershell
.\.venv\Scripts\python.exe -m src.phase3_ids
```
7. Run the tests.
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
8. Open the dashboard.
```powershell
.\.venv\Scripts\python.exe -m streamlit run src/dashboard.py
```

## Run Modes
### Local evaluation
```powershell
.\.venv\Scripts\python.exe -m src.phase3_ids --transport local
```
### MQTT broker
```powershell
docker compose up -d mosquitto
```
### MQTT evaluation
```powershell
.\.venv\Scripts\python.exe -m src.phase3_ids --transport mqtt
```
### Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run src/dashboard.py
```

## Configuration
| Variable or flag | Description | Default |
|---|---|---|
| simulator --steps | One-second simulation steps | 60 |
| simulator --interval-seconds | Seconds between records | 1.0 |
| simulator --seed | Reproducible jitter seed | 42 |
| simulator --start-timestamp | ISO-8601 time for record zero | 2026-01-01T00:00:00+00:00 |
| simulator --attacks-config | JSON attack schedule | docs/phase2_attacks.example.json |
| phase3_ids --runs | Synthetic runs for grouped evaluation | 12 |
| phase3_ids --steps | Steps per generated run | 60 |
| phase3_ids --transport | local or mqtt message path | local |
| phase3_ids --mqtt-host | Mosquitto hostname | localhost |
| phase3_ids --mqtt-port | Mosquitto port | 1883 |
| Attack JSON fields | type, target_device, start_time, duration | Example file |

## Project Structure
```text
src/
  simulator.py       Thing and flow simulator
  train_models.py    NSL-KDD Random Forest and PyTorch MLP
  phase3_ids.py      MQTT bridge and two simulator detectors
  dashboard.py       Streamlit views
tests/test_detectors.py
docs/
  phase2_attacks.example.json
  dashboard_overview.png
  dashboard_alerts.png
data/                 generated, ignored
models/               generated, ignored
reports/              metrics JSON
docker-compose.yml    Mosquitto service
requirements.txt
```

## Limitations & Next Steps
- All simulator telemetry, flow features, benign bursts, and attack labels are synthetic.
- The held-out simulator set is small, so its scores are illustrative.
- Detector B has high false alarms on spoofed data because subtle temperature drift overlaps with normal variation.
- Detector A uses flow features only, so it cannot reliably detect spoofing that leaves traffic unchanged.
- MQTT broker verification is **pending**: Compose is present, but the local Docker daemon was unavailable during verification.
- Next steps: verify the broker-backed run, expand scenarios, calibrate consistency thresholds.

## Acknowledgements
The NSL-KDD baseline uses the public defcom17/NSL_KDD mirror and the University of New Brunswick Canadian Institute for Cybersecurity description. The dataset paper is M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani, “A Detailed Analysis of the KDD CUP 99 Data Set,” 2009. Eclipse Ditto inspired the Thing JSON structure. This project also uses scikit-learn, PyTorch, pandas, Streamlit, paho-mqtt, Mosquitto, and pytest.
