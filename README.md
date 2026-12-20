# Digital Twin Based Intrusion Detection System (DTbIDS)

A simulated IoT network and digital twin for exploring machine learning based
intrusion detection.

## Project status

Scaffold created. Implementation is planned in phases:

1. Train and evaluate baseline ML detectors.
2. Simulate five sensors and one gateway, including labeled attack events.
3. Stream telemetry and traffic features through the twin and IDS.
4. Show device states and alerts in a dashboard, then package the stack.

## Planned architecture

The simulator will generate device telemetry and network flow features. The twin
will maintain expected device state, while ML and twin consistency checks look
for suspicious behavior. A dashboard will present device state and alerts.

## Repository structure

- src/ — application and detector code
- data/ — raw and processed datasets
- notebooks/ — exploratory analysis
- models/ — trained model artifacts
- tests/ — automated checks
- docker/ — container configuration
- docs/ — project documentation
- reports/ — reproducible evaluation outputs

## Setup

Use Python 3.11. Create and activate a virtual environment, then install the
dependencies:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Running the project

### Phase 1: ML baseline

The NSL-KDD files live locally in data/raw/ and are excluded from Git. The
original UNB/CIC page is https://www.unb.ca/cic/datasets/nsl.html; it currently
states that the dataset is no longer available there. The files were obtained
from the public mirror https://github.com/defcom17/NSL_KDD.

The script trains on KDDTrain+.txt, makes a fixed-seed validation split from
that training file for model selection, then refits both models on all of
KDDTrain+.txt. Final metrics use the separate official KDDTest+.txt split.
Labels are binary: normal is 0 and any attack is 1. Precision, recall, F1, and
the confusion matrix are reported for the attack class.

Attack recall is the share of attacks that the detector catches. Low recall
means more missed attacks (false negatives), so security teams watch it
alongside precision. The saved model is selected by validation F1; the
official test split is kept for final evaluation and does not select the model.

Activate the project environment and run:

    .\.venv\Scripts\python.exe -m src.train_models

The metrics are written to reports/phase1_metrics.json. The best model,
selected by validation F1, is saved locally as models/best_model.pkl; both
data/ and models/ are excluded from Git except for their .gitkeep placeholders.

### Phase 2: digital-twin simulator

The simulator creates five sensors and one gateway. Every telemetry record uses
a Ditto-style Thing shape with thingId, attributes, and a telemetry feature
containing temperature and packet_rate properties. The device status is online
during normal operation and under_attack for visible network attacks; a
spoofed sensor can remain online because its reported data is being altered.

Edit docs/phase2_attacks.example.json to configure an attack's type,
target_device, start_time (simulation seconds), and duration (seconds).
Supported types are dos_flood, port_scan, and spoofed_sensor_data. Run:

    .\.venv\Scripts\python.exe -m src.simulator

The default run writes Thing telemetry to
data/processed/telemetry.jsonl and one ground-truth label row per
device/timestep to data/processed/ground_truth.csv. Both files are generated
data and remain excluded by the data/ Git ignore rule.

The simulator also emits flow features: packet_rate, bytes, distinct_ports, and
connection_count. All features include seeded random jitter. The default
scenario includes legitimate firmware-update and gateway-maintenance bursts;
these are labelled normal. Spoofed temperature values drift or jump subtly
within a plausible range. All simulator data is synthetic and is intended for
learning, not production traffic modelling.

### Phase 3: sync and detection

Phase 3 keeps the NSL-KDD model as a separate baseline. A new scikit-learn
Random Forest is trained on simulator-generated flow features. Runs are split
with GroupShuffleSplit using event groups, so no complete attack event appears
in both training and evaluation. The twin-consistency detector learns normal
per-device EWMA state and deviation bands from normal training rows.

Start Mosquitto with Docker:

    docker compose up -d mosquitto

Run the reproducible local evaluation:

    .\.venv\Scripts\python.exe -m src.phase3_ids

To exercise the broker transport, use:

    .\.venv\Scripts\python.exe -m src.phase3_ids --transport mqtt

Physical messages use twinguard/physical/{device_id}; synchronized Thing
messages use twinguard/twin/{device_id}; alerts use twinguard/alerts. The
evaluation writes the held-out ground truth to
data/processed/phase3_ground_truth.csv, alerts to
data/processed/phase3_alerts.csv, and per-attack metrics to
reports/phase3_metrics.json. These generated datasets and model artifacts are
excluded from Git.

### Phase 4: dashboard and tests

Install the dependencies, generate the simulator data, and run the evaluation:

    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m src.simulator
    .\.venv\Scripts\python.exe -m src.phase3_ids

Start the dashboard from the project root:

    .\.venv\Scripts\python.exe -m streamlit run src/dashboard.py

Run the detector tests:

    .\.venv\Scripts\python.exe -m pytest -q

The dashboard shows the latest state for all six devices, the alert feed, a
labelled attack timeline, and the per-detector precision/recall/F1 table.

### Architecture

```mermaid
flowchart LR
    P[Physical IoT simulator] -->|JSON + flow features| M[(Mosquitto MQTT)]
    M -->|twinguard/physical/device| T[Digital twin state]
    T --> A[Detector A: flow Random Forest]
    T --> B[Detector B: EWMA consistency]
    A -->|twinguard/alerts| L[Alert log]
    B -->|twinguard/alerts| L
    T -->|twinguard/twin/device| D[Streamlit dashboard]
    L --> D
    G[Ground-truth CSV] --> D
```

### Phase 3 held-out results

The following results come from eight held-out attack events (47 labelled
records) split by whole event groups:

| Attack type | Events | Records | ML precision | ML recall | ML F1 | Twin precision | Twin recall | Twin F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DoS flood | 5 | 30 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Port scan | 2 | 10 | 1.000 | 1.000 | 1.000 | 0.833 | 1.000 | 0.909 |
| Spoofed sensor data | 1 | 7 | 0.000 | 0.000 | 0.000 | 0.150 | 0.429 | 0.222 |

### Limitations

- The telemetry, flow features, benign bursts, and attack labels are synthetic.
- The held-out evaluation set is small, so these scores are illustrative rather
  than evidence of production performance.
- Detector B can raise false alarms during benign traffic bursts, especially
  when a burst differs from a device's learned normal band.
- Detector A uses flow features only and cannot reliably see spoofing that leaves
  network traffic unchanged.

### Dataset citation

M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani, “A Detailed Analysis of the
KDD CUP 99 Data Set,” 2009. See the NSL-KDD source page for the full reference
and reuse terms.

