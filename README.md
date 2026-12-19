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

## Setup

Use Python 3.11. Create and activate a virtual environment, then install the
dependencies:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt

## Running the project

Run instructions will be added as the simulator, detectors, and dashboard are
implemented.

## Limitations

This project is intended for learning with simulated data and a simulated
network. Its detections are not validated for deployment on real IoT systems.
