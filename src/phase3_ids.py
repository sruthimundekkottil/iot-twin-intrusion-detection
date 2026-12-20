"""Train simulator-flow IDS models and sync held-out traffic through a twin."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit

from .simulator import AttackConfig, DigitalTwinSimulator


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FLOW_MODEL_PATH = MODEL_DIR / "phase3_flow_detector.pkl"
DATASET_PATH = DATA_DIR / "phase3_flow_dataset.csv"
GROUND_TRUTH_PATH = DATA_DIR / "phase3_ground_truth.csv"
ALERT_PATH = DATA_DIR / "phase3_alerts.csv"
METRICS_PATH = REPORT_DIR / "phase3_metrics.json"

SEED = 42
ATTACK_TYPES = ["dos_flood", "port_scan", "spoofed_sensor_data"]
FLOW_COLUMNS = ["packet_rate", "bytes", "distinct_ports", "connection_count"]
MQTT_TOPICS = {
    "physical": "twinguard/physical/{device_id}",
    "twin": "twinguard/twin/{device_id}",
    "alerts": "twinguard/alerts",
}


def make_attack_schedule(run_number: int) -> list[AttackConfig]:
    """Create three separated, labelled events for one synthetic run."""
    run_id = f"run-{run_number:02d}"
    schedules = [
        ("dos_flood", "gateway-1", 8 + run_number % 3, 6),
        ("port_scan", "sensor-3", 22 + run_number % 4, 5),
        ("spoofed_sensor_data", "sensor-2", 40 + run_number % 4, 7),
    ]
    return [
        AttackConfig.from_mapping(
            f"{run_id}-event-{index}",
            {
                "type": attack_type,
                "target_device": target,
                "start_time": start_time,
                "duration": duration,
            },
        )
        for index, (attack_type, target, start_time, duration) in enumerate(
            schedules, start=1
        )
    ]


def generate_synthetic_records(
    run_count: int = 12, steps: int = 60
) -> list[dict[str, Any]]:
    """Generate independent runs so split groups can hold out whole events."""
    records: list[dict[str, Any]] = []
    start_timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for run_number in range(run_count):
        run_id = f"run-{run_number:02d}"
        simulator = DigitalTwinSimulator(
            steps=steps,
            interval_seconds=1.0,
            seed=SEED + run_number,
            start_timestamp=start_timestamp,
            attacks=make_attack_schedule(run_number),
            run_id=run_id,
        )
        records.extend(simulator.records())
    return records


def record_to_row(record: dict[str, Any]) -> dict[str, Any]:
    label = record["label"]
    flow = record["flow"]
    attack_event_ids = label["attack_event_ids"]
    return {
        "timestamp": record["timestamp"],
        "run_id": label["run_id"],
        "device_id": label["device_id"],
        "event_group": attack_event_ids or f'{label["run_id"]}-normal',
        "is_attack": int(label["is_attack"]),
        "attack_type": label["attack_type"],
        "attack_event_ids": attack_event_ids,
        "benign_burst_ids": label["benign_burst_ids"],
        "temperature": record["thing"]["features"]["telemetry"]["properties"][
            "temperature"
        ],
        **{column: flow[column] for column in FLOW_COLUMNS},
    }


def rows_from_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [record_to_row(record) for record in records]


def split_by_event(
    rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Split by event group so no attack event has rows in both partitions."""
    groups = np.array([row["event_group"] for row in rows])
    labels = np.array([row["attack_type"] for row in rows])
    splitter = None
    train_indices = test_indices = None
    for offset in range(100):
        candidate = GroupShuffleSplit(
            n_splits=1, test_size=0.25, random_state=SEED + offset
        )
        candidate_train, candidate_test = next(
            candidate.split(np.zeros(len(rows)), labels, groups)
        )
        test_attack_types = {
            labels[index]
            for index in candidate_test
            if labels[index] in ATTACK_TYPES
        }
        if test_attack_types == set(ATTACK_TYPES):
            splitter = candidate
            train_indices, test_indices = candidate_train, candidate_test
            break
    if splitter is None or train_indices is None or test_indices is None:
        raise RuntimeError("Could not find a grouped split containing every attack type")

    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])
    if train_groups.intersection(test_groups):
        raise RuntimeError("Event groups leaked across the train/test split")
    split_info = {
        "method": "GroupShuffleSplit",
        "random_state": splitter.random_state,
        "train_groups": len(train_groups),
        "test_groups": len(test_groups),
        "train_rows": int(len(train_indices)),
        "test_rows": int(len(test_indices)),
        "held_out_attack_types": sorted(
            {
                labels[index]
                for index in test_indices
                if labels[index] in ATTACK_TYPES
            }
        ),
    }
    return train_indices, test_indices, split_info


def train_flow_detector(train_rows: list[dict[str, Any]]) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=120,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=1,
    )
    model.fit(
        [[row[column] for column in FLOW_COLUMNS] for row in train_rows],
        [row["attack_type"] for row in train_rows],
    )
    return model


class TwinConsistencyDetector:
    """EWMA state predictor with device-specific normal deviation bands."""

    def __init__(self, normal_rows: list[dict[str, Any]], alpha: float = 0.15) -> None:
        self.alpha = alpha
        self.expected: dict[str, dict[str, float]] = {}
        self.spread: dict[str, dict[str, float]] = {}
        for device_id in sorted({row["device_id"] for row in normal_rows}):
            device_rows = [
                row for row in normal_rows if row["device_id"] == device_id
            ]
            self.expected[device_id] = {}
            self.spread[device_id] = {}
            for column in ["temperature", *FLOW_COLUMNS]:
                values = np.array([float(row[column]) for row in device_rows])
                self.expected[device_id][column] = float(np.mean(values))
                self.spread[device_id][column] = max(float(np.std(values)), 0.05)

    def process(self, row: dict[str, Any]) -> tuple[str, dict[str, float]]:
        device_id = row["device_id"]
        if device_id not in self.expected:
            return "normal", {}
        expected = self.expected[device_id]
        spread = self.spread[device_id]
        scores = {
            column: abs(float(row[column]) - expected[column]) / spread[column]
            for column in ["temperature", *FLOW_COLUMNS]
        }
        temperature_alert = scores["temperature"] > 4.0
        port_alert = (
            scores["distinct_ports"] > 4.0 or float(row["distinct_ports"]) >= 8
        )
        traffic_alert = (
            scores["packet_rate"] > 5.0
            or scores["bytes"] > 5.0
            or scores["connection_count"] > 5.0
        )
        if temperature_alert:
            prediction = "spoofed_sensor_data"
        elif port_alert:
            prediction = "port_scan"
        elif traffic_alert:
            prediction = "dos_flood"
        else:
            prediction = "normal"

        # Do not let an alert move the expected state toward the observed attack.
        if prediction == "normal":
            for column in ["temperature", *FLOW_COLUMNS]:
                expected[column] = (
                    (1 - self.alpha) * expected[column]
                    + self.alpha * float(row[column])
                )
        return prediction, scores


class MessageProcessor:
    """Run both detectors for one physical message received by the twin."""

    def __init__(
        self,
        flow_model: RandomForestClassifier,
        consistency_detector: TwinConsistencyDetector,
    ) -> None:
        self.flow_model = flow_model
        self.consistency_detector = consistency_detector
        self.twin_state: dict[str, dict[str, Any]] = {}

    def process(self, payload: dict[str, Any]) -> dict[str, Any]:
        thing = payload["thing"]
        self.twin_state[thing["thingId"]] = thing
        properties = thing["features"]["telemetry"]["properties"]
        row = {
            "timestamp": payload["timestamp"],
            "run_id": payload["run_id"],
            "device_id": thing["thingId"],
            "temperature": properties["temperature"],
            **payload["flow"],
        }
        flow_prediction = self.flow_model.predict(
            [[row[column] for column in FLOW_COLUMNS]]
        )[0]
        consistency_prediction, scores = self.consistency_detector.process(row)
        return {
            "key": (row["run_id"], row["timestamp"], row["device_id"]),
            "flow_prediction": str(flow_prediction),
            "consistency_prediction": consistency_prediction,
            "consistency_scores": scores,
            "row": row,
        }


class LocalTwinBridge:
    """Use the same publish/subscribe message boundary without a broker."""

    def __init__(self, processor: MessageProcessor) -> None:
        self.processor = processor

    def process(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            self.processor.process(
                {
                    "timestamp": record["timestamp"],
                    "run_id": record["label"]["run_id"],
                    "thing": record["thing"],
                    "flow": record["flow"],
                }
            )
            for record in records
        ]


class MqttTwinBridge:
    """Publish physical messages and consume them through Mosquitto."""

    def __init__(
        self,
        processor: MessageProcessor,
        host: str,
        port: int,
        timeout_seconds: float = 10.0,
    ) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError as error:
            raise RuntimeError(
                "MQTT transport requires paho-mqtt; install requirements.txt"
            ) from error
        self.mqtt = mqtt
        self.processor = processor
        self.host = host
        self.port = port
        self.timeout_seconds = timeout_seconds
        self.results: dict[tuple[str, str, str], dict[str, Any]] = {}

        self.subscriber = mqtt.Client(client_id="twinguard-twin")
        self.subscriber.on_message = self._on_message
        self.publisher = mqtt.Client(client_id="twinguard-physical")

    def _on_message(self, _client: Any, _userdata: Any, message: Any) -> None:
        payload = json.loads(message.payload.decode("utf-8"))
        result = self.processor.process(payload)
        self.results[result["key"]] = result
        device_id = payload["thing"]["thingId"]
        self.subscriber.publish(
            f"twinguard/twin/{device_id}",
            json.dumps(
                {
                    "timestamp": payload["timestamp"],
                    "run_id": payload["run_id"],
                    "thing": payload["thing"],
                    "flow": payload["flow"],
                },
                separators=(",", ":"),
            ),
            qos=1,
        )
        for detector, prediction in (
            ("ml_flow", result["flow_prediction"]),
            ("twin_consistency", result["consistency_prediction"]),
        ):
            if prediction != "normal":
                self.subscriber.publish(
                    "twinguard/alerts",
                    json.dumps(
                        {
                            "timestamp": payload["timestamp"],
                            "device": device_id,
                            "attack_type": prediction,
                            "detector": detector,
                        },
                        separators=(",", ":"),
                    ),
                    qos=1,
                )

    def process(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.subscriber.connect(self.host, self.port, keepalive=30)
        self.subscriber.subscribe("twinguard/physical/#", qos=1)
        self.subscriber.loop_start()
        self.publisher.connect(self.host, self.port, keepalive=30)
        self.publisher.loop_start()
        try:
            for record in records:
                payload = {
                    "timestamp": record["timestamp"],
                    "run_id": record["label"]["run_id"],
                    "thing": record["thing"],
                    "flow": record["flow"],
                }
                device_id = record["label"]["device_id"]
                self.publisher.publish(
                    f"twinguard/physical/{device_id}",
                    json.dumps(payload, separators=(",", ":")),
                    qos=1,
                )
            deadline = time.monotonic() + self.timeout_seconds
            while len(self.results) < len(records) and time.monotonic() < deadline:
                time.sleep(0.01)
            if len(self.results) != len(records):
                raise TimeoutError(
                    f"MQTT bridge received {len(self.results)} of {len(records)} messages"
                )
        finally:
            self.publisher.loop_stop()
            self.publisher.disconnect()
            self.subscriber.loop_stop()
            self.subscriber.disconnect()
        return [
            self.results[
                (
                    record["label"]["run_id"],
                    record["timestamp"],
                    record["label"]["device_id"],
                )
            ]
            for record in records
        ]


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)


def calculate_metrics(
    rows: list[dict[str, Any]], predictions: list[str]
) -> dict[str, dict[str, float]]:
    truth = [row["attack_type"] for row in rows]
    return {
        attack_type: {
            "precision": float(
                precision_score(
                    [label == attack_type for label in truth],
                    [label == attack_type for label in predictions],
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    [label == attack_type for label in truth],
                    [label == attack_type for label in predictions],
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    [label == attack_type for label in truth],
                    [label == attack_type for label in predictions],
                    zero_division=0,
                )
            ),
        }
        for attack_type in ATTACK_TYPES
    }


def write_alerts(
    rows: list[dict[str, Any]],
    predictions_by_detector: dict[str, list[str]],
) -> list[dict[str, Any]]:
    alerts = []
    for index, row in enumerate(rows):
        for detector, predictions in predictions_by_detector.items():
            prediction = predictions[index]
            if prediction != "normal":
                alerts.append(
                    {
                        "timestamp": row["timestamp"],
                        "device": row["device_id"],
                        "attack_type": prediction,
                        "detector": detector,
                        "ground_truth_attack_type": row["attack_type"],
                        "run_id": row["run_id"],
                    }
                )
    return alerts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=12)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--transport", choices=["local", "mqtt"], default="local")
    parser.add_argument("--mqtt-host", default="localhost")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    records = generate_synthetic_records(run_count=args.runs, steps=args.steps)
    rows = rows_from_records(records)
    train_indices, test_indices, split_info = split_by_event(rows)
    train_rows = [rows[index] for index in train_indices]
    test_rows = [rows[index] for index in test_indices]
    train_records = [records[index] for index in train_indices]
    test_records = [records[index] for index in test_indices]

    flow_model = train_flow_detector(train_rows)
    normal_training_rows = [
        row for row in train_rows if row["attack_type"] == "normal"
    ]
    consistency_detector = TwinConsistencyDetector(normal_training_rows)
    processor = MessageProcessor(flow_model, consistency_detector)
    if args.transport == "mqtt":
        bridge = MqttTwinBridge(processor, args.mqtt_host, args.mqtt_port)
    else:
        bridge = LocalTwinBridge(processor)
    results = bridge.process(test_records)
    predictions_by_detector = {
        "ml_flow": [result["flow_prediction"] for result in results],
        "twin_consistency": [
            result["consistency_prediction"] for result in results
        ],
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    write_csv(
        DATASET_PATH,
        rows,
        [
            "timestamp",
            "run_id",
            "device_id",
            "event_group",
            "is_attack",
            "attack_type",
            "attack_event_ids",
            "benign_burst_ids",
            "temperature",
            *FLOW_COLUMNS,
        ],
    )
    write_csv(
        GROUND_TRUTH_PATH,
        test_rows,
        [
            "timestamp",
            "run_id",
            "device_id",
            "event_group",
            "is_attack",
            "attack_type",
            "attack_event_ids",
            "benign_burst_ids",
            "temperature",
            *FLOW_COLUMNS,
        ],
    )
    alerts = write_alerts(test_rows, predictions_by_detector)
    write_csv(
        ALERT_PATH,
        alerts,
        [
            "timestamp",
            "device",
            "attack_type",
            "detector",
            "ground_truth_attack_type",
            "run_id",
        ],
    )
    joblib.dump(
        {
            "model": flow_model,
            "feature_columns": FLOW_COLUMNS,
            "seed": SEED,
            "label_names": ["normal", *ATTACK_TYPES],
        },
        FLOW_MODEL_PATH,
    )

    metrics = {
        "synthetic_data": True,
        "seed": SEED,
        "transport": args.transport,
        "mqtt_topics": MQTT_TOPICS,
        "flow_features": FLOW_COLUMNS,
        "split": split_info,
        "detectors": {
            detector: calculate_metrics(test_rows, predictions)
            for detector, predictions in predictions_by_detector.items()
        },
        "outputs": {
            "ground_truth": str(GROUND_TRUTH_PATH.relative_to(ROOT)),
            "alerts": str(ALERT_PATH.relative_to(ROOT)),
            "flow_model": str(FLOW_MODEL_PATH.relative_to(ROOT)),
        },
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"Train rows: {len(train_rows)}; held-out rows: {len(test_rows)}")
    print(f"Event groups: train={split_info['train_groups']}, test={split_info['test_groups']}")
    for detector, detector_metrics in metrics["detectors"].items():
        print(f"\n{detector}")
        for attack_type, values in detector_metrics.items():
            print(
                f"  {attack_type}: precision={values['precision']:.4f}, "
                f"recall={values['recall']:.4f}, f1={values['f1']:.4f}"
            )
    print(f"\nAlerts written to: {ALERT_PATH}")
    print(f"Metrics written to: {METRICS_PATH}")


if __name__ == "__main__":
    main()
