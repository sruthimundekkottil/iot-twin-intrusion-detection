"""Small digital-twin simulator for five sensors and one gateway."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ATTACK_CONFIG = ROOT / "docs" / "phase2_attacks.example.json"
DEFAULT_TELEMETRY_OUTPUT = ROOT / "data" / "processed" / "telemetry.jsonl"
DEFAULT_LABEL_OUTPUT = ROOT / "data" / "processed" / "ground_truth.csv"

SENSOR_IDS = [f"sensor-{number}" for number in range(1, 6)]
GATEWAY_ID = "gateway-1"
DEVICE_IDS = SENSOR_IDS + [GATEWAY_ID]
DEVICE_TYPES = {device_id: "sensor" for device_id in SENSOR_IDS}
DEVICE_TYPES[GATEWAY_ID] = "gateway"
BASE_TEMPERATURES = {
    device_id: 20.0 + number for number, device_id in enumerate(SENSOR_IDS, start=1)
}
BASE_TEMPERATURES[GATEWAY_ID] = 24.0
BASE_PACKET_RATES = {device_id: 1.0 for device_id in SENSOR_IDS}
BASE_PACKET_RATES[GATEWAY_ID] = 5.0
ALLOWED_ATTACK_TYPES = {"dos_flood", "port_scan", "spoofed_sensor_data"}


@dataclass(frozen=True)
class AttackConfig:
    """One attack window in simulation seconds."""

    attack_type: str
    target_device: str
    start_time: float
    duration: float
    event_id: str

    @classmethod
    def from_mapping(cls, event_id: str, values: dict[str, Any]) -> "AttackConfig":
        required = {"type", "target_device", "start_time", "duration"}
        missing = required.difference(values)
        if missing:
            raise ValueError(
                f"{event_id} is missing required fields: {', '.join(sorted(missing))}"
            )

        attack = cls(
            attack_type=str(values["type"]),
            target_device=str(values["target_device"]),
            start_time=float(values["start_time"]),
            duration=float(values["duration"]),
            event_id=event_id,
        )
        if attack.attack_type not in ALLOWED_ATTACK_TYPES:
            allowed = ", ".join(sorted(ALLOWED_ATTACK_TYPES))
            raise ValueError(
                f"{event_id} has unsupported type {attack.attack_type!r}; "
                f"choose one of: {allowed}"
            )
        if attack.target_device not in DEVICE_IDS:
            raise ValueError(
                f"{event_id} targets {attack.target_device!r}; "
                f"choose one of: {', '.join(DEVICE_IDS)}"
            )
        if attack.start_time < 0:
            raise ValueError(f"{event_id} start_time must be non-negative")
        if attack.duration <= 0:
            raise ValueError(f"{event_id} duration must be greater than zero")
        return attack

    def is_active(self, elapsed_seconds: float) -> bool:
        return self.start_time <= elapsed_seconds < self.start_time + self.duration


def load_attack_config(path: Path) -> list[AttackConfig]:
    """Load an array of attack objects, or an object containing an attacks array."""
    configuration = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(configuration, dict):
        configuration = configuration.get("attacks")
    if not isinstance(configuration, list):
        raise ValueError(
            "Attack config must be a JSON array or an object with an attacks array"
        )
    return [
        AttackConfig.from_mapping(f"attack-{index}", values)
        for index, values in enumerate(configuration, start=1)
    ]


def make_thing(
    device_id: str,
    timestamp: str,
    temperature: float,
    packet_rate: float,
    status: str,
) -> dict[str, Any]:
    """Return the device state in a Ditto-style Thing JSON shape."""
    return {
        "thingId": device_id,
        "attributes": {
            "device_type": DEVICE_TYPES[device_id],
            "status": status,
            "last_updated": timestamp,
        },
        "features": {
            "telemetry": {
                "properties": {
                    "temperature": round(temperature, 2),
                    "packet_rate": round(packet_rate, 2),
                }
            }
        },
    }


class DigitalTwinSimulator:
    """Generate normal states and apply configured attack windows."""

    def __init__(
        self,
        steps: int,
        interval_seconds: float,
        seed: int,
        start_timestamp: datetime,
        attacks: list[AttackConfig],
    ) -> None:
        if steps <= 0:
            raise ValueError("steps must be greater than zero")
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than zero")
        self.steps = steps
        self.interval_seconds = interval_seconds
        self.rng = random.Random(seed)
        self.start_timestamp = start_timestamp
        self.attacks = attacks
        self.temperatures = {
            device_id: base + self.rng.uniform(-0.5, 0.5)
            for device_id, base in BASE_TEMPERATURES.items()
        }

    def active_attacks(
        self, device_id: str, elapsed_seconds: float
    ) -> list[AttackConfig]:
        return [
            attack
            for attack in self.attacks
            if attack.target_device == device_id
            and attack.is_active(elapsed_seconds)
        ]

    def state_for_device(
        self, device_id: str, elapsed_seconds: float
    ) -> tuple[dict[str, Any], list[AttackConfig]]:
        self.temperatures[device_id] += self.rng.uniform(-0.15, 0.15)
        temperature = self.temperatures[device_id]
        packet_rate = max(
            0.1,
            BASE_PACKET_RATES[device_id] + self.rng.uniform(-0.1, 0.1),
        )
        active = self.active_attacks(device_id, elapsed_seconds)

        for attack in active:
            if attack.attack_type == "dos_flood":
                packet_rate *= 25
            elif attack.attack_type == "port_scan":
                packet_rate *= 8
            elif attack.attack_type == "spoofed_sensor_data":
                temperature += 35 + self.rng.uniform(-2, 2)

        status = "under_attack" if active else "online"
        timestamp = (
            self.start_timestamp + timedelta(seconds=elapsed_seconds)
        ).isoformat()
        thing = make_thing(
            device_id=device_id,
            timestamp=timestamp,
            temperature=temperature,
            packet_rate=packet_rate,
            status=status,
        )
        return thing, active

    def records(self) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
        """Return timestamp, Thing JSON, and its ground-truth label for each record."""
        output = []
        for step in range(self.steps):
            elapsed_seconds = step * self.interval_seconds
            timestamp = (
                self.start_timestamp + timedelta(seconds=elapsed_seconds)
            ).isoformat()
            for device_id in DEVICE_IDS:
                thing, active = self.state_for_device(device_id, elapsed_seconds)
                labels = "|".join(attack.attack_type for attack in active) or "normal"
                event_ids = "|".join(attack.event_id for attack in active)
                label = {
                    "timestamp": timestamp,
                    "elapsed_seconds": round(elapsed_seconds, 3),
                    "device_id": device_id,
                    "thing_id": thing["thingId"],
                    "is_attack": int(bool(active)),
                    "attack_type": labels,
                    "attack_event_ids": event_ids,
                }
                output.append((timestamp, thing, label))
        return output


def write_outputs(
    records: list[tuple[str, dict[str, Any], dict[str, Any]]],
    telemetry_path: Path,
    label_path: Path,
) -> None:
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with telemetry_path.open("w", encoding="utf-8") as telemetry_file:
        for timestamp, thing, _ in records:
            telemetry_file.write(
                json.dumps(
                    {"timestamp": timestamp, "thing": thing},
                    separators=(",", ":"),
                )
                + "\n"
            )

    label_fields = [
        "timestamp",
        "elapsed_seconds",
        "device_id",
        "thing_id",
        "is_attack",
        "attack_type",
        "attack_event_ids",
    ]
    with label_path.open("w", newline="", encoding="utf-8") as label_file:
        writer = csv.DictWriter(label_file, fieldnames=label_fields)
        writer.writeheader()
        writer.writerows(label for _, _, label in records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--interval-seconds", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--start-timestamp",
        default="2026-01-01T00:00:00+00:00",
        help="ISO-8601 timestamp used for the first telemetry record",
    )
    parser.add_argument("--attacks-config", type=Path, default=DEFAULT_ATTACK_CONFIG)
    parser.add_argument(
        "--telemetry-output", type=Path, default=DEFAULT_TELEMETRY_OUTPUT
    )
    parser.add_argument(
        "--ground-truth-output", type=Path, default=DEFAULT_LABEL_OUTPUT
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_timestamp = datetime.fromisoformat(args.start_timestamp)
    if start_timestamp.tzinfo is None:
        start_timestamp = start_timestamp.replace(tzinfo=timezone.utc)
    attacks = load_attack_config(args.attacks_config)
    simulator = DigitalTwinSimulator(
        steps=args.steps,
        interval_seconds=args.interval_seconds,
        seed=args.seed,
        start_timestamp=start_timestamp,
        attacks=attacks,
    )
    records = simulator.records()
    write_outputs(records, args.telemetry_output, args.ground_truth_output)
    attack_rows = sum(label["is_attack"] for _, _, label in records)
    print(f"Devices: {', '.join(DEVICE_IDS)}")
    print(f"Telemetry records: {len(records)}")
    print(f"Attack-labeled records: {attack_rows}")
    print(f"Attack events configured: {len(attacks)}")
    print(f"Telemetry written to: {args.telemetry_output}")
    print(f"Ground truth written to: {args.ground_truth_output}")


if __name__ == "__main__":
    main()
