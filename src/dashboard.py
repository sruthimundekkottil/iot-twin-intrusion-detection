"""Streamlit dashboard for the TwinGuard simulator and detector outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
TELEMETRY_PATH = ROOT / "data" / "processed" / "telemetry.jsonl"
GROUND_TRUTH_PATH = ROOT / "data" / "processed" / "phase3_ground_truth.csv"
ALERT_PATH = ROOT / "data" / "processed" / "phase3_alerts.csv"
METRICS_PATH = ROOT / "reports" / "phase3_metrics.json"


@st.cache_data(ttl=5)
def load_telemetry(path: str) -> pd.DataFrame:
    telemetry_path = Path(path)
    if not telemetry_path.exists():
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for line in telemetry_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        properties = record["thing"]["features"]["telemetry"]["properties"]
        rows.append(
            {
                "timestamp": record["timestamp"],
                "device_id": record["thing"]["thingId"],
                "device_type": record["thing"]["attributes"]["device_type"],
                "status": record["thing"]["attributes"]["status"],
                "temperature": properties["temperature"],
                "packet_rate": properties["packet_rate"],
                **record.get("flow", {}),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(ttl=5)
def load_csv(path: str) -> pd.DataFrame:
    csv_path = Path(path)
    return pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()


@st.cache_data(ttl=5)
def load_metrics(path: str) -> dict[str, Any]:
    metrics_path = Path(path)
    if not metrics_path.exists():
        return {}
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def render_device_states(telemetry: pd.DataFrame) -> None:
    st.subheader("Latest device states")
    if telemetry.empty:
        st.info("No telemetry found. Run the simulator first.")
        return
    telemetry = telemetry.copy()
    telemetry["timestamp"] = pd.to_datetime(telemetry["timestamp"])
    latest = (
        telemetry.sort_values("timestamp")
        .groupby("device_id", as_index=False)
        .tail(1)
        .sort_values("device_id")
    )
    columns = st.columns(3)
    for index, row in latest.reset_index(drop=True).iterrows():
        with columns[index % len(columns)]:
            st.metric(
                row["device_id"],
                f"{row['temperature']:.2f} °C",
                f"{row['packet_rate']:.2f} packets/s",
            )
            st.caption(f"{row['device_type']} · {row['status']}")

    state_columns = [
        column
        for column in [
            "device_id",
            "device_type",
            "status",
            "temperature",
            "packet_rate",
            "bytes",
            "distinct_ports",
            "connection_count",
            "timestamp",
        ]
        if column in latest.columns
    ]
    st.dataframe(latest[state_columns], use_container_width=True, hide_index=True)


def render_alert_feed(alerts: pd.DataFrame) -> None:
    st.subheader("Alert feed")
    if alerts.empty:
        st.info("No detector alerts found.")
        return
    ordered = alerts.sort_values("timestamp", ascending=False)
    st.dataframe(ordered, use_container_width=True, hide_index=True)


def render_attack_timeline(ground_truth: pd.DataFrame, alerts: pd.DataFrame) -> None:
    st.subheader("Attack timeline")
    if ground_truth.empty:
        st.info("No ground-truth CSV found. Run Phase 3 first.")
        return

    attack_rows = ground_truth[ground_truth["is_attack"].astype(int) == 1].copy()
    if attack_rows.empty:
        st.info("The ground-truth file contains no attack events.")
        return
    event_columns = ["run_id", "event_group", "device_id", "attack_type"]
    events = (
        attack_rows.groupby(event_columns, as_index=False)
        .agg(
            start_time=("timestamp", "min"),
            end_time=("timestamp", "max"),
            labelled_records=("timestamp", "count"),
        )
        .sort_values("start_time")
    )
    st.dataframe(events, use_container_width=True, hide_index=True)
    counts = (
        events.groupby("attack_type")
        .size()
        .rename("held_out_event_count")
        .to_frame()
    )
    st.bar_chart(counts)

    if not alerts.empty:
        alert_counts = alerts.groupby(["detector", "attack_type"]).size()
        st.caption("Alert counts by detector and predicted attack type")
        st.dataframe(
            alert_counts.rename("alert_count").reset_index(),
            use_container_width=True,
            hide_index=True,
        )


def render_metrics(metrics: dict[str, Any]) -> None:
    st.subheader("Per-detector metrics")
    if not metrics:
        st.info("No metrics report found. Run Phase 3 first.")
        return
    rows = []
    for detector, detector_metrics in metrics.get("detectors", {}).items():
        for attack_type, values in detector_metrics.items():
            rows.append(
                {
                    "detector": detector,
                    "attack_type": attack_type,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1": values["f1"],
                }
            )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    split = metrics.get("split", {})
    st.caption(
        f"Held-out rows: {split.get('test_rows', 'unknown')} · "
        f"Held-out event groups: {split.get('test_groups', 'unknown')} · "
        f"Data synthetic: {metrics.get('synthetic_data', 'unknown')}"
    )


def main() -> None:
    st.set_page_config(page_title="TwinGuard IDS", page_icon="🛡️", layout="wide")
    st.title("TwinGuard Digital Twin IDS")
    st.caption("Synthetic IoT telemetry, flow detection, and twin consistency monitoring")
    if st.sidebar.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()
    st.sidebar.info(
        "Generated data is synthetic. Start with python -m src.simulator, "
        "then run Phase 3."
    )

    telemetry = load_telemetry(str(TELEMETRY_PATH))
    ground_truth = load_csv(str(GROUND_TRUTH_PATH))
    alerts = load_csv(str(ALERT_PATH))
    metrics = load_metrics(str(METRICS_PATH))

    render_device_states(telemetry)
    left, right = st.columns(2)
    with left:
        render_alert_feed(alerts)
    with right:
        render_metrics(metrics)
    render_attack_timeline(ground_truth, alerts)


if __name__ == "__main__":
    main()
