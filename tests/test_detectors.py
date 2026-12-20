"""Small deterministic tests for the Phase 3 detectors."""

from src.phase3_ids import TwinConsistencyDetector, train_flow_detector


def _flow_row(
    attack_type: str,
    packet_rate: float,
    bytes_count: float,
    distinct_ports: float,
    connection_count: float,
) -> dict[str, float | str]:
    return {
        "attack_type": attack_type,
        "packet_rate": packet_rate,
        "bytes": bytes_count,
        "distinct_ports": distinct_ports,
        "connection_count": connection_count,
    }


def _normal_twin_row(
    device_id: str, temperature: float = 22.0
) -> dict[str, float | str]:
    return {
        "device_id": device_id,
        "temperature": temperature,
        "packet_rate": 1.0,
        "bytes": 220.0,
        "distinct_ports": 1.0,
        "connection_count": 1.0,
    }


def test_flow_detector_identifies_dos_from_flow_features() -> None:
    rows = []
    for _ in range(12):
        rows.extend(
            [
                _flow_row("normal", 1.0, 220.0, 1.0, 1.0),
                _flow_row("dos_flood", 22.0, 5000.0, 1.0, 20.0),
                _flow_row("port_scan", 5.0, 1100.0, 20.0, 15.0),
                _flow_row("spoofed_sensor_data", 1.0, 220.0, 1.0, 1.0),
            ]
        )
    model = train_flow_detector(rows)
    prediction = model.predict([[22.0, 5000.0, 1.0, 20.0]])[0]
    assert prediction == "dos_flood"


def test_twin_detector_flags_traffic_spike_as_dos() -> None:
    normal_rows = [
        _normal_twin_row("gateway-1", 24.0),
        _normal_twin_row("gateway-1", 24.1),
        _normal_twin_row("sensor-2", 22.0),
        _normal_twin_row("sensor-2", 22.1),
    ]
    detector = TwinConsistencyDetector(normal_rows)
    prediction, _ = detector.process(
        {
            "device_id": "gateway-1",
            "temperature": 24.0,
            "packet_rate": 24.0,
            "bytes": 6000.0,
            "distinct_ports": 1.0,
            "connection_count": 22.0,
        }
    )
    assert prediction == "dos_flood"


def test_twin_detector_flags_plausible_temperature_drift() -> None:
    normal_rows = [
        _normal_twin_row("sensor-2", 22.0),
        _normal_twin_row("sensor-2", 22.1),
        _normal_twin_row("sensor-2", 21.9),
    ]
    detector = TwinConsistencyDetector(normal_rows)
    prediction, _ = detector.process(
        {
            "device_id": "sensor-2",
            "temperature": 24.0,
            "packet_rate": 1.0,
            "bytes": 220.0,
            "distinct_ports": 1.0,
            "connection_count": 1.0,
        }
    )
    assert prediction == "spoofed_sensor_data"
