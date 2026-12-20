"""Train and compare reproducible NSL-KDD intrusion detection baselines."""

from __future__ import annotations

import hashlib
import json
import platform
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SEED = 42
VALIDATION_SIZE = 0.2
MLP_MAX_EPOCHS = 12
MLP_BATCH_SIZE = 512

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
TRAIN_PATH = RAW_DIR / "KDDTrain+.txt"
TEST_PATH = RAW_DIR / "KDDTest+.txt"
MODEL_PATH = MODEL_DIR / "best_model.pkl"
REPORT_PATH = REPORT_DIR / "phase1_metrics.json"

# NSL-KDD text rows contain 41 connection features, the attack label, and a
# difficulty score. The score is metadata, so it is deliberately not a feature.
FEATURE_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
NUMERIC_COLUMNS = [
    column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS
]
DATA_COLUMNS = FEATURE_COLUMNS + ["label", "difficulty"]


class SmallMLP(nn.Module):
    """A small feed-forward classifier for the encoded connection features."""

    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def seed_everything() -> None:
    """Set random seeds and deterministic CPU execution for this run."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def load_split(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Read an NSL-KDD text split and map normal/attack labels to 0/1."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path.name}. Download both NSL-KDD split files into {RAW_DIR}."
        )

    frame = pd.read_csv(path, header=None, names=DATA_COLUMNS)
    labels = frame["label"].astype(str).str.strip().str.rstrip(".").str.lower()
    targets = labels.ne("normal").astype(np.int64).to_numpy()
    features = frame[FEATURE_COLUMNS].copy()
    return features, targets


def build_preprocessor() -> ColumnTransformer:
    """Scale numeric fields and one-hot encode categorical fields."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_COLUMNS),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )


def to_dense_float32(features: object) -> np.ndarray:
    """Convert the encoder's output to the dense float format expected by Torch."""
    if hasattr(features, "toarray"):
        features = features.toarray()
    return np.asarray(features, dtype=np.float32)


def build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=1,
    )


def predict_mlp(model: SmallMLP, features: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(features))
        return logits.argmax(dim=1).cpu().numpy()


def train_mlp(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    epochs: int,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[SmallMLP, int, float | None]:
    """Train the MLP and keep its best validation-F1 checkpoint when supplied."""
    torch.manual_seed(SEED)
    model = SmallMLP(input_size=train_features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()

    dataset = TensorDataset(
        torch.from_numpy(train_features),
        torch.from_numpy(train_targets.astype(np.int64, copy=True)),
    )
    generator = torch.Generator().manual_seed(SEED)
    batches = DataLoader(
        dataset,
        batch_size=MLP_BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )

    best_epoch = epochs
    best_validation_f1: float | None = None
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_features, batch_targets in batches:
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = loss_function(logits, batch_targets)
            loss.backward()
            optimizer.step()

        if validation is not None:
            validation_features, validation_targets = validation
            predictions = predict_mlp(model, validation_features)
            score = float(f1_score(validation_targets, predictions, zero_division=0))
            if best_validation_f1 is None or score > best_validation_f1:
                best_validation_f1 = score
                best_epoch = epoch
                best_state = {
                    name: tensor.detach().clone()
                    for name, tensor in model.state_dict().items()
                }

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, best_validation_f1


def calculate_metrics(
    targets: np.ndarray, predictions: np.ndarray
) -> dict[str, object]:
    """Return attack-class scores and a normal/attack confusion matrix."""
    matrix = confusion_matrix(targets, predictions, labels=[0, 1])
    return {
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as data_file:
        for chunk in iter(lambda: data_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def print_metrics(split_name: str, results: dict[str, dict[str, object]]) -> None:
    print(f"\n{split_name} metrics (positive class: attack)")
    for model_name, metrics in results.items():
        print(
            f"{model_name}: precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, f1={metrics['f1']:.4f}"
        )
        print("  confusion matrix [[TN, FP], [FN, TP]]:")
        print(f"  {metrics['confusion_matrix']}")


def main() -> None:
    seed_everything()
    train_features, train_targets = load_split(TRAIN_PATH)
    test_features, test_targets = load_split(TEST_PATH)

    (
        inner_train_features,
        validation_features,
        inner_train_targets,
        validation_targets,
    ) = train_test_split(
        train_features,
        train_targets,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=train_targets,
    )

    validation_preprocessor = build_preprocessor()
    inner_train_encoded = validation_preprocessor.fit_transform(inner_train_features)
    validation_encoded = validation_preprocessor.transform(validation_features)

    validation_forest = build_random_forest()
    validation_forest.fit(inner_train_encoded, inner_train_targets)
    forest_validation_metrics = calculate_metrics(
        validation_targets, validation_forest.predict(validation_encoded)
    )

    inner_train_dense = to_dense_float32(inner_train_encoded)
    validation_dense = to_dense_float32(validation_encoded)
    validation_mlp, best_mlp_epoch, _ = train_mlp(
        inner_train_dense,
        inner_train_targets,
        epochs=MLP_MAX_EPOCHS,
        validation=(validation_dense, validation_targets),
    )
    mlp_validation_metrics = calculate_metrics(
        validation_targets, predict_mlp(validation_mlp, validation_dense)
    )

    validation_results = {
        "Random Forest": forest_validation_metrics,
        "PyTorch MLP": mlp_validation_metrics,
    }
    best_model_name = max(
        validation_results,
        key=lambda name: validation_results[name]["f1"],
    )

    # Refit the preprocessing and both models on all training rows. KDDTest+
    # remains untouched until the final metrics are calculated below.
    final_preprocessor = build_preprocessor()
    full_train_encoded = final_preprocessor.fit_transform(train_features)
    official_test_encoded = final_preprocessor.transform(test_features)

    final_forest = build_random_forest()
    final_forest.fit(full_train_encoded, train_targets)
    forest_test_metrics = calculate_metrics(
        test_targets, final_forest.predict(official_test_encoded)
    )

    full_train_dense = to_dense_float32(full_train_encoded)
    official_test_dense = to_dense_float32(official_test_encoded)
    final_mlp, _, _ = train_mlp(
        full_train_dense,
        train_targets,
        epochs=best_mlp_epoch,
    )
    mlp_test_metrics = calculate_metrics(
        test_targets, predict_mlp(final_mlp, official_test_dense)
    )

    official_test_results = {
        "Random Forest": forest_test_metrics,
        "PyTorch MLP": mlp_test_metrics,
    }
    selected_model = (
        final_forest if best_model_name == "Random Forest" else final_mlp
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_name": best_model_name,
            "seed": SEED,
            "feature_columns": FEATURE_COLUMNS,
            "preprocessor": final_preprocessor,
            "model": selected_model,
        },
        MODEL_PATH,
    )

    report = {
        "dataset": "NSL-KDD",
        "data_source": "https://github.com/defcom17/NSL_KDD",
        "seed": SEED,
        "label_mapping": {"normal": 0, "attack": 1},
        "positive_class": "attack",
        "confusion_matrix_order": "[[TN, FP], [FN, TP]]",
        "training_rows": int(len(train_targets)),
        "validation_rows": int(len(validation_targets)),
        "official_test_rows": int(len(test_targets)),
        "validation_split": {
            "fraction": VALIDATION_SIZE,
            "random_state": SEED,
            "stratified": True,
        },
        "selection_rule": "Highest validation F1; ties follow the listed model order.",
        "mlp_epochs_selected_on_validation": best_mlp_epoch,
        "validation_metrics": validation_results,
        "official_kddtest_plus_metrics": official_test_results,
        "best_model": {
            "name": best_model_name,
            "saved_to": str(MODEL_PATH.relative_to(ROOT)),
        },
        "source_file_sha256": {
            TRAIN_PATH.name: sha256(TRAIN_PATH),
            TEST_PATH.name: sha256(TEST_PATH),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "torch": torch.__version__,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Rows: train={len(train_targets)}, validation={len(validation_targets)}, "
          f"official KDDTest+={len(test_targets)}")
    print_metrics("Validation (model selection)", validation_results)
    print_metrics("Official KDDTest+ (final evaluation)", official_test_results)
    print(f"\nSelected by validation F1: {best_model_name}")
    print(f"Saved model: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Saved metrics: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
