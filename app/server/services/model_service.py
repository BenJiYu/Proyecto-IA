"""Model loading and inference services."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


class ModelService:
    """Load model artifacts once and execute controlled inference."""

    def __init__(
        self,
        server_dir: Path,
        model_config: dict[str, Any],
        runtime_config: dict[str, Any],
    ) -> None:
        self.server_dir = server_dir
        self.model_config = model_config
        self.runtime_config = runtime_config
        self.artifacts: dict[str, Any] = {}
        self.statuses: dict[str, str] = {}

    def load_all(self) -> None:
        """Load configured artifacts once."""
        try:
            import joblib  # type: ignore
        except ModuleNotFoundError:
            for key in self.model_config.get("models", {}):
                self.statuses[key] = "dependency_unavailable: joblib"
            return

        for key, model_entry in self.model_config.get("models", {}).items():
            if not model_entry.get("enabled", True):
                self.statuses[key] = "disabled"
                continue
            path = self.server_dir / model_entry["path"]
            if not path.exists():
                self.statuses[key] = "artifact_not_found"
                continue
            try:
                self.artifacts[key] = joblib.load(path)
                self.statuses[key] = "loaded"
            except Exception as exc:  # noqa: BLE001 - controlled fallback for local artifacts.
                self.statuses[key] = f"load_error: {type(exc).__name__}"

    def model_status(self, key: str) -> str:
        """Return model loading status."""
        return self.statuses.get(key, "not_loaded")

    def predict_operational_state(self, record_by_variable: dict[str, float]) -> dict[str, Any]:
        """Infer turbine operational state."""
        cfg = self.runtime_config["models"]["operational_state"]
        features = cfg["features"]
        missing = [feature for feature in features if feature not in record_by_variable]
        if missing:
            return {
                "predicted_operational_state": "unknown",
                "model_status": "validation_failed",
                "missing_features": missing,
            }

        model = self._estimator_artifact("operational_state")
        if model is None:
            return {
                "predicted_operational_state": "unknown",
                "model_status": self.model_status("operational_state"),
                "missing_features": [],
            }

        try:
            frame = self._one_row_frame(record_by_variable, features)
            prediction = str(model.predict(frame)[0])
            result: dict[str, Any] = {
                "predicted_operational_state": prediction,
                "model_status": "ok",
                "missing_features": [],
            }
            if cfg["probability_output"]["use_predict_proba_if_available"] and hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(frame)[0]
                classes = self._model_classes(model)
                if classes:
                    proba_map = {
                        f"{cfg['probability_output']['per_class_prefix']}{class_name}": float(probability)
                        for class_name, probability in zip(classes, probabilities)
                    }
                    result.update(proba_map)
                    result[cfg["probability_output"]["confidence_field"]] = max(proba_map.values())
            return result
        except Exception as exc:  # noqa: BLE001
            return {
                "predicted_operational_state": "unknown",
                "model_status": f"inference_error: {type(exc).__name__}",
                "missing_features": [],
            }

    def predict_power(
        self,
        record_by_variable: dict[str, float],
        predicted_operational_state: str,
    ) -> dict[str, Any]:
        """Estimate expected active power for running states."""
        cfg = self.runtime_config["models"]["power_regression"]
        if predicted_operational_state not in cfg["allowed_operational_states"]:
            return {
                "expected_gen_act_pwr": None,
                "power_residual": None,
                "power_abs_error": None,
                "power_error_pct": None,
                "status": cfg["not_applicable_status"],
                "model_status": "not_run",
            }

        features = cfg["features"]
        missing = [feature for feature in features if feature not in record_by_variable]
        if missing:
            return {
                "expected_gen_act_pwr": None,
                "power_residual": None,
                "power_abs_error": None,
                "power_error_pct": None,
                "status": "validation_failed",
                "model_status": "validation_failed",
                "missing_features": missing,
            }

        model = self._estimator_artifact("power_regression")
        if model is None:
            return {
                "expected_gen_act_pwr": None,
                "power_residual": None,
                "power_abs_error": None,
                "power_error_pct": None,
                "status": "model_unavailable",
                "model_status": self.model_status("power_regression"),
            }

        try:
            frame = self._one_row_frame(record_by_variable, features)
            expected_power = float(model.predict(frame)[0])
            actual_power = record_by_variable.get(cfg["target_column"])
            residual = actual_power - expected_power if actual_power is not None else None
            abs_error = abs(residual) if residual is not None else None
            pct_error = (
                residual / expected_power * 100
                if residual is not None and math.isfinite(expected_power) and expected_power != 0
                else None
            )
            min_power, max_power = cfg["postprocessing"]["reasonable_expected_power_range_mw"]
            status = "ok" if min_power <= expected_power <= max_power else "out_of_range_prediction"
            return {
                "expected_gen_act_pwr": expected_power,
                "power_residual": residual,
                "power_abs_error": abs_error,
                "power_error_pct": pct_error,
                "status": status,
                "model_status": "ok",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "expected_gen_act_pwr": None,
                "power_residual": None,
                "power_abs_error": None,
                "power_error_pct": None,
                "status": "inference_error",
                "model_status": f"inference_error: {type(exc).__name__}",
            }

    def detect_anomaly(
        self,
        record_by_variable: dict[str, float],
        predicted_operational_state: str,
    ) -> dict[str, Any]:
        """Calculate anomaly score using the configured PCA reconstruction method."""
        cfg = self.runtime_config["models"]["anomaly_detection"]
        features = cfg["features"]
        missing = [feature for feature in features if feature not in record_by_variable]
        if missing:
            return {
                "overall_status": "unknown",
                "anomaly_score": None,
                "anomaly_label": "UNKNOWN",
                "model_status": "validation_failed",
                "missing_features": missing,
                "items": [],
            }

        scaler = self.artifacts.get("anomaly_scaler")
        payload = self.artifacts.get("anomaly_pca")
        if scaler is None or payload is None:
            return {
                "overall_status": "unknown",
                "anomaly_score": None,
                "anomaly_label": "UNKNOWN",
                "model_status": f"scaler={self.model_status('anomaly_scaler')}; pca={self.model_status('anomaly_pca')}",
                "missing_features": [],
                "items": [],
            }

        try:
            import numpy as np  # type: ignore

            prepared = self._prepare_anomaly_values(record_by_variable, cfg)
            frame = self._one_row_frame(prepared, features)
            scaled = scaler.transform(frame)

            imputer = payload.get("imputer") if isinstance(payload, dict) else None
            pca = payload.get("pca_model") if isinstance(payload, dict) else payload
            if imputer is not None:
                scaled = imputer.transform(self._one_row_frame(dict(zip(features, scaled[0])), features))

            reconstructed = pca.inverse_transform(pca.transform(scaled))
            score = float(np.mean(np.square(scaled - reconstructed), axis=1)[0])
            thresholds = cfg["thresholds"][cfg["primary_method"]]
            warning_threshold = thresholds["warning_threshold"]
            anomaly_threshold = thresholds["anomaly_threshold"]
            if score >= anomaly_threshold:
                label = "ANOMALY"
            elif score >= warning_threshold:
                label = "WARNING"
            else:
                label = "OK"
            return {
                "overall_status": label.lower(),
                "anomaly_score": score,
                "anomaly_label": label,
                "anomaly_method": cfg["primary_method"],
                "warning_threshold": warning_threshold,
                "anomaly_threshold": anomaly_threshold,
                "operational_state_context": predicted_operational_state,
                "model_status": "ok",
                "missing_features": [],
                "items": [],
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "overall_status": "unknown",
                "anomaly_score": None,
                "anomaly_label": "UNKNOWN",
                "model_status": f"inference_error: {type(exc).__name__}",
                "missing_features": [],
                "items": [],
            }

    def _one_row_frame(self, values: dict[str, float], features: list[str]) -> Any:
        """Build a one-row pandas DataFrame in the expected feature order."""
        import pandas as pd  # type: ignore

        return pd.DataFrame([{feature: values[feature] for feature in features}], columns=features)

    def _estimator_artifact(self, key: str) -> Any | None:
        """Return a predict-capable estimator from a loaded artifact."""
        artifact = self.artifacts.get(key)
        if isinstance(artifact, dict):
            for candidate_key in ("model", "pipeline", "estimator", "best_model", "classifier", "regressor"):
                candidate = artifact.get(candidate_key)
                if hasattr(candidate, "predict"):
                    return candidate
            return None
        return artifact

    def _model_classes(self, model: Any) -> list[str]:
        """Best effort extraction of classifier class labels."""
        if hasattr(model, "classes_"):
            return [str(value) for value in model.classes_]
        if hasattr(model, "named_steps"):
            for step in reversed(list(model.named_steps.values())):
                if hasattr(step, "classes_"):
                    return [str(value) for value in step.classes_]
        return []

    def _prepare_anomaly_values(
        self,
        record_by_variable: dict[str, float],
        cfg: dict[str, Any],
    ) -> dict[str, float]:
        """Apply lightweight processed_v1 rules before anomaly scaling."""
        rules = cfg["input_preprocessing"]["processed_v1_rules"]
        prepared = {feature: float(record_by_variable[feature]) for feature in cfg["features"]}

        for feature in rules["negative_to_nan"]:
            if feature in prepared and prepared[feature] < 0:
                prepared[feature] = math.nan

        for feature, rule in rules["small_negative_to_zero"].items():
            if feature not in prepared:
                continue
            value = prepared[feature]
            tolerance = float(rule["tolerance"])
            if value < 0 and abs(value) <= tolerance:
                prepared[feature] = 0.0
            elif value < 0:
                prepared[feature] = math.nan

        return prepared
