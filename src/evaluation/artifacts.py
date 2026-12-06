"""Read evaluation provenance and hourly observations without loading models."""

from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.training import base_backend
from src.control.policy import STRESS_LEVELS
from src.results.schema import FORECASTER_MANIFEST_SCHEMA_VERSION, require_current_result


THRESHOLD_FIELDS = (
    "historical_min_load_3h_kwh", "historical_max_load_3h_kwh",
    "extremely_low_low_threshold_pct", "load_3h_extremely_low_low_threshold_kwh",
    "low_medium_threshold_pct", "medium_high_threshold_pct",
    "load_3h_low_medium_threshold_kwh", "load_3h_medium_high_threshold_kwh",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def canonical_forecast_parameters(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only resolved inference provenance, independent of candidate grids."""
    parameters = dict(raw)
    if "forecast_start" in parameters or "forecast_model" in parameters:
        raise ValueError("Expected forecast_origin and backend in saved forecast parameters")
    if not parameters:
        return {}
    backend = str(parameters.get("backend") or "").strip().lower().replace("-", "_")
    backend = {"xgb": "xgboost", "xg_boost": "xgboost", "chronos_2": "chronos"}.get(backend, backend)
    if backend:
        parameters["backend"] = "AR" if backend == "ar" else backend
    if "forecast_origin" in parameters:
        parameters["forecast_origin"] = timestamp(parameters["forecast_origin"])
    active_alpha = f"{backend}_diurnal_blend_alpha"
    if parameters.get(active_alpha) is not None:
        parameters["diurnal_blend_alpha"] = parameters[active_alpha]
    if parameters.get("diurnal_blend_alpha") is not None:
        parameters["diurnal_blend_alpha"] = round(float(parameters["diurnal_blend_alpha"]), 6)
    prefixes = ("timesfm_", "chronos_", "lstm_", "xgboost_", "ar_")
    for key in list(parameters):
        if key in ("forecast_starts", "forecast_start_count", "forecast_models", "diurnal_blend_alphas", "validation_bias_by_dataset") or key.endswith("_diurnal_blend_alphas"):
            parameters.pop(key)
        elif backend and key.startswith(prefixes) and not key.startswith(f"{base_backend(backend)}_"):
            parameters.pop(key)
        elif key == active_alpha:
            parameters.pop(key)
        elif key.endswith("_roll_actuals") and parameters[key] is False:
            parameters.pop(key)
    if "validation_bias" in parameters and not isinstance(parameters["validation_bias"], bool):
        raise ValueError("Invalid validation_bias in forecast parameters")
    if "validation_days" in parameters:
        days = _recorded_validation_days(parameters["validation_days"])
        enabled = days > 0
        if parameters.get("validation_bias") != enabled:
            raise ValueError("Conflicting validation_bias and validation_days")
        parameters["validation_days"] = days
    if "validation_bias" in parameters:
        if parameters["validation_bias"] and "validation_days" not in parameters:
            raise ValueError("Calibrated forecast parameters are missing validation_days")
        if not parameters["validation_bias"]:
            parameters.pop("validation_days", None)
    if "model_ids" in parameters:
        parameters["model_ids"] = {str(zone): str(model_id) for zone, model_id in
                                   sorted((parameters["model_ids"] or {}).items(), key=lambda item: str(item[0]))}
    return parameters


def _recorded_validation_days(value: Any) -> int:
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or value < 0 or int(value) != value):
        raise ValueError(f"Invalid validation_days in saved results: {value!r}")
    return int(value)


def bias_metadata(parameters: dict[str, Any]) -> dict[str, Any]:
    """Expose the effective window from canonical parameters, retaining unknown provenance."""
    enabled = parameters.get("validation_bias", "unknown")
    return {"validation_bias": enabled,
            "validation_days": parameters.get("validation_days", 0 if enabled is False else "unknown")}


def clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if hasattr(value, "item"):
        return clean_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def signature(value: Any) -> str:
    return hashlib.sha256(json.dumps(clean_json(value), sort_keys=True,
                                     ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def timestamp(value: Any) -> str | None:
    if value is None:
        return None
    # Invalid time labels are kept as identifiers, not interpreted as dates.
    text = str(value)
    if len(text) < 10:
        return text
    try:
        result = pd.Timestamp(text)
        if pd.isna(result):
            return None
        if result.tzinfo is not None:
            result = result.tz_convert("UTC")
        return result.isoformat()
    except (ValueError, TypeError):
        return text


def dataset_metadata(manifest: dict, control: dict | None = None) -> dict:
    control = control or {}
    source = manifest.get("data_source") or {}
    features = control.get("feature_manifest") or manifest.get("feature_manifest") or {}
    adapter = source.get("adapter") or features.get("adapter")
    city = features.get("city")
    fingerprint = control.get("dataset_fingerprint") or source.get("dataset_fingerprint")
    folder = str(source.get("data_dir") or "").replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    name = {"urbanev": "UrbanEV", "mp_evdata": "MP-EVData", "mp-evdata": "MP-EVData"}.get(adapter)
    if adapter == "charged":
        name = f"CHARGED_{city or folder}" if city or folder else "CHARGED"
    name = name or folder or (f"dataset_{fingerprint}" if fingerprint else "unknown")
    price_unit = features.get("price_unit")
    return {"dataset": name, "dataset_identity": str(fingerprint or source.get("data_dir") or "unknown"),
            "price_unit": price_unit,
            "dataset_provenance_known": bool(fingerprint or source.get("data_dir"))}


def load_forecast_context(directory: Path) -> dict:
    manifest_path = directory / "forecaster_manifest.json"
    manifest = read_json(manifest_path)
    require_current_result(manifest, str(manifest_path), FORECASTER_MANIFEST_SCHEMA_VERSION)
    detail_dir = directory / "evaluation" / "forecast_details"
    paths = sorted(detail_dir.glob("zone_*_forecast_vs_actual.csv"))
    frames = [pd.read_csv(p, dtype={"zone_id": str}) for p in paths]
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if "time" in frame:
        frame["time"] = frame["time"].map(timestamp)
    metrics_path = directory / "evaluation" / "forecast_metrics.csv"
    metrics = pd.read_csv(metrics_path, dtype={"zone_id": str}) if metrics_path.exists() else pd.DataFrame()
    raw_parameters = dict(manifest.get("forecast_parameters") or {})
    metadata = dataset_metadata(manifest)
    for source, key in ((metrics, "calibration_enabled"), (metrics, "validation_bias"), (frame, "validation_bias")):
        if key not in source:
            continue
        flags = source[key].dropna().unique().tolist()
        if any(not isinstance(flag, bool) for flag in flags) or len(flags) > 1:
            raise ValueError(f"Invalid or mixed {key} in {directory}")
        if flags and raw_parameters.setdefault("validation_bias", flags[0]) != flags[0]:
            raise ValueError(f"Conflicting validation_bias provenance in {directory}")
    for source in (metrics, frame):
        if "validation_days" in source:
            days = [_recorded_validation_days(value) for value in source["validation_days"].dropna().unique().tolist()]
            if len(days) > 1 or (days and raw_parameters.setdefault("validation_days", days[0]) != days[0]):
                raise ValueError(f"Conflicting validation_days provenance in {directory}")
    for key in ("backend", "diurnal_blend_alpha", "calibration_method", "forecast_origin"):
        unique = metrics[key].dropna().unique() if key in metrics else []
        if len(unique) > 1:
            raise ValueError(f"Mixed {key} in {metrics_path}")
        if len(unique) and raw_parameters.get(key) is None:
            raw_parameters[key] = unique[0]
    parameters = canonical_forecast_parameters(raw_parameters)
    model_ids = dict(parameters.get("model_ids") or {})
    sources = [manifest.get("model_ids") or {},
               {str(zone): value.get("model_id") for zone, value in (manifest.get("model_provenance") or {}).items()}]
    for source in (metrics, frame):
        if all(column in source for column in ("zone_id", "model_id")):
            sources.extend({str(row.zone_id): row.model_id} for row in source[["zone_id", "model_id"]].dropna().drop_duplicates().itertuples())
    for source in sources:
        for zone, model_id in source.items():
            if model_id is None:
                continue
            zone, model_id = str(zone), str(model_id)
            if zone in model_ids and model_ids[zone] != model_id:
                raise ValueError(f"Conflicting model_id for zone {zone} in {directory}")
            model_ids[zone] = model_id
    if model_ids:
        parameters["model_ids"] = dict(sorted(model_ids.items()))
    metadata["model_set_id"] = signature(model_ids) if model_ids else "unversioned"
    if "zone_id" in frame and "model_id" not in frame:
        frame["model_id"] = frame["zone_id"].map(model_ids).fillna("unversioned")
    for key in ("backend", "diurnal_blend_alpha"):
        metadata[key] = str(parameters.get(key, "unknown"))
    metadata.update(bias_metadata(parameters))
    metadata["forecast_origin"] = timestamp(parameters.get("forecast_origin"))
    if "zone_id" in frame:
        provenance = manifest.get("model_provenance") or {}
        if "model_training_end_exclusive" not in frame:
            frame["model_training_end_exclusive"] = frame["zone_id"].map(
                {str(zone): record.get("model_training_end_exclusive") for zone, record in provenance.items()})
        if "forecast_origin" not in frame:
            frame["forecast_origin"] = metadata["forecast_origin"]
    snippets_path = directory / "context_snippets.json"
    snippets = read_json(snippets_path) if snippets_path.exists() else []
    if not isinstance(snippets, list):
        snippets = []
    thresholds = {str(item["zone_id"]): {key: item.get(key) for key in THRESHOLD_FIELDS}
                  for item in snippets if isinstance(item, dict) and "zone_id" in item}
    expected_windows = {str(item["zone_id"]): {
        (timestamp(w.get("window_start")), timestamp(w.get("window_end")))
        for w in item.get("pricing_windows_3h", [])}
        for item in snippets if isinstance(item, dict) and "zone_id" in item}
    identity = signature({"dataset": metadata["dataset_identity"], "parameters": parameters}) \
        if metadata["dataset_provenance_known"] and parameters else str(directory.resolve())
    return {"directory": directory, "detail_dir": detail_dir, "frame": frame,
            "manifest": manifest, "parameters": parameters, "metadata": metadata,
            "thresholds": thresholds, "expected_windows": expected_windows, "identity": identity,
            "model_ids": model_ids, "model_provenance": manifest.get("model_provenance") or {}}


def adjacent_forecaster_directory(control_path: Path) -> Path | None:
    # Prefer the adjacent saved forecaster, rather than stale absolute paths from another host.
    for parent in list(control_path.parents)[:4]:
        candidate = parent / "forecaster"
        if (candidate / "forecaster_manifest.json").exists() or (candidate / "evaluation" / "forecast_details").is_dir():
            return candidate.resolve()
    return None


def find_forecast_context(control_path: Path, cache: dict[Path, dict]) -> dict | None:
    directory = adjacent_forecaster_directory(control_path)
    if directory is not None and directory not in cache:
        cache[directory] = load_forecast_context(directory)
    return cache.get(directory) if directory is not None else None


def pairing_metadata(control: dict, context: dict | None) -> dict:
    zones = sorted(str(z["zone_id"]) for z in control.get("zones", []))
    rows, complete = [], bool(zones)
    thresholds = (context or {}).get("thresholds", {})
    expected_hours: dict[str, set[str]] = {}
    def finite(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
    for zone in sorted(control.get("zones", []), key=lambda z: str(z["zone_id"])):
        zone_id = str(zone["zone_id"])
        threshold = thresholds.get(zone_id, {})
        complete &= all(finite(threshold.get(key)) for key in
                        ("load_3h_low_medium_threshold_kwh", "load_3h_medium_high_threshold_kwh"))
        windows = zone.get("final_windows") or []
        complete &= bool(windows)
        expected = (context or {}).get("expected_windows", {}).get(zone_id)
        observed = {(timestamp(w.get("window_start")), timestamp(w.get("window_end"))) for w in windows}
        complete &= bool(expected) and observed == expected and len(observed) == len(windows)
        hours: set[str] = set()
        for start, end in expected or []:
            try:
                interval = {timestamp(t) for t in pd.date_range(start, end, freq="h")}
                if not interval or hours.intersection(interval):
                    complete = False
                hours.update(interval)
            except (ValueError, TypeError):
                complete = False
        expected_hours[zone_id] = hours
        for window in windows:
            required = ("mean_energy_price", "sum_predicted_kwh", "load_stress_level")
            complete &= all(finite(window.get(key)) for key in required[:2])
            complete &= window.get("load_stress_level") in STRESS_LEVELS
            rows.append([zone_id, timestamp(window.get("window_start")), timestamp(window.get("window_end")),
                         *[window.get(key) for key in required], threshold])
    rows.sort(key=lambda row: (row[0], str(row[1]), str(row[2])))
    hourly_signature = None
    if context is not None:
        frame = context["frame"]
        keys = ["zone_id", "time", "actual_kwh", "predicted_kwh"]
        if not frame.empty and all(key in frame for key in keys):
            # Equal window means can conceal different hourly price schedules.
            # Retain saved hourly prices for fair pairing.
            keys += [key for key in ("e_price", "e_price_valid", "price_valid") if key in frame]
            selected = frame[frame.zone_id.isin(zones)][keys].sort_values(["zone_id", "time"])
            valid = selected[["actual_kwh", "predicted_kwh"]].apply(pd.to_numeric, errors="coerce")
            finite_values = valid.map(math.isfinite) if hasattr(valid, "map") else valid.applymap(math.isfinite)
            covered = all(set(selected.loc[selected.zone_id == zone_id, "time"]) == expected_hours[zone_id]
                          for zone_id in zones)
            if (len(selected) and finite_values.to_numpy().all() and set(selected.zone_id) == set(zones)
                    and covered and not selected.duplicated(["zone_id", "time"]).any()):
                hourly_signature = signature(selected.to_dict("records"))
    parameters = dict((context or {}).get("parameters", {}))
    for key in ("validation_bias", "validation_days"):
        if key in control and parameters.setdefault(key, control[key]) != control[key]:
            raise ValueError(f"Control and forecast artifacts use different {key} settings")
    parameters = canonical_forecast_parameters(parameters)
    model_ids = {str(zone): str(model_id) for zone, model_id in (control.get("model_ids") or {}).items()}
    for zone in control.get("zones", []):
        if zone.get("model_id"):
            zone_id, model_id = str(zone["zone_id"]), str(zone["model_id"])
            complete &= not model_ids.get(zone_id) or model_ids[zone_id] == model_id
            model_ids[zone_id] = model_id
    recorded_ids = parameters.get("model_ids") or {}
    complete &= all(not recorded_ids.get(zone) or recorded_ids[zone] == model_id for zone, model_id in model_ids.items())
    if model_ids:
        parameters["model_ids"] = {**recorded_ids, **model_ids}
    return {"zone_ids": zones, "forecast_parameters": parameters,
            "model_ids": parameters.get("model_ids") or {},
            "model_set_id": signature(parameters["model_ids"]) if parameters.get("model_ids") else "unversioned",
            "baseline_signature": signature(rows) if complete else None,
            "hourly_signature": hourly_signature,
            "pairing_ready": bool(complete and hourly_signature and parameters)}
