"""Find saved R0 windows and replay each distinct per-zone forecaster once per batch."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import pandas as pd

from src.control.numbers import optional_float
from src.control.windows import build_pricing_windows_3h
from src.data.adapters.registry import load_canonical_dataset
from src.data.canonical import DatasetSpec, valid_energy_prices
from src.evaluation.artifacts import THRESHOLD_FIELDS, bias_metadata, dataset_metadata, read_json, signature, timestamp
from src.evaluation.price_impact_probe import probe_windows, unavailable_windows
from src.paths import PROJECT_ROOT
from src.results.manifest import load_forecaster_bundle


def historical_max_prices(timeseries: pd.DataFrame, forecast_origin, *, allow_zero=False) -> dict[str, float]:
    """Maximum valid hourly energy price over the entire prefix, separately by zone."""
    prices = pd.to_numeric(timeseries["energy_price"], errors="coerce")
    mask = (pd.to_datetime(timeseries["timestamp"]) < pd.Timestamp(forecast_origin)) & valid_energy_prices(prices, allow_zero)
    return prices[mask].groupby(timeseries.loc[mask, "zone_id"].astype(str)).max().to_dict()


def _dataset_highs(manifest: dict) -> dict[str, float]:
    source = manifest["data_source"]
    features = manifest.get("feature_manifest") or {}
    path = Path(source["data_dir"])
    # Results are frequently copied between Linux and Windows under the same data tree.
    portable = str(path).replace("\\", "/")
    _, marker, relative = portable.rpartition("/data/")
    if not path.is_dir() and marker and ".." not in Path(relative).parts:
        path = PROJECT_ROOT / "data" / relative
    allow_zero = features.get("allow_zero_energy_price", False)
    spec = DatasetSpec(path, adapter=source["adapter"], weather_file=source.get("weather_file", "weather_airport.csv"),
                       unit_conversions=features.get("unit_conversions") or {}, allow_zero_energy_price=allow_zero)
    expected = source.get("dataset_fingerprint")
    # An exact canonical snapshot also works for long-format sources requiring custom column mappings.
    snapshot = spec.resolved_cache_dir / "datasets" / str(expected)
    if expected and (snapshot / "feature_manifest.json").is_file() and (
        read_json(snapshot / "feature_manifest.json").get("dataset_fingerprint") == expected
    ):
        frame = pd.read_csv(snapshot / "canonical_timeseries.csv.gz", usecols=["timestamp", "zone_id", "energy_price"],
                            dtype={"zone_id": str})
    else:
        dataset = load_canonical_dataset(spec)
        if expected and dataset.dataset_fingerprint != expected:
            raise ValueError("Canonical dataset fingerprint differs from the recorded experiment")
        frame = dataset.timeseries
    return historical_max_prices(frame, manifest["forecast_parameters"]["forecast_origin"], allow_zero=allow_zero)


def _metadata(label: str, manifest: dict, control: dict | None = None) -> dict:
    parameters = manifest.get("forecast_parameters") or control or {}
    return {"batch": label, **dataset_metadata(manifest, control),
            "backend": parameters.get("backend"), "forecast_origin": timestamp(parameters.get("forecast_origin")),
            "diurnal_blend_alpha": parameters.get("diurnal_blend_alpha"), **bias_metadata(parameters)}


def _matches_control(manifest: dict, control: dict) -> bool:
    parameters = manifest.get("forecast_parameters") or {}
    pairs = [(control.get("dataset_fingerprint"), (manifest.get("data_source") or {}).get("dataset_fingerprint")),
             (timestamp(control.get("forecast_origin")), timestamp(parameters.get("forecast_origin"))),
             (control.get("backend"), parameters.get("backend")), (control.get("validation_bias"), parameters.get("validation_bias"))]
    ids = manifest.get("model_ids") or {}
    pairs.extend((value, ids.get(zone)) for zone, value in (control.get("model_ids") or {}).items())
    return all(a == b for a, b in pairs if a is not None and b is not None)


def _read_mapping(path: Path) -> dict:
    """An unusable manifest may still have recoverable R0 window evidence beside it."""
    try:
        value = read_json(path)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _manifest_metadata(path: Path) -> dict:
    # Keep readable labels for damaged runs. The actual bundle loader validates the original file.
    manifest = _read_mapping(path)
    return {key: value for key, value in manifest.items()
            if key in ("data_source", "forecast_parameters", "feature_manifest", "model_ids", "artifacts")
            and isinstance(value, dict)}


def _artifact_file(directory: Path, manifest: dict, key: str, fallback: str) -> Path:
    value = (manifest.get("artifacts") or {}).get(key)
    return directory / (value if isinstance(value, str) and value else fallback)


def _control_forecaster(path: Path, control: dict, manifests: dict) -> Path | None:
    candidates = [parent / "forecaster" for parent in list(path.parents)[:4]]
    agent_manifest = path.parent / "agent_manifest.json"
    recorded = control.get("forecaster_output_dir") or _read_mapping(agent_manifest).get("forecaster_output_dir")
    if recorded:
        candidates.append(Path(recorded))
    for candidate in candidates:
        candidate = candidate.resolve()
        manifest_path = candidate / "forecaster_manifest.json"
        if manifest_path.is_file() or (candidate / "context_snippets.json").is_file() or (
            candidate / "evaluation" / "forecast_details").is_dir():
            if candidate not in manifests:
                manifests[candidate] = _manifest_metadata(manifest_path)
            if _matches_control(manifests[candidate], control):
                return candidate
    return None


def _control_context(zone: dict) -> dict:
    # Control final_windows retain the original R0 fields alongside the selected plan.
    fields = ("window_start", "window_end", "sum_predicted_kwh", "load_stress_level", "mean_energy_price", *THRESHOLD_FIELDS)
    windows = {(w.get("window_start"), w.get("window_end")): {k: w.get(k) for k in fields}
               for w in zone.get("final_windows") or []}
    for attempt in zone.get("attempt_trace") or []:
        for w in attempt.get("windows") or []:
            windows.setdefault((w.get("window_start"), w.get("window_end")), {k: w.get(k) for k in fields})
    return {"zone_id": str(zone["zone_id"]), "pricing_windows_3h": list(windows.values())}


def _fallback_contexts(directory: Path, manifest: dict, controls: dict) -> list[dict]:
    result = dict(controls)
    path = _artifact_file(directory, manifest, "context_snippets", "context_snippets.json")
    if path.is_file():
        try:
            snippets = read_json(path)
        except (OSError, ValueError):
            snippets = []
        for context in snippets if isinstance(snippets, list) else []:
            if isinstance(context, dict) and context.get("pricing_windows_3h") and "zone_id" in context:
                result[str(context["zone_id"])] = context
    for path in sorted((directory / "evaluation" / "forecast_details").glob("zone_*_forecast_vs_actual.csv")):
        zone = path.name[len("zone_"):-len("_forecast_vs_actual.csv")]
        if zone not in result:
            try:
                windows = build_pricing_windows_3h(pd.read_csv(path))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            result[zone] = {"zone_id": zone, "pricing_windows_3h": windows}
    return list(result.values())


def run_price_impact(label: str, root: Path, *, replay_cache: dict | None = None) -> list[dict]:
    """Collect per-window diagnostics for one batch, including agent-only inputs."""
    root = Path(root).resolve()
    manifests = {path.parent: _manifest_metadata(path) for path in sorted(root.rglob("forecaster_manifest.json"))}
    for path in root.rglob("zone_*_forecast_vs_actual.csv"):
        if path.parent.name == "forecast_details" and path.parent.parent.name == "evaluation":
            manifests.setdefault(path.parents[2], {})
    for path in root.rglob("context_snippets.json"):
        manifests.setdefault(path.parent, {})
    controls: dict[Path, dict] = defaultdict(dict)
    recorded_highs: dict[tuple, set] = defaultdict(set)
    results: dict[str, list[dict]] = {}
    replayed: set[str] = set()
    control_paths = set(root.rglob("control_results.json"))
    # A direct forecaster input may have a sibling run with the saved full-history maximum.
    if root in manifests and (root.parent / "agent" / "control_results.json").is_file():
        control_paths.add(root.parent / "agent" / "control_results.json")
    for path in sorted(control_paths):
        raw = _read_mapping(path)
        if not raw:
            continue
        directory = _control_forecaster(path, raw, manifests)
        if directory is not None and not manifests[directory]:
            # Use the adjacent control's provenance for labels only; the model loader still checks the real manifest.
            manifests[directory] = {"data_source": {"dataset_fingerprint": raw.get("dataset_fingerprint")},
                                    "forecast_parameters": {key: raw[key] for key in (
                                        "backend", "forecast_origin", "validation_bias", "validation_days") if key in raw},
                                    "model_ids": raw.get("model_ids") or {}, "feature_manifest": raw.get("feature_manifest") or {}}
        meta = _metadata(label, manifests.get(directory, {}), raw)
        for zone in raw.get("zones") or []:
            if not isinstance(zone, dict) or zone.get("zone_id") is None:
                continue
            context = _control_context(zone)
            zone_id = context["zone_id"]
            if directory is None:
                identity = signature([meta, zone.get("model_id"), context,
                                      None if meta["dataset_provenance_known"] else str(path)])
                if identity not in results:
                    results[identity] = [{**meta, "zone_id": zone_id, "model_id": zone.get("model_id"),
                                          "forecaster_id": identity, "forecaster_dir": None, **w}
                                         for w in unavailable_windows(context, "Missing matching forecaster manifest")]
                continue
            controls[directory][zone_id] = context
            if not meta["dataset_provenance_known"] or timestamp(raw.get("forecast_origin")) != meta["forecast_origin"]:
                continue
            key = (meta["dataset_identity"], meta["forecast_origin"], zone_id)
            for w in zone.get("final_windows") or []:
                high = optional_float(w.get("historical_max_energy_price"))
                hours = optional_float(w.get("historical_price_hours"))
                if high is not None and high >= 0 and hours is not None and hours > 0:
                    recorded_highs[key].add(high)

    source_highs = {}
    for directory, manifest in sorted(manifests.items()):
        base_meta = _metadata(label, manifest)
        try:
            bundle = load_forecaster_bundle(directory, allow_unavailable_zones=True)
            zone_errors = getattr(bundle, "zone_errors", {})
        except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError, RuntimeError) as exc:
            bundle = None
            failure = f"Forecaster unavailable: {exc}"
            zone_errors = {}
        raw_artifacts = {}
        if bundle is None or zone_errors:
            # Missing model weights can still leave identical immutable replay inputs across modes.
            model_path = _artifact_file(directory, manifest, "forecaster_artifact_json", "forecaster_artifact.json")
            saved_models = _read_mapping(model_path).get("artifacts")
            if isinstance(saved_models, dict):
                raw_artifacts = saved_models
        contexts = bundle.contexts if bundle else _fallback_contexts(directory, manifest, controls[directory])
        for context in contexts:
            zone = str(context["zone_id"])
            meta = {**base_meta, "backend": base_meta["backend"] or context.get("backend"),
                    "forecast_origin": base_meta["forecast_origin"] or timestamp(context.get("forecast_origin"))}
            model_id = (manifest.get("model_ids") or {}).get(zone)
            history_key = (meta["dataset_identity"], meta["forecast_origin"])
            baseline = {k: context.get(k) for k in (*THRESHOLD_FIELDS, "pricing_windows_3h", "hourly_forecast",
                                                     "load_3h_high_extremely_high_threshold_kwh", "grid_stress_historical_windows")}
            artifact = bundle.scenario_artifacts.get(zone) if bundle else None
            frozen = artifact.to_dict() if artifact else raw_artifacts.get(zone, str(directory))
            identity = signature([meta["dataset_identity"], zone, model_id, meta["backend"], meta["forecast_origin"],
                                  baseline, frozen])
            if identity in replayed or (identity in results and artifact is None):
                continue
            history_reason = None
            historical_max = None
            history_source = None
            saved = recorded_highs.get((*history_key, zone), set())
            if len(saved) == 1:
                historical_max, = saved
                history_source = "saved_pre_origin_price_range"
            if artifact is None:
                reason = zone_errors.get(zone, "Missing native forecast state") if bundle else failure
                windows = unavailable_windows(context, reason)
            else:
                if historical_max is None:
                    if history_key not in source_highs:
                        try:
                            source_highs[history_key] = (_dataset_highs(manifest), None)
                        except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
                            source_highs[history_key] = ({}, str(exc))
                    highs, history_reason = source_highs[history_key]
                    historical_max = highs.get(zone)
                    if historical_max is not None:
                        history_source = "canonical_pre_origin_history"
                    elif history_reason is None:
                        history_reason = "No valid hourly energy prices before forecast origin for zone"
                cache_key = (identity, historical_max)
                if replay_cache is not None and cache_key in replay_cache:
                    windows = deepcopy(replay_cache[cache_key])
                else:
                    windows = probe_windows(artifact, context, historical_max)
                    if replay_cache is not None and windows and all(
                        (w["status"] != "unknown" or w["reason"] == "no_applicable_price")
                        and all(c["status"] not in {"failed", "unavailable"} for c in w["candidates"])
                        for w in windows
                    ):
                        replay_cache[cache_key] = deepcopy(windows)
                replayed.add(identity)
            results[identity] = [{**meta, "zone_id": zone, "model_id": model_id, "forecaster_dir": str(directory),
                                  "forecaster_id": identity, "historical_price_source": history_source,
                                  "historical_price_error": history_reason, **w,
                                  "historical_max_energy_price": historical_max} for w in windows]
    return [row for windows in results.values() for row in windows]
