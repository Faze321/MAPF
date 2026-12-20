from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.agent import ABLATION_MODE, ABLATION_ROLES, RulePriceLimit, normalize_agent_mode
from src.config.run import VALIDATION_BIAS_DAYS, normalize_pipeline_stage, normalize_zone_selection
from src.config.training import TrainingConfig
from src.config.values import normalize_forecast_model_name
from src.control.windows import build_zone_3h_load_policy_thresholds
from src.data.adapters.registry import load_canonical_dataset, validate_forecaster_dataset_source
from src.data.canonical import CanonicalDataset, DatasetSpec
from src.data.eligibility import random_training_candidates
from src.data.profiles import PipelineData, load_pipeline_data, profiles_at_origin
from src.data.selection import (
    filter_training_profiles,
    normalize_zone_ids,
    select_experiment_zone_ids,
    select_requested_zones,
    select_zone_categories,
)
from src.forecast.artifact import NativeForecasterArtifact
from src.forecast.parameters import forecast_runtime_parameters, make_forecast_parameters
from src.paths import forecast_output_dir
from src.pipeline.agent_stage import AgentStage
from src.pipeline.context import build_contexts, refresh_legacy_contexts
from src.pipeline.errors import stage_errors
from src.results.forecast import write_forecaster_outputs
from src.results.manifest import (
    ForecasterBundle,
    build_forecaster_manifest,
    load_forecaster_bundle,
    resolve_forecaster_output_dir,
)
from src.results.schema import MODEL_PROVENANCE_FIELDS
from src.training.prepare import eligible_training_zone_ids, prepare_offline_models


def run_training_stage(*, data_dir: Path, backends: Iterable[str] = ("lstm", "xgboost"),
                       dataset_spec: DatasetSpec | None = None, cache_dir: Path | None = None,
                       training_config: TrainingConfig | None = None,
                       training_cli_overrides: dict[str, Any] | None = None,
                       zone_ids: str | Iterable[str] | None = None,
                       experiment_zone_count: int = 12,
                       experiment_zone_selection: str = "representative",
                       experiment_zone_seed: int = 42,
                       history_days: int = 35, horizon_days: int = 1,
                       force_train: bool = False, force_cache: bool = False,
                       backend_parameters: dict[str, Any] | None = None) -> dict[str, Path]:
    training_config = training_config or TrainingConfig()
    selected = training_config.enabled_backends(backends, cli_overrides=training_cli_overrides)
    if not selected:
        raise ValueError("The train stage requires lstm, xgboost, timesfm_lora or chronos_lora")
    spec = dataset_spec or DatasetSpec(path=data_dir, cache_dir=cache_dir)
    selected_zone_ids = normalize_zone_ids(zone_ids)
    if not selected_zone_ids and normalize_zone_selection(experiment_zone_selection) == "random":
        spec = replace(spec, allow_zero_energy_price=True)
    dataset = load_canonical_dataset(spec, force_cache=force_cache)
    eligible = eligible_training_zone_ids(
        dataset, training_config, zone_ids=selected_zone_ids,
        history_days=history_days, horizon_days=horizon_days,
    )
    if not selected_zone_ids:
        selection = normalize_zone_selection(experiment_zone_selection)
        if selection == "random":
            eligible = random_training_candidates(dataset, eligible)
            if len(eligible) < experiment_zone_count:
                raise ValueError(f"Only {len(eligible)} eligible zones remain for {experiment_zone_count} requested random zones")
            profiles = pd.DataFrame({"zone_id": eligible})
        else:
            selection_start = pd.Timestamp(dataset.timeseries["timestamp"].max()) + pd.Timedelta(hours=1)
            _, _, profiles = profiles_at_origin(dataset, Path(dataset.cache_dir), selection_start, force_cache=force_cache)
            profiles = filter_training_profiles(profiles, eligible)
        selected_zone_ids = select_experiment_zone_ids(
            profiles, count=experiment_zone_count, selection=selection, seed=experiment_zone_seed,
        )
    prepare_offline_models(dataset, selected, training_config, training_cli_overrides,
                           zone_ids=selected_zone_ids, history_days=history_days, horizon_days=horizon_days,
                           force_train=force_train, data_dir=data_dir, backend_parameters=backend_parameters)
    outputs = {}
    for backend in selected:
        directory = Path(dataset.cache_dir) / "weight" / backend
        outputs[f"{backend}_weight_dir"] = directory
        outputs[f"{backend}_training_index"] = directory / "index.json"
    return outputs


def run_pipeline(
    *,
    data_dir: Path,
    output_dir: Path,
    cache_dir: Path | None = None,
    config_path: Path = Path("config.yaml"),
    model: str | None = None,
    weather_file: str = "weather_airport.csv",
    dry_run: bool = False,
    force_cache: bool = False,
    max_poi_rows: int | None = None,
    forecast_origin: str | None = None,
    horizon_days: int = 1,
    history_days: int = 35,
    validation_bias: bool = False,
    validation_days: int = VALIDATION_BIAS_DAYS,
    zone_ids: str | Iterable[str] | None = None,
    experiment_zone_count: int = 12,
    agent_mode: str = "multi_agent_economist_retry",
    agent_ablation: str | None = None,
    rule_based_price_limit: RulePriceLimit | None = None,
    backend: str = "timesfm",
    diurnal_blend_alpha: float = 0.0,
    timesfm_repo: str = "google/timesfm-2.5-200m-pytorch",
    timesfm_context_hours: int = 840,
    timesfm_exog_cols: list[str] | None = None,
    chronos_repo: str = "amazon/chronos-2",
    chronos_context_hours: int = 840,
    chronos_device: str = "auto",
    temperature: float = 0.2,
    precomputed_window_data: Path | str | None = None,
    pipeline_stage: str = "full",
    forecaster_output_dir: Path | str | None = None,
    agent_output_dir: Path | str | None = None,
    dataset_spec: DatasetSpec | None = None,
    training_config: TrainingConfig | None = None,
    training_cli_overrides: dict[str, Any] | None = None,
    force_train: bool = False,
    zone_model_references: dict[str, dict[str, dict[str, Any]]] | None = None,
    raw_prediction_cache: dict | None = None,
) -> dict[str, Path]:
    backend = normalize_forecast_model_name(backend)
    pipeline_stage = normalize_pipeline_stage(pipeline_stage)
    training_config = training_config or TrainingConfig()
    backend_parameters = {
        "timesfm_repo": timesfm_repo, "timesfm_context_hours": timesfm_context_hours,
        "timesfm_exog_cols": timesfm_exog_cols, "chronos_repo": chronos_repo,
        "chronos_context_hours": chronos_context_hours,
    }
    if pipeline_stage == "train":
        return run_training_stage(data_dir=data_dir, dataset_spec=dataset_spec,
                                  backends=[backend], training_config=training_config,
                                  training_cli_overrides=training_cli_overrides,
                                  backend_parameters=backend_parameters,
                                  zone_ids=zone_ids, experiment_zone_count=experiment_zone_count,
                                  history_days=history_days, horizon_days=horizon_days,
                                  force_train=force_train, force_cache=force_cache, cache_dir=cache_dir)
    agent_mode = normalize_agent_mode(agent_mode)
    if agent_ablation == "rule_based":
        rule_based_price_limit = rule_based_price_limit or RulePriceLimit()
    elif rule_based_price_limit is not None:
        raise ValueError("rule_based_price_limit only applies to the rule_based ablation")
    if agent_ablation is not None:
        if agent_ablation not in ABLATION_ROLES or agent_mode != ABLATION_MODE:
            raise ValueError(f"Invalid agent_ablation {agent_ablation!r} for {agent_mode}")
        if precomputed_window_data:
            raise ValueError("Role ablation cannot reuse precomputed_window_data")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_spec = dataset_spec or DatasetSpec(
        path=data_dir,
        weather_file=weather_file,
        cache_dir=cache_dir,
    )
    run_output_dir = forecast_output_dir(output_dir, backend, diurnal_blend_alpha,
                                         validation_bias=validation_bias, validation_days=validation_days)
    forecaster_dir = resolve_forecaster_output_dir(
        run_output_dir,
        forecaster_output_dir if pipeline_stage == "agent" else None,
    )
    forecast_parameters = make_forecast_parameters(
        forecast_origin=forecast_origin,
        horizon_days=horizon_days,
        history_days=history_days,
        validation_bias=validation_bias,
        validation_days=validation_days,
        backend=backend,
        diurnal_blend_alpha=diurnal_blend_alpha,
        **backend_parameters,
        chronos_device=chronos_device,
    )

    bundle = None
    requested = normalize_zone_ids(zone_ids)
    if pipeline_stage == "agent":
        bundle, dataset_spec = _load_saved_forecast(
            forecaster_dir, dataset_spec, requested, forecast_parameters,
        )
        forecast_parameters = bundle.forecast_parameters

    dataset = load_canonical_dataset(dataset_spec, force_cache=force_cache)
    if bundle is not None:
        with stage_errors("load_forecaster_output"):
            fingerprint = bundle.manifest["data_source"].get("dataset_fingerprint")
            if fingerprint and fingerprint != dataset.dataset_fingerprint:
                raise ValueError(
                    "Dataset fingerprint changed after the forecaster artifact was created; "
                    "rerun the forecaster stage before running the control stage."
                )

    split_key, profiles, thresholds = _prepare_origin(
        dataset, cache_dir or dataset_spec.resolved_cache_dir, forecast_parameters, force_cache=force_cache,
    )
    offline = bundle is None and training_config.backend_enabled(backend, cli_overrides=training_cli_overrides)
    if bundle is None:
        selected_zones = _select_forecast_zones(
            profiles, requested, dataset=dataset, training_config=training_config, backend=backend,
            check_training=offline and (not requested or zone_model_references is None),
            history_days=history_days, horizon_days=horizon_days,
        )
    else:
        selected_zones = bundle.selected_zones
    selected_ids = selected_zones["zone_id"].astype(str).tolist()
    if bundle is None and zone_model_references is None:
        zone_model_references = prepare_offline_models(
            dataset, [backend], training_config, training_cli_overrides,
            zone_ids=selected_ids, history_days=history_days, horizon_days=horizon_days,
            force_train=force_train, data_dir=data_dir, backend_parameters=backend_parameters,
        )
    references = (zone_model_references or {}).get(backend, {})
    if offline and not set(selected_ids).issubset(references):
        raise ValueError(f"Missing prepared offline {backend} weights for selected zones")

    with stage_errors("load_data"):
        data = load_pipeline_data(profiles, selected_ids, canonical_dataset=dataset)
        data = replace(data, cache_keys={"dataset": dataset.dataset_fingerprint, "split": split_key})

    if bundle is None:
        bundle = _forecast_bundle(
            forecaster_dir, data=data, selected=selected_zones, thresholds=thresholds,
            parameters=forecast_parameters, references=references, raw_prediction_cache=raw_prediction_cache,
            use_historical_occupancy=training_config.use_historical_occupancy,
            data_dir=data_dir, weather_file=weather_file, adapter=dataset_spec.adapter,
        )
    else:
        refresh_legacy_contexts(bundle, data)
    if pipeline_stage == "forecaster":
        return bundle.outputs

    agent_root = bundle.output_dir.parent
    if agent_ablation:
        suffix = f"_{rule_based_price_limit.label}" if rule_based_price_limit else ""
        agent_root /= f"ablation_{agent_ablation}{suffix}"
    return AgentStage(
        bundle=bundle, data=data, thresholds=thresholds,
        output_dir=Path(agent_output_dir) if agent_output_dir else agent_root / "agent",
        config_path=config_path, model=model, agent_mode=agent_mode, temperature=temperature,
        dry_run=dry_run, precomputed_window_data=precomputed_window_data, agent_ablation=agent_ablation,
        rule_based_price_limit=rule_based_price_limit,
    ).run()


def _load_saved_forecast(
    directory: Path, spec: DatasetSpec, requested: list[str], parameters: dict[str, Any],
) -> tuple[ForecasterBundle, DatasetSpec]:
    with stage_errors("load_forecaster_output"):
        bundle = load_forecaster_bundle(directory)
        if spec.allow_zero_energy_price and requested and set(requested) != set(bundle.manifest["zone_ids"]):
            raise ValueError("Saved forecaster zones differ from the current random selection; rerun the forecaster stage.")
        for key in ("validation_bias", "validation_days"):
            saved = bundle.forecast_parameters.get(key)
            if saved != parameters.get(key):
                raise ValueError(
                    f"Saved forecaster {key}={saved} differs from the requested {key}={parameters.get(key)} for {spec.path}."
                )
    source = bundle.manifest.get("data_source") or {}
    validate_forecaster_dataset_source(spec, source)
    return bundle, replace(
        spec, path=Path(source.get("data_dir") or spec.path),
        weather_file=str(source.get("weather_file") or spec.weather_file),
        allow_zero_energy_price=(bundle.manifest.get("feature_manifest") or {}).get("allow_zero_energy_price", False),
    )


def _prepare_origin(
    dataset: CanonicalDataset, cache_dir: Path, parameters: dict[str, Any], *, force_cache: bool,
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    if parameters.get("forecast_origin"):
        origin = pd.Timestamp(parameters["forecast_origin"])
    else:
        last_hour = pd.Timestamp(dataset.timeseries["timestamp"].max())
        origin = last_hour - pd.Timedelta(hours=int(parameters["horizon_days"]) * 24 - 1)
    parameters["forecast_origin"] = origin.isoformat()
    split_key, split_dir, profiles = profiles_at_origin(dataset, cache_dir, origin, force_cache=force_cache)
    thresholds = build_zone_3h_load_policy_thresholds(
        split_dir, force_cache=force_cache, source_file="canonical_dataset", forecast_origin=origin,
        load_frame=dataset.wide_frame("load_kwh", profiles["zone_id"].astype(str).tolist()),
    )
    return split_key, profiles, thresholds


def _select_forecast_zones(
    profiles: pd.DataFrame, requested: list[str], *, dataset: CanonicalDataset, training_config: TrainingConfig,
    backend: str, check_training: bool, history_days: int, horizon_days: int,
) -> pd.DataFrame:
    candidates = profiles
    if check_training:
        eligible = eligible_training_zone_ids(
            dataset, training_config, zone_ids=requested, history_days=history_days, horizon_days=horizon_days,
        )
        candidates = filter_training_profiles(
            profiles, eligible, empty_error=f"No eligible offline {backend} training zones have forecast history",
        )
    if not requested and (len(candidates) < 5 or "station_type" in candidates):
        requested = candidates["zone_id"].astype(str).tolist()
    with stage_errors("zone_selection"):
        return select_requested_zones(profiles, requested) if requested else select_zone_categories(candidates)


def _forecast_bundle(
    directory: Path, *, data: PipelineData, selected: pd.DataFrame, thresholds: pd.DataFrame,
    parameters: dict[str, Any], references: dict[str, dict[str, Any]], raw_prediction_cache: dict | None,
    data_dir: Path, weather_file: str, adapter: str,
    use_historical_occupancy: bool = True,
) -> ForecasterBundle:
    with stage_errors("build_contexts"):
        contexts, results = build_contexts(
            pipeline_data=data, selected_zones=selected, zone_load_thresholds=thresholds,
            zone_model_references=references,
            use_historical_occupancy=use_historical_occupancy,
            raw_prediction_cache={} if raw_prediction_cache is None else raw_prediction_cache,
            **forecast_runtime_parameters(parameters),
        )
        artifacts = {
            str(zone): NativeForecasterArtifact.from_forecast_result(result) for zone, result in results.items()
        }
        provenance = {
            str(zone): {key: result.summary.get(key) for key in (*MODEL_PROVENANCE_FIELDS, "model_parameters")}
            for zone, result in results.items() if result.summary.get("model_id")
        }
    with stage_errors("write_outputs"):
        manifest = build_forecaster_manifest(
            data_dir=data_dir, weather_file=weather_file, selected_zone_ids=selected["zone_id"].astype(str).tolist(),
            forecast_parameters=parameters, dataset_fingerprint=data.dataset_fingerprint,
            cache_keys=data.cache_keys or {}, feature_manifest=data.feature_manifest or {},
            dataset_adapter=adapter, zone_model_references=provenance,
        )
        return write_forecaster_outputs(
            output_dir=directory, selected_zones=selected, contexts=contexts,
            forecast_results=results, scenario_artifacts=artifacts, manifest=manifest,
        )
