from __future__ import annotations

import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from src.config.agent import (
    ABLATION_MODE, RulePriceLimit, normalize_agent_ablation, normalize_agent_mode, normalize_rule_price_limits,
)
from src.config.run import (
    BACKEND_BLEND_PARAMETER_NAMES,
    BACKEND_PARAMETER_NAMES,
    RunConfig,
    VALIDATION_BIAS_DAYS,
    normalize_pipeline_stage,
    normalize_zone_selection,
    resolve_backend_blend_alphas,
    validation_bias_days,
)
from src.config.training import TrainingConfig
from src.config.values import normalize_float_list, normalize_forecast_model_name, positive_integer
from src.data.adapters.registry import load_canonical_dataset
from src.data.canonical import CanonicalDataset, DatasetSpec
from src.data.eligibility import load_zone_eligibility
from src.data.profiles import profiles_at_origin
from src.data.selection import filter_training_profiles, normalize_zone_ids, select_experiment_zone_ids
from src.paths import forecast_output_dir, forecast_start_slug, normalize_experiment_name, safe_filename
from src.pipeline.errors import experiment_error_record
from src.pipeline.stages import run_pipeline, run_training_stage
from src.results.experiment import ExperimentTables
from src.training.prepare import eligible_training_zone_ids, prepare_offline_models


def run_experiment_matrix(
    *,
    data_dir: Path,
    output_dir: Path,
    forecast_starts: Iterable[str],
    forecast_models: Iterable[str],
    zone_ids: str | Iterable[str] | None = None,
    experiment_zone_count: int = 12,
    experiment_zone_selection: str = "representative",
    experiment_zone_seed: int = 42,
    experiment_seeds: Iterable[int] | None = None,
    agent_modes: Iterable[str] | None = None,
    agent_ablation: list[str] | None = None,
    rule_based_price_limits: list[Any] | tuple[RulePriceLimit, ...] | None = None,
    diurnal_blend_alphas: Iterable[float] | None = None,
    experiment_name: str | None = None,
    max_dataset_errors: int = RunConfig.max_dataset_errors,
    **pipeline_kwargs: Any,
) -> dict[str, Path]:
    max_dataset_errors = positive_integer(max_dataset_errors, "run.max_dataset_errors")
    models = normalize_forecast_models(forecast_models)
    matrix_stage = normalize_pipeline_stage(pipeline_kwargs.get("pipeline_stage", "full"))
    defaults = RunConfig()
    backend_parameters = {name: pipeline_kwargs.get(name, getattr(defaults, name)) for name in BACKEND_PARAMETER_NAMES}
    if matrix_stage == "train":
        return run_training_stage(
            data_dir=data_dir, backends=models, dataset_spec=pipeline_kwargs.get("dataset_spec"),
            cache_dir=pipeline_kwargs.get("cache_dir"), training_config=pipeline_kwargs.get("training_config"),
            training_cli_overrides=pipeline_kwargs.get("training_cli_overrides"),
            backend_parameters=backend_parameters,
            zone_ids=zone_ids, experiment_zone_count=experiment_zone_count,
            experiment_zone_selection=experiment_zone_selection, experiment_zone_seed=experiment_zone_seed,
            history_days=pipeline_kwargs.get("history_days", RunConfig.history_days),
            horizon_days=pipeline_kwargs.get("horizon_days", RunConfig.horizon_days),
            force_train=bool(pipeline_kwargs.get("force_train", False)),
            force_cache=bool(pipeline_kwargs.get("force_cache", False)),
        )
    validation_bias = pipeline_kwargs.get("validation_bias", False)
    validation_days = pipeline_kwargs.get("validation_days", VALIDATION_BIAS_DAYS)
    effective_days = validation_bias_days(validation_bias, validation_days)
    starts = normalize_forecast_starts(forecast_starts)
    seeds = normalize_experiment_seeds(experiment_seeds)
    ablations = normalize_agent_ablation(agent_ablation) if matrix_stage != "forecaster" else None
    variants = [
        (group, limit)
        for group in ablations or []
        for limit in (normalize_rule_price_limits(rule_based_price_limits) if group == "rule_based" else (None,))
    ]
    modes = normalize_agent_modes(
        agent_modes,
        pipeline_kwargs.get("agent_mode", ABLATION_MODE if ablations else RunConfig.agent_mode),
    )
    if ablations:
        if modes != [ABLATION_MODE]:
            raise ValueError(f"run.agent_ablation requires agent_modes: [{ABLATION_MODE}]")
        for key in ("agent_output_dir", "forecaster_output_dir", "precomputed_window_data"):
            if pipeline_kwargs.get(key):
                raise ValueError(f"Keep {key} null for run.agent_ablation; groups must share only the forecast.")
    if matrix_stage == "forecaster":
        modes = modes[:1]
    global_blend_alphas = normalize_blend_alphas(diurnal_blend_alphas)
    blend_overrides = {name: normalize_float_list(pipeline_kwargs.pop(name, None))
                       for name in BACKEND_BLEND_PARAMETER_NAMES}
    model_blend_alphas = {
        backend: resolve_backend_blend_alphas(backend, global_blend_alphas, blend_overrides)
        for backend in models
    }
    options, artifacts = _prepare_dataset(
        data_dir, models, starts, stage=matrix_stage, zone_ids=normalize_zone_ids(zone_ids),
        count=experiment_zone_count, selection=experiment_zone_selection, seed=experiment_zone_seed,
        backend_parameters=backend_parameters, **pipeline_kwargs,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = _experiment_cases(
        output_dir, starts, model_blend_alphas, seeds, modes,
        validation_bias=validation_bias, validation_days=validation_days, variants=variants,
    )
    return _run_cases(
        cases, output_dir, experiment_name=normalize_experiment_name(experiment_name, default="experiment"),
        stage=matrix_stage, options=options, selection_artifacts=artifacts, max_errors=max_dataset_errors,
        effective_days=effective_days, ablation_count=len(variants),
    )


def _prepare_dataset(
    data_dir: Path, models: list[str], starts: list[str], *, stage: str, zone_ids: list[str],
    count: int, selection: str, seed: int, backend_parameters: dict[str, Any], **options: Any,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Resolve one cohort and one set of model references for the entire matrix."""
    spec = options.get("dataset_spec") or DatasetSpec(
        path=data_dir, cache_dir=options.get("cache_dir"),
        weather_file=str(options.get("weather_file") or "weather_airport.csv"),
    )
    cache_dir = Path(options.get("cache_dir") or spec.resolved_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    force_cache = bool(options.get("force_cache", False))
    config = options.get("training_config")
    overrides = options.get("training_cli_overrides")
    history_days = options.get("history_days", RunConfig.history_days)
    horizon_days = options.get("horizon_days", RunConfig.horizon_days)
    needs_training = stage != "agent" and bool((config or TrainingConfig()).enabled_backends(
        models, cli_overrides=overrides,
    ))
    if not zone_ids:
        selection = normalize_zone_selection(selection)
        if selection == "random":
            spec = replace(spec, allow_zero_energy_price=True)
            options["dataset_spec"] = spec

    dataset = None
    training_zones = None
    if not zone_ids or needs_training:
        dataset = load_canonical_dataset(spec, force_cache=force_cache)
    if needs_training:
        training_zones = set(eligible_training_zone_ids(
            dataset, config, zone_ids=zone_ids, history_days=history_days, horizon_days=horizon_days,
        ))

    artifacts = {}
    if not zone_ids:
        if selection == "random":
            profiles, artifacts = _random_candidates(
                dataset, starts, count=count, training_zones=training_zones, history_days=history_days,
                validation_bias=options.get("validation_bias", False),
                validation_days=options.get("validation_days", VALIDATION_BIAS_DAYS), force_cache=force_cache,
            )
        else:
            _, _, profiles = profiles_at_origin(dataset, cache_dir, pd.Timestamp(min(starts)), force_cache=force_cache)
            if training_zones is not None:
                profiles = filter_training_profiles(
                    profiles, training_zones,
                    empty_error="No candidate zones have enough complete sliding windows for offline training",
                )
        zone_ids = select_experiment_zone_ids(profiles, count=count, selection=selection, seed=seed)

    if stage != "agent":
        if options.get("zone_model_references") is None:
            options["zone_model_references"] = prepare_offline_models(
                dataset, models, config, overrides, zone_ids=zone_ids, history_days=history_days,
                horizon_days=horizon_days, force_train=bool(options.get("force_train", False)),
                data_dir=data_dir, backend_parameters=backend_parameters,
            )
        options.setdefault("raw_prediction_cache", {})
        options["force_train"] = False
    options.update(data_dir=data_dir, cache_dir=cache_dir, zone_ids=zone_ids)
    return options, artifacts


def _random_candidates(
    dataset: CanonicalDataset, starts: list[str], *, count: int, training_zones: set[str] | None,
    history_days: int, validation_bias: bool, validation_days: int, force_cache: bool,
) -> tuple[pd.DataFrame, dict[str, Path]]:
    eligibility = load_zone_eligibility(
        dataset, forecast_starts=starts, history_days=history_days, validation_bias=validation_bias,
        validation_days=validation_days, force_cache=force_cache,
    )
    selection_artifacts = {
        "zone_eligibility_json": Path(eligibility["cache_path"]),
        "zone_eligibility_csv": Path(eligibility["csv_path"]),
    }
    eligible_ids = eligibility["eligible_zone_ids"]
    if training_zones is not None:
        eligible_ids = [zone for zone in eligible_ids if str(zone) in training_zones]
    requested_count = max(1, int(count))
    if len(eligible_ids) < requested_count:
        raise ValueError(
            f"Only {len(eligible_ids)} eligible zones remain for {requested_count} requested random zones. "
            "Both load and electricity price must vary in the eligible pre-forecast history, "
            "zero loads and energy prices must be within their respective eligibility limits, "
            "all historical windows must be complete and enough offline training samples must be available. "
            "Choose another dataset/date or reduce its configured zone count "
            "(run.experiment_zone_counts or run.experiment_zone_count). "
            f"See eligibility reasons: {eligibility['cache_path']}"
        )
    return pd.DataFrame({"zone_id": eligible_ids}), selection_artifacts


@dataclass(frozen=True)
class ExperimentCase:
    origin: str
    backend: str
    seed: int | None
    mode: str
    blend: float
    base_dir: Path
    run_dir: Path
    shared_dir: Path
    ablation: str | None = None
    rule_limit: RulePriceLimit | None = None

    @property
    def result_dir(self) -> Path:
        suffix = f"_{self.rule_limit.label}" if self.rule_limit else ""
        return self.run_dir / f"ablation_{self.ablation}{suffix}" if self.ablation else self.run_dir

    def parameters(self, options: dict[str, Any], *, agent_only: bool, first: bool) -> dict[str, Any]:
        params = dict(
            options, output_dir=self.base_dir, forecast_origin=self.origin, backend=self.backend,
            agent_mode=self.mode, diurnal_blend_alpha=self.blend, force_cache=first and bool(options.get("force_cache")),
        )
        if agent_only:
            if not params.get("forecaster_output_dir"):
                local = self.run_dir / "forecaster"
                params["forecaster_output_dir"] = (
                    local if (local / "forecaster_manifest.json").is_file() else self.shared_dir / "forecaster"
                )
            if not params.get("agent_output_dir"):
                params["agent_output_dir"] = self.result_dir / "agent"
        if self.ablation and agent_only:
            params["agent_ablation"] = self.ablation
            if self.rule_limit:
                params["rule_based_price_limit"] = self.rule_limit
        return params


def _experiment_cases(
    directory: Path, starts: list[str], blends: dict[str, list[float]], seeds: list[int | None],
    modes: list[str], *, validation_bias: bool, validation_days: int,
    variants: list[tuple[str, RulePriceLimit | None]],
) -> Iterator[ExperimentCase]:
    for origin, backend, seed, mode in product(starts, blends, seeds, modes):
        shared = directory / forecast_start_slug(origin)
        if len(seeds) > 1 and seed is not None:
            shared /= f"seed_{seed}"
        base = shared / f"agent_{safe_filename(mode)}" if len(modes) > 1 else shared
        for blend in blends[backend]:
            run_dir = forecast_output_dir(
                base, backend, blend, validation_bias=validation_bias, validation_days=validation_days,
            )
            for group, limit in variants or [(None, None)]:
                yield ExperimentCase(origin, backend, seed, mode, blend, base, run_dir,
                                     shared / run_dir.relative_to(base), group, limit)


def _run_cases(
    cases: Iterable[ExperimentCase], directory: Path, *, experiment_name: str, stage: str,
    options: dict[str, Any], selection_artifacts: dict[str, Path], max_errors: int, effective_days: int,
    ablation_count: int,
) -> dict[str, Path]:
    runs_path = directory / "experiment_runs.csv"
    tables = ExperimentTables(directory, include_price_ranges=stage in {"agent", "full"}, ablation_count=ablation_count)
    records = []
    errors = 0
    zones = options["zone_ids"]
    bias = options.get("validation_bias", False)
    prepared_forecast = None
    for index, case in enumerate(cases, start=1):
        metadata = {
            "forecast_origin": case.origin, "backend": case.backend, "experiment_seed": case.seed,
            "agent_mode": case.mode, "validation_bias": bias, "validation_days": effective_days,
            "diurnal_blend_alpha": case.blend,
            **({"agent_ablation": case.ablation} if case.ablation else {}),
            **({"rule_based_price_limit": case.rule_limit.label} if case.rule_limit else {}),
        }
        record = {
            "experiment_name": experiment_name, **metadata, "zone_count": len(zones), "zone_ids": ",".join(zones),
            "zone_eligibility_cache": str(selection_artifacts.get("zone_eligibility_json", "")),
            "run_output_dir": str(case.result_dir), "status": "running", "error": "", "error_code": "",
            "error_stage": "", "error_zone_id": "", "error_agent": "", "error_type": "",
            "error_message": "", "traceback_file": "", "completed_at": "", "dataset_error_count": errors,
        }
        try:
            # All role groups replay the same frozen forecast, never a sibling's price decisions.
            if case.ablation and stage == "full" and prepared_forecast != case.run_dir:
                forecast = case.parameters(options, agent_only=False, first=index == 1)
                run_pipeline(**dict(forecast, pipeline_stage="forecaster"))
                prepared_forecast = case.run_dir
            params = case.parameters(options, agent_only=stage == "agent" or bool(case.ablation), first=index == 1)
            if case.ablation:
                params.update(pipeline_stage="agent", force_cache=stage == "agent" and params["force_cache"])
            outputs = run_pipeline(**params)
            tables.collect(outputs, {**metadata, "run_output_dir": record["run_output_dir"]})
            record.update(status="success", completed_at=pd.Timestamp.now().isoformat())
        except Exception as exc:
            errors += 1
            record.update(status="failed", completed_at=pd.Timestamp.now().isoformat(), dataset_error_count=errors)
            record.update(experiment_error_record(exc, experiment_dir=directory, record=record, run_index=index))
            action = (
                "Stopping this dataset: error limit reached."
                if errors >= max_errors else "Skipping this combination and continuing this dataset."
            )
            print(
                f"[{options['data_dir']}] Experiment failed ({errors}/{max_errors}): {record['error']}\n"
                f"{action} Traceback: {record['traceback_file']}",
                file=sys.stderr, flush=True,
            )
            if errors >= max_errors:
                raise
        finally:
            records.append(record)
            pd.DataFrame(records).to_csv(runs_path, index=False)

    return {
        **selection_artifacts,
        "experiment_dir": directory,
        "experiment_runs_csv": runs_path,
        **tables.write(),
    }


def normalize_forecast_starts(forecast_starts: Iterable[str]) -> list[str]:
    starts = dict.fromkeys(
        pd.Timestamp(str(value).strip()).strftime("%Y-%m-%d %H:%M:%S")
        for value in forecast_starts if value not in (None, "")
    )
    if not starts:
        raise ValueError("At least one forecast start is required for an experiment matrix.")
    return list(starts)


def normalize_forecast_models(forecast_models: Iterable[str]) -> list[str]:
    models = dict.fromkeys(
        normalize_forecast_model_name(str(value)) for value in forecast_models if value not in (None, "")
    )
    if not models:
        raise ValueError("At least one forecast model is required for an experiment matrix.")
    return list(models)


def normalize_experiment_seeds(experiment_seeds: Iterable[int] | None) -> list[int | None]:
    if experiment_seeds is None:
        return [None]
    return list(dict.fromkeys(int(value) for value in experiment_seeds)) or [None]


def normalize_agent_modes(agent_modes: Iterable[str] | None, default: str) -> list[str]:
    modes = () if agent_modes is None else agent_modes
    return list(dict.fromkeys(normalize_agent_mode(str(mode)) for mode in modes)) or [normalize_agent_mode(default)]


def normalize_blend_alphas(diurnal_blend_alphas: Iterable[float] | None) -> list[float]:
    values = normalize_float_list(list(diurnal_blend_alphas) if diurnal_blend_alphas is not None else None)
    return values if values is not None else [0.0]
