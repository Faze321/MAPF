from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.config.agent import normalize_agent_ablation, normalize_agent_mode, normalize_agent_mode_list
from src.config.app import AppConfig
from src.config.run import (
    BACKEND_BLEND_PARAMETER_NAMES,
    BACKEND_PARAMETER_NAMES,
    RunConfig,
    normalize_forecast_model_list,
    normalize_pipeline_stage,
    resolve_backend_blend_alphas,
)
from src.config.training import (
    INTEGER_PARAMETERS,
    LIST_PARAMETERS,
    STRING_PARAMETERS,
    TRAINING_PARAMETER_NAMES,
)
from src.config.values import (
    dataset_path_key,
    normalize_float_list,
    normalize_int_list,
    normalize_string_list,
    positive_integer,
)
from src.data.adapters.registry import load_canonical_dataset, resolve_dataset_spec
from src.data.canonical import DatasetSpec
from src.data.origins import default_forecast_start, evenly_spaced_forecast_starts
from src.paths import normalize_experiment_name, output_lock, scoped_output
from src.pipeline.batch import run_dataset_batch
from src.pipeline.errors import format_failure_message
from src.pipeline.matrix import run_experiment_matrix
from src.pipeline.stages import run_pipeline, run_training_stage


TRAINING_FLOAT_OPTIONS = ("train_ratio", "validation_ratio")
TRAINING_INT_OPTIONS = ("min_history_days", "min_samples", "sample_stride_hours", "seed", "lstm_workers", "xgboost_workers")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python src/main.py",
        allow_abbrev=False,
        description="Run Multi-Agent Prescriptive Forecasting on EV charging datasets.",
    )
    parser.add_argument("--config", default="config.yaml", help="YAML config file for run and model settings.")
    for name in TRAINING_PARAMETER_NAMES:
        options = {"default": None, "help": "Override this offline training parameter for every selected dataset/site."}
        if name in LIST_PARAMETERS:
            options.update(nargs="*", type=int if name.endswith("_lags") else str)
        elif name in INTEGER_PARAMETERS:
            options["type"] = int
        elif name not in STRING_PARAMETERS:
            options["type"] = float
        parser.add_argument("--" + name.replace("_", "-"), **options)
    for name in TRAINING_FLOAT_OPTIONS:
        parser.add_argument("--training-" + name.replace("_", "-"), type=float, default=None)
    for name in TRAINING_INT_OPTIONS:
        parser.add_argument("--training-" + name.replace("_", "-"), type=int, default=None)
    parser.add_argument("--force-train", action=argparse.BooleanOptionalAction, default=None,
                        help="Retrain offline weights; --force-cache only rebuilds data caches.")
    parser.add_argument("--data-dir", default=None, help="Dataset folder; overrides run.data_dir for one run.")
    parser.add_argument(
        "--dataset-adapter",
        default=None,
        help="Dataset adapter: auto (default), urbanev, charged, mp_evdata or long_format.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=("Exact cache directory for this dataset. Defaults to <project>/cache/<path relative to project data/>; "
              "external datasets use cache/_external/<name>_<path-hash>."),
    )
    parser.add_argument(
        "--timeseries-file",
        default=None,
        help="Long-format time-series CSV relative to data-dir.",
    )
    parser.add_argument(
        "--output-folder",
        "--output-dir",
        dest="output_folder",
        default=None,
        help="Root folder for generated outputs. Defaults to run.output_folder or output.",
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help=(
            "Name of this experiment under <output-folder>. If omitted, "
            "run.experiment_name or the stable default 'experiment' is used."
        ),
    )
    parser.add_argument("--weather-file", default=None, help="Weather CSV file under data-dir.")
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Override the model for the active agent profile only, for example "
            "openai/gpt-4o-mini."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip LLM calls and use deterministic heuristics.",
    )
    parser.add_argument(
        "--force-cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Rebuild cached zone profiles and POI assignment.",
    )
    parser.add_argument(
        "--pipeline-stage",
        "--stage",
        dest="pipeline_stage",
        default=None,
        help="Execution stage: train, full, forecaster, or agent.",
    )
    parser.add_argument(
        "--forecaster-output-dir",
        default=None,
        help=(
            "Forecaster output directory (or forecaster_manifest.json) consumed by an "
            "agent-only run. Defaults to the selected backend and blend output folder."
        ),
    )
    parser.add_argument(
        "--agent-output-dir",
        default=None,
        help="Optional agent-stage output directory. Defaults to a sibling of forecaster/.",
    )
    parser.add_argument(
        "--precomputed-window-data",
        default=None,
        help=(
            "CSV produced as window_load_price_cache.csv. Complete zone-window matches reuse "
            "cached energy-price and price-conditioned load predictions."
        ),
    )
    parser.add_argument("--max-poi-rows", type=int, default=None, help="Limit POI rows for quick experiments.")
    parser.add_argument(
        "--forecast-starts",
        nargs="+",
        default=None,
        help="ISO timestamp(s) for an experiment matrix. Accepts space-separated or comma-separated values.",
    )
    parser.add_argument("--horizon-days", type=int, default=None, help="Forecast horizon.")
    parser.add_argument("--history-days", type=int, default=None, help="History input length in days; LSTM/XGBoost use the complete window.")
    parser.add_argument("--validation-bias", action=argparse.BooleanOptionalAction, default=None,
                        help="Override the per-dataset forecast bias switch.")
    parser.add_argument("--validation-days", type=int, default=None,
                        help="Number of complete days used when forecast bias is enabled.")
    parser.add_argument(
        "--zones",
        nargs="+",
        default=None,
        help=(
            "Dataset zone/site IDs. Overrides per-dataset and global zone lists."
        ),
    )
    parser.add_argument(
        "--forecast-models",
        nargs="+",
        default=None,
        help="Forecast model(s): timesfm, timesfm_lora, chronos, chronos_lora, lstm, xgboost, or AR.",
    )
    parser.add_argument(
        "--experiment-zone-count",
        type=int,
        default=None,
        help="Override automatic zone counts for all datasets; explicit --zones still takes priority.",
    )
    parser.add_argument(
        "--experiment-seeds",
        nargs="+",
        default=None,
        help="Labels/seeds for repeated Agent experiments; offline model training uses training.seed.",
    )
    parser.add_argument(
        "--agent-mode",
        default=None,
        help=(
            "Agent mode: multi_agent_economist_retry, multi_agent_full_retry, "
            "multi_agent_discussion_3rounds, single_agent_price_retry, or "
            "single_agent_full_retry."
        ),
    )
    parser.add_argument(
        "--agent-modes",
        nargs="+",
        default=None,
        help="One or more supported control-loop agent modes.",
    )
    parser.add_argument(
        "--agent-ablation", nargs="*", default=None,
        help="Groups for multi_agent_full_retry: rule_based, economist_only, grid_economist, behavior_economist, full.",
    )
    parser.add_argument(
        "--diurnal-blend-alphas",
        nargs="+",
        default=None,
        help="Uniform diurnal blend weights to sweep in an experiment matrix.",
    )
    for name in BACKEND_BLEND_PARAMETER_NAMES:
        parser.add_argument(
            "--" + name.replace("_", "-"), nargs="+", default=None,
            help="Alpha value(s) for this forecaster; overrides the global alpha list.",
        )
    parser.add_argument("--temperature", type=float, default=None, help="LLM sampling temperature.")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Path]:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    config = AppConfig.from_file(Path(args.config), required=False, load_agent=False)
    run = _apply_run_options(config.run, args)
    if isinstance(run.data_dir, list):
        outputs = _run_batch(run, config, args, argv)
    else:
        outputs = _run_dataset(run, config, args)
    training_only = run.pipeline_stage == "train" and not isinstance(run.data_dir, list)
    print("Generated training outputs:" if training_only else "Generated outputs:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")
    return outputs


def _apply_run_options(run: RunConfig, args: argparse.Namespace) -> RunConfig:
    fields = (
        "data_dir", "experiment_name", "dry_run", "force_train", "force_cache", "max_poi_rows",
        "history_days", "horizon_days", "temperature", "forecaster_output_dir", "agent_output_dir",
        "precomputed_window_data",
    )
    overrides = {name: getattr(args, name) for name in fields if getattr(args, name) is not None}
    if args.validation_days is not None:
        overrides["validation_days"] = positive_integer(args.validation_days, "--validation-days")
    stage = args.pipeline_stage if args.pipeline_stage is not None else run.pipeline_stage
    return replace(
        run, **overrides, output_dir=args.output_folder or run.output_folder,
        pipeline_stage=normalize_pipeline_stage(stage), weather_file=args.weather_file or run.weather_file,
    )


def _run_batch(run: RunConfig, config: AppConfig, args: argparse.Namespace, argv: list[str]) -> dict[str, Path]:
    # Validate isolation and all adapters before starting the first child.
    for key in ("forecaster_output_dir", "agent_output_dir", "precomputed_window_data", "cache_dir"):
        configured = config.data.cache_dir if key == "cache_dir" else getattr(config.run, key)
        if getattr(args, key) or configured:
            raise ValueError(f"Keep {key} null when run.data_dir is a list; each dataset uses its own directory")
    folders = [Path(folder) for folder in run.data_dir]
    for folder in folders:
        resolve_dataset_spec(DatasetSpec(
            folder, adapter=args.dataset_adapter or config.data.adapter,
            timeseries_file=args.timeseries_file or config.data.timeseries_file,
        ))
    return run_dataset_batch(
        folders, argv=argv, output_dir=Path(run.output_folder), experiment_name=run.experiment_name,
        max_workers=run.max_parallel_datasets, reuse_outputs=run.pipeline_stage == "agent",
    )


def _run_dataset(run: RunConfig, config: AppConfig, args: argparse.Namespace) -> dict[str, Path]:
    data_dir = Path(run.data_dir)
    key = dataset_path_key(data_dir)
    data = config.data
    pinned = run.zones_by_dataset.get(key) if args.zones is None else None
    zones = args.zones if args.zones is not None else (pinned or run.zone_ids)
    cache_dir = args.cache_dir or data.cache_dir
    spec = resolve_dataset_spec(DatasetSpec(
        path=data_dir, adapter=args.dataset_adapter or data.adapter, weather_file=run.weather_file,
        cache_dir=Path(cache_dir) if cache_dir else None, timeseries_file=args.timeseries_file or data.timeseries_file,
        column_mapping=data.column_mapping, static_file=data.static_file, static_mapping=data.static_mapping,
        unit_conversions=data.unit_conversions,
        # A pinned random cohort must retain the fingerprint of its original dataset.
        allow_zero_energy_price=run.experiment_zone_selection == "random" and (not zones or pinned is not None),
    ))
    policies = {
        name: getattr(args, f"training_{name}") for name in (*TRAINING_FLOAT_OPTIONS, *TRAINING_INT_OPTIONS)
        if getattr(args, f"training_{name}") is not None
    }
    training = replace(config.training, **policies) if policies else config.training
    overrides = {name: getattr(args, name) for name in TRAINING_PARAMETER_NAMES if getattr(args, name) is not None}
    models = normalize_forecast_model_list(args.forecast_models) or run.forecast_models
    backend_parameters = {name: getattr(run, name) for name in BACKEND_PARAMETER_NAMES}
    common = {
        "data_dir": data_dir, "dataset_spec": spec, "training_config": training,
        "training_cli_overrides": overrides, "zone_ids": zones,
        "experiment_zone_count": (args.experiment_zone_count if args.experiment_zone_count is not None
                                  else run.zone_count_for(data_dir)),
        "history_days": run.history_days, "horizon_days": run.horizon_days,
        "force_train": run.force_train, "force_cache": run.force_cache,
    }
    if run.pipeline_stage == "train":
        backends = training.enabled_backends(
            models or ["lstm", "xgboost"], data_dir=data_dir, cli_overrides=overrides,
        )
        if not backends:
            raise ValueError("The train stage requires lstm, xgboost, timesfm_lora or chronos_lora in forecast_models")
        return run_training_stage(
            **common, backends=backends, backend_parameters=backend_parameters,
            experiment_zone_selection=run.experiment_zone_selection, experiment_zone_seed=run.experiment_zone_seed,
        )

    starts = normalize_string_list(args.forecast_starts) or run.forecast_starts_by_dataset.get(key) or run.forecast_starts
    bias = args.validation_bias if args.validation_bias is not None else run.validation_bias_for(data_dir)
    experiment = normalize_experiment_name(run.experiment_name, default="experiment")
    output_dir = scoped_output(Path(run.output_folder) / experiment, spec.adapter, data_dir)
    common.update(
        **backend_parameters, cache_dir=spec.resolved_cache_dir, output_dir=output_dir,
        config_path=Path(args.config), model=args.model, weather_file=run.weather_file, dry_run=run.dry_run,
        pipeline_stage=run.pipeline_stage, forecaster_output_dir=run.forecaster_output_dir,
        agent_output_dir=run.agent_output_dir, precomputed_window_data=run.precomputed_window_data,
        max_poi_rows=run.max_poi_rows, validation_days=run.validation_days, validation_bias=bias,
        temperature=run.temperature,
    )
    with output_lock(Path(run.agent_output_dir) if run.agent_output_dir else output_dir):
        return _run_forecasts(run, args, starts or [], models or ["timesfm"], experiment, common)


def _run_forecasts(
    run: RunConfig, args: argparse.Namespace, starts: list[str], models: list[str],
    experiment: str, common: dict[str, Any],
) -> dict[str, Path]:
    seeds = normalize_int_list(args.experiment_seeds) or run.experiment_seeds
    mode = normalize_agent_mode(args.agent_mode) if args.agent_mode else None
    modes = normalize_agent_mode_list(args.agent_modes) or ([mode] if mode else run.agent_modes)
    common["agent_mode"] = mode or (modes[0] if modes and len(modes) == 1 else run.agent_mode)
    ablations = run.agent_ablation if args.agent_ablation is None else normalize_agent_ablation(args.agent_ablation)
    if run.pipeline_stage == "forecaster":
        ablations = None
    alphas = normalize_float_list(args.diurnal_blend_alphas)
    if alphas is None:
        alphas = run.diurnal_blend_alphas
    overrides = {
        name: normalize_float_list(getattr(args, name)) if getattr(args, name) is not None else getattr(run, name)
        for name in BACKEND_BLEND_PARAMETER_NAMES
    }
    first_blends = resolve_backend_blend_alphas(models[0], alphas, overrides)
    explicit_bundle = run.pipeline_stage == "agent" and run.forecaster_output_dir
    if explicit_bundle and ablations:
        raise ValueError("For run.agent_ablation keep forecaster_output_dir null to use the shared matrix forecast.")
    use_matrix = not explicit_bundle and (
        len(starts) > 1 or len(models) > 1 or len(seeds or []) > 1 or len(modes or []) > 1
        or len(first_blends) > 1 or bool(run.experiment_name) or bool(ablations)
        or run.experiment_zone_selection == "random" or bool(run.experiment_zone_counts)
        or args.experiment_zone_count is not None or (not starts and run.forecast_start_count > 1)
    )
    if not use_matrix:
        return run_pipeline(
            **common, forecast_origin=starts[0] if starts else None,
            backend=models[0], diurnal_blend_alpha=first_blends[0],
        )
    return run_experiment_matrix(
        **common, **overrides, experiment_name=experiment, max_dataset_errors=run.max_dataset_errors,
        experiment_zone_selection=run.experiment_zone_selection, experiment_zone_seed=run.experiment_zone_seed,
        forecast_starts=starts or _automatic_starts(run, common), forecast_models=models,
        experiment_seeds=seeds, agent_modes=modes, agent_ablation=ablations, diurnal_blend_alphas=alphas,
        rule_based_price_limits=run.rule_based_price_limits,
    )


def _automatic_starts(run: RunConfig, common: dict[str, Any]) -> list[str]:
    spec = common["dataset_spec"]
    if run.forecast_start_count == 1:
        return [default_forecast_start(spec, run.horizon_days)]
    dataset = load_canonical_dataset(spec, force_cache=run.force_cache)
    return evenly_spaced_forecast_starts(
        dataset.timeseries, count=run.forecast_start_count, history_days=run.history_days,
        validation_bias=common["validation_bias"], validation_days=run.validation_days,
        horizon_days=run.horizon_days, zone_ids=common["zone_ids"],
    )


def cli(argv: list[str] | None = None) -> int:
    try:
        main(argv)
    except Exception as exc:
        print(format_failure_message(exc), file=sys.stderr)
        return 1
    return 0
