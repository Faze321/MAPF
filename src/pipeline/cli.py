from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from src.config.agent import normalize_agent_mode, normalize_agent_mode_list
from src.config.app import AppConfig
from src.config.run import (
    BACKEND_BLEND_PARAMETER_NAMES,
    BACKEND_PARAMETER_NAMES,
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
    for name in ("train_ratio", "validation_ratio"):
        parser.add_argument("--training-" + name.replace("_", "-"), type=float, default=None)
    for name in ("min_history_days", "min_samples", "sample_stride_hours", "seed", "lstm_workers", "xgboost_workers"):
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


def main(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    config_path = Path(args.config)
    app_config = AppConfig.from_file(config_path, required=False, load_agent=False)
    run_config = app_config.run
    validation_days = (run_config.validation_days if args.validation_days is None
                       else positive_integer(args.validation_days, "--validation-days"))
    data_config = app_config.data
    training_config = app_config.training
    training_policies = {name: getattr(args, "training_" + name) for name in
                         ("train_ratio", "validation_ratio", "min_history_days", "min_samples", "sample_stride_hours",
                          "seed", "lstm_workers", "xgboost_workers")
                         if getattr(args, "training_" + name) is not None}
    if training_policies:
        training_config = replace(training_config, **training_policies)
    training_cli_overrides = {name: getattr(args, name) for name in TRAINING_PARAMETER_NAMES
                              if getattr(args, name) is not None}
    pipeline_stage = normalize_pipeline_stage(
        args.pipeline_stage if args.pipeline_stage is not None else run_config.pipeline_stage
    )
    experiment_name = (
        args.experiment_name if args.experiment_name is not None else run_config.experiment_name
    )
    resolved_experiment_name = normalize_experiment_name(experiment_name, default="experiment")
    output_root = Path(args.output_folder or run_config.output_folder)
    data_dirs = args.data_dir if args.data_dir is not None else run_config.data_dir
    if isinstance(data_dirs, list):
        # A shared explicit artifact/cache path would defeat dataset isolation.
        for key, configured in (
            ("forecaster_output_dir", run_config.forecaster_output_dir),
            ("agent_output_dir", run_config.agent_output_dir),
            ("precomputed_window_data", run_config.precomputed_window_data),
            ("cache_dir", data_config.cache_dir),
        ):
            if getattr(args, key) or configured:
                raise ValueError(f"Keep {key} null when run.data_dir is a list; each dataset uses its own directory")
        # Validate every folder before launching any training process.
        for folder in data_dirs:
            resolve_dataset_spec(DatasetSpec(Path(folder), adapter=args.dataset_adapter or data_config.adapter,
                                            timeseries_file=args.timeseries_file or data_config.timeseries_file))
        outputs = run_dataset_batch(
            [Path(folder) for folder in data_dirs], argv=argv,
            output_dir=output_root,
            experiment_name=experiment_name,
            max_workers=run_config.max_parallel_datasets,
            reuse_outputs=pipeline_stage == "agent",
        )
        print("Generated outputs:")
        for name, path in outputs.items():
            print(f"- {name}: {path}")
        return outputs
    resolved_data_dir = Path(data_dirs)
    dataset_key = dataset_path_key(resolved_data_dir)
    pinned_zones = run_config.zones_by_dataset.get(dataset_key) if args.zones is None else None
    requested_zones = args.zones if args.zones is not None else (pinned_zones or run_config.zone_ids)
    dataset_spec = resolve_dataset_spec(DatasetSpec(
        path=resolved_data_dir,
        adapter=args.dataset_adapter or data_config.adapter,
        weather_file=args.weather_file or run_config.weather_file,
        cache_dir=Path(args.cache_dir or data_config.cache_dir)
        if (args.cache_dir or data_config.cache_dir)
        else None,
        timeseries_file=args.timeseries_file or data_config.timeseries_file,
        column_mapping=data_config.column_mapping,
        static_file=data_config.static_file,
        static_mapping=data_config.static_mapping,
        unit_conversions=data_config.unit_conversions,
        # Pinning a random cohort must preserve its price policy and dataset fingerprint.
        allow_zero_energy_price=(
            run_config.experiment_zone_selection == "random" and (not requested_zones or pinned_zones is not None)
        ),
    ))
    if pipeline_stage == "train":
        selected_backends = normalize_forecast_model_list(args.forecast_models) or run_config.forecast_models or ["lstm", "xgboost"]
        selected_backends = training_config.enabled_backends(
            selected_backends, data_dir=resolved_data_dir, cli_overrides=training_cli_overrides,
        )
        if not selected_backends:
            raise ValueError("The train stage requires lstm, xgboost, timesfm_lora or chronos_lora in forecast_models")
        outputs = run_training_stage(
            data_dir=resolved_data_dir, dataset_spec=dataset_spec,
            backends=selected_backends,
            backend_parameters={name: getattr(run_config, name) for name in BACKEND_PARAMETER_NAMES},
            training_config=training_config, training_cli_overrides=training_cli_overrides,
            zone_ids=requested_zones,
            experiment_zone_count=(args.experiment_zone_count if args.experiment_zone_count is not None
                                   else run_config.zone_count_for(resolved_data_dir)),
            experiment_zone_selection=run_config.experiment_zone_selection,
            experiment_zone_seed=run_config.experiment_zone_seed,
            history_days=args.history_days if args.history_days is not None else run_config.history_days,
            horizon_days=args.horizon_days if args.horizon_days is not None else run_config.horizon_days,
            force_train=args.force_train if args.force_train is not None else run_config.force_train,
            force_cache=args.force_cache if args.force_cache is not None else run_config.force_cache,
        )
        print("Generated training outputs:")
        for name, path in outputs.items():
            print(f"- {name}: {path}")
        return outputs
    forecaster_output_dir = (
        args.forecaster_output_dir
        if args.forecaster_output_dir is not None
        else run_config.forecaster_output_dir
    )
    agent_output_dir = (
        args.agent_output_dir
        if args.agent_output_dir is not None
        else run_config.agent_output_dir
    )
    cli_starts = normalize_string_list(args.forecast_starts)
    forecast_starts = (
        cli_starts or run_config.forecast_starts_by_dataset.get(dataset_key) or run_config.forecast_starts or []
    )
    cli_models = normalize_forecast_model_list(args.forecast_models)
    forecast_models = cli_models or run_config.forecast_models or ["timesfm"]

    cli_seeds = normalize_int_list(args.experiment_seeds)
    experiment_seeds = cli_seeds if cli_seeds else run_config.experiment_seeds

    cli_modes = normalize_agent_mode_list(args.agent_modes)
    if cli_modes:
        agent_modes = cli_modes
    elif args.agent_mode:
        agent_modes = [normalize_agent_mode(args.agent_mode)]
    else:
        agent_modes = run_config.agent_modes

    cli_alphas = normalize_float_list(args.diurnal_blend_alphas)
    diurnal_blend_alphas = cli_alphas if cli_alphas is not None else run_config.diurnal_blend_alphas
    backend_blend_alphas = {
        name: normalize_float_list(getattr(args, name)) if getattr(args, name) is not None
        else getattr(run_config, name)
        for name in BACKEND_BLEND_PARAMETER_NAMES
    }
    effective_blend_alphas = {
        backend: resolve_backend_blend_alphas(backend, diurnal_blend_alphas, backend_blend_alphas)
        for backend in forecast_models
    }
    run_matrix = pipeline_stage != "agent" or not forecaster_output_dir
    run_matrix = run_matrix and (
        len(forecast_starts) > 1
        or len(forecast_models) > 1
        or bool(experiment_seeds and len(experiment_seeds) > 1)
        or bool(agent_modes and len(agent_modes) > 1)
        or any(len(values) > 1 for values in effective_blend_alphas.values())
        or bool(experiment_name)
        or run_config.experiment_zone_selection == "random"
        or bool(run_config.experiment_zone_counts)
        or args.experiment_zone_count is not None
        or (not forecast_starts and run_config.forecast_start_count > 1)
    )

    if args.agent_mode:
        agent_mode = normalize_agent_mode(args.agent_mode)
    elif agent_modes and len(agent_modes) == 1:
        agent_mode = agent_modes[0]
    else:
        agent_mode = run_config.agent_mode

    common_kwargs = {
        "data_dir": resolved_data_dir,
        "dataset_spec": dataset_spec,
        "cache_dir": dataset_spec.resolved_cache_dir,
        "output_dir": scoped_output(output_root / resolved_experiment_name, dataset_spec.adapter,
                                    resolved_data_dir),
        "config_path": config_path,
        "model": args.model,
        "weather_file": args.weather_file or run_config.weather_file,
        "dry_run": args.dry_run if args.dry_run is not None else run_config.dry_run,
        "force_cache": args.force_cache if args.force_cache is not None else run_config.force_cache,
        "pipeline_stage": pipeline_stage,
        "training_config": training_config,
        "training_cli_overrides": training_cli_overrides,
        "force_train": args.force_train if args.force_train is not None else run_config.force_train,
        "forecaster_output_dir": forecaster_output_dir,
        "agent_output_dir": agent_output_dir,
        "precomputed_window_data": (
            args.precomputed_window_data
            if args.precomputed_window_data is not None
            else run_config.precomputed_window_data
        ),
        "max_poi_rows": args.max_poi_rows if args.max_poi_rows is not None else run_config.max_poi_rows,
        "horizon_days": args.horizon_days if args.horizon_days is not None else run_config.horizon_days,
        "history_days": args.history_days if args.history_days is not None else run_config.history_days,
        "validation_days": validation_days,
        "validation_bias": (args.validation_bias if args.validation_bias is not None
                            else run_config.validation_bias_for(resolved_data_dir)),
        "zone_ids": requested_zones,
        "experiment_zone_count": (
            args.experiment_zone_count
            if args.experiment_zone_count is not None
            else run_config.zone_count_for(resolved_data_dir)
        ),
        "agent_mode": agent_mode,
        **{name: getattr(run_config, name) for name in BACKEND_PARAMETER_NAMES},
        "temperature": args.temperature if args.temperature is not None else run_config.temperature,
    }
    with output_lock(Path(agent_output_dir) if agent_output_dir else common_kwargs["output_dir"]):
        if run_matrix:
            if not forecast_starts:
                if run_config.forecast_start_count == 1:
                    forecast_starts = [default_forecast_start(dataset_spec, common_kwargs["horizon_days"])]
                else:
                    dataset = load_canonical_dataset(dataset_spec, force_cache=common_kwargs["force_cache"])
                    forecast_starts = evenly_spaced_forecast_starts(
                        dataset.timeseries, count=run_config.forecast_start_count,
                        history_days=common_kwargs["history_days"],
                        validation_bias=common_kwargs["validation_bias"],
                        validation_days=validation_days,
                        horizon_days=common_kwargs["horizon_days"], zone_ids=common_kwargs["zone_ids"],
                    )
                    del dataset
            outputs = run_experiment_matrix(
                experiment_name=resolved_experiment_name,
                max_dataset_errors=run_config.max_dataset_errors,
                experiment_zone_selection=run_config.experiment_zone_selection,
                experiment_zone_seed=run_config.experiment_zone_seed,
                forecast_starts=forecast_starts,
                forecast_models=forecast_models,
                experiment_seeds=experiment_seeds,
                agent_modes=agent_modes,
                diurnal_blend_alphas=diurnal_blend_alphas,
                **backend_blend_alphas,
                **common_kwargs,
            )
        else:
            outputs = run_pipeline(
                forecast_origin=forecast_starts[0] if forecast_starts else None,
                backend=forecast_models[0],
                diurnal_blend_alpha=effective_blend_alphas[forecast_models[0]][0],
                **common_kwargs,
            )
    print("Generated outputs:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")
    return outputs


def cli(argv: list[str] | None = None) -> int:
    try:
        main(argv)
    except Exception as exc:
        print(format_failure_message(exc), file=sys.stderr)
        return 1
    return 0
