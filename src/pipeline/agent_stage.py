from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.agents.chains import run_all_zone_chains
from src.agents.client import AgentChatClient
from src.config.agent import ABLATION_ROLES, AgentConfig, RulePriceLimit, agent_chain_mode
from src.config.run import VALIDATION_BIAS_DAYS
from src.control.loop import run_control_loop
from src.data.profiles import PipelineData
from src.pipeline.errors import stage_errors
from src.results.control import write_agent_outputs
from src.results.manifest import ForecasterBundle, build_agent_manifest
from src.results.price_range import annotate_final_price_ranges
from src.results.window_cache import (
    apply_precomputed_window_data,
    load_precomputed_window_data,
    partition_precomputed_contexts,
)


@dataclass(frozen=True)
class AgentStage:
    """Consume the same forecast handoff for full and agent-only runs."""

    bundle: ForecasterBundle
    data: PipelineData
    thresholds: pd.DataFrame
    output_dir: Path
    config_path: Path
    model: str | None
    agent_mode: str
    temperature: float
    dry_run: bool
    precomputed_window_data: Path | str | None
    agent_ablation: str | None = None
    rule_based_price_limit: RulePriceLimit | None = None

    @property
    def backend(self) -> str:
        return self.bundle.forecast_parameters["backend"]

    def run(self) -> dict[str, Path]:
        reports, metrics = asyncio.run(self._execute())
        with stage_errors("write_outputs"):
            params = self.bundle.forecast_parameters
            origin = pd.Timestamp(params["forecast_origin"])
            annotate_final_price_ranges(reports, self.data.energy_price, origin)
            manifest = build_agent_manifest(
                agent_mode=self.agent_mode, backend=self.backend,
                validation_bias=params["validation_bias"],
                validation_days=params.get("validation_days", VALIDATION_BIAS_DAYS),
                forecaster_dir=self.bundle.output_dir,
                selected_zone_ids=self.bundle.manifest["zone_ids"],
                forecast_origin=origin, model_ids=self.bundle.manifest["model_ids"],
                model_provenance=self.bundle.manifest["model_provenance"],
                dataset_fingerprint=self.data.dataset_fingerprint,
                cache_keys=self.data.cache_keys or {}, feature_manifest=self.data.feature_manifest or {},
            )
            if self.agent_ablation:
                manifest["agent_ablation"] = self.agent_ablation
                manifest["agent_roles"] = list(ABLATION_ROLES[self.agent_ablation])
            if self.rule_based_price_limit:
                manifest["rule_based_price_limit"] = self.rule_based_price_limit.label
                manifest["rule_price_lower_pct"] = self.rule_based_price_limit.lower
                manifest["rule_price_upper_pct"] = self.rule_based_price_limit.upper
            if metrics:
                manifest["sglang_metrics"] = {
                    "scope": "server",
                    "artifacts": {name: path.relative_to(self.output_dir).as_posix() for name, path in metrics.items()},
                }
            outputs = write_agent_outputs(
                output_dir=self.output_dir, reports=reports, backend=self.backend,
                agent_mode=self.agent_mode, manifest=manifest,
            )
            return {**self.bundle.outputs, **outputs, **metrics}

    async def _execute(self) -> tuple[list[dict[str, Any]], dict[str, Path]]:
        with stage_errors("precomputed_window_data"):
            cached, live, windows = partition_precomputed_contexts(
                self.bundle.contexts, load_precomputed_window_data(self.precomputed_window_data),
                backend=self.backend, agent_mode=self.agent_mode,
            )

        chain_mode = agent_chain_mode(self.agent_mode)
        reports = []
        metrics = {}
        if cached:
            with stage_errors("agent_chain"):
                cached_reports = await run_all_zone_chains(
                    cached, client=None, temperature=self.temperature,
                    heuristic_source="precomputed_window_data", chain_mode=chain_mode,
                )
                reports.extend(apply_precomputed_window_data(
                    cached_reports, windows, source_path=self.precomputed_window_data,
                ))
        if live:
            live_reports, metrics = await self._run_live(live, chain_mode)
            reports.extend(live_reports)

        with stage_errors("agent_chain"):
            by_zone = {str(report["zone_id"]): report for report in reports}
            return [by_zone[str(context["zone_id"])] for context in self.bundle.contexts], metrics

    async def _run_live(
        self, contexts: list[dict[str, Any]], chain_mode: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Path]]:
        source = f"dry-run_{self.agent_mode}" if self.dry_run else "dry-run"
        client = None
        try:
            with stage_errors("agent_chain"):
                if not self.dry_run and self.agent_ablation != "rule_based":
                    config = AgentConfig.from_file(self.config_path, model=self.model, agent_mode=self.agent_mode)
                    if not config.client_api_key:
                        raise RuntimeError(f"agent.{config.profile}.api_key is required in config.yaml, or pass --dry-run")
                    client = AgentChatClient(config)
                    await client.start_metrics(self.output_dir, context={
                        "agent_mode": self.agent_mode, "forecast_backend": self.backend,
                        **({"agent_ablation": self.agent_ablation} if self.agent_ablation else {}),
                        "forecast_origin": str(self.bundle.forecast_parameters["forecast_origin"]),
                        "dataset": Path(self.bundle.manifest["data_source"]["data_dir"]).name,
                        "dataset_fingerprint": self.data.dataset_fingerprint,
                        "zone_ids": self.bundle.manifest["zone_ids"],
                    })
                proposals = await run_all_zone_chains(
                    contexts, client=client, temperature=self.temperature, heuristic_source=source, chain_mode=chain_mode,
                    agent_ablation=self.agent_ablation, rule_based_price_limit=self.rule_based_price_limit,
                )
            with stage_errors("price_conditioned_forecast"):
                reports = await run_control_loop(
                    reports=proposals, contexts=contexts, client=client, heuristic_source=source,
                    agent_ablation=self.agent_ablation, rule_based_price_limit=self.rule_based_price_limit,
                    agent_mode=self.agent_mode, temperature=self.temperature, pipeline_data=self.data,
                    zone_load_thresholds=self.thresholds, price_change_reference=self.data.price_change_reference,
                    forecast_parameters=self.bundle.forecast_parameters, scenario_artifacts=self.bundle.scenario_artifacts,
                )
        finally:
            # Close the transport on the loop that created it, even when a retry fails.
            if client is not None:
                await client.aclose()
        if self.agent_ablation == "rule_based":
            for report in reports:
                report["pricing_policy"] = "rule_based"
                report["rule_output"] = report.pop("economist_output", {})
                report["economist_reasoning_summary"] = ""
                for trial in report["control_attempt_trace"]:
                    trial["economist_reasoning_summary"] = ""
        return reports, client.metrics_outputs if client is not None else {}
