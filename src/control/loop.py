from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.agents.chains import retry_zone_prices, run_zone_chain
from src.agents.usage import (
    CONTROL_AGENT_USAGE_KEY,
    cache_usage_fields,
    cumulative_global_agent_usage,
    token_total_summary,
)
from src.config.agent import RulePriceLimit, agent_chain_mode
from src.control.feedback import build_retry_context, merge_failed_window_revision
from src.control.policy import STRESS_LEVELS
from src.control.pricing import (
    attach_price_change_diagnostics,
    final_price_action_label,
    window_key,
)
from src.control.scenario import (
    apply_price_conditioned_baseline_forecasts,
    attach_price_conditioned_baselines,
)
from src.control.scoring import assess_control_report, schedule_score
from src.control.trace import (
    build_global_agent_round_usage,
    control_attempt_snapshot,
    cumulative_zone_agent_usage,
    retry_proposal_phase,
)
from src.control.windows import max_stress_level, optional_number
from src.forecast.artifact import NativeForecasterArtifact
from src.forecast.parameters import forecast_runtime_parameters


MAX_CONTROL_ATTEMPTS = 3


def original_schedule(report, context):
    reason = "R0: keep the original hourly energy prices."
    windows = []
    for source in context["pricing_windows_3h"]:
        w = dict(source)
        price = optional_number(w.get("mean_energy_price"))
        w.update(suggested_price_shift_pct=0.0, action_label=final_price_action_label(0),
                 predicted_energy_price=price, proposed_energy_price=price,
                 price_valid=price is not None and price >= 0, price_rationale=reason)
        windows.append(w)
    base = {k: report.get(k) for k in ("zone_id", "category", "predicted_load_kwh",
            "predicted_peak_kwh", "grid_stress_level", "predicted_change_pct")}
    base.update(price_change_windows_3h=windows, suggested_price_shift_pct=0.0,
                source="original_price_schedule", agent_reasoning=reason, price_rationale=reason,
                action_label=final_price_action_label(0), economist_reasoning_summary=reason,
                economist_output={"reasoning_summary": reason}, selected_attempt=0)
    base = attach_price_conditioned_baselines(base, windows, backend="baseline")
    for w in base["price_change_windows_3h"]:
        w["price_conditioned_baseline_source"] = "original_hourly_price_forecast"
    return assess_control_report(base, attempt=0)


Report = dict[str, Any]
WindowKeys = set[tuple[str, str]]
RetryJob = tuple[dict[str, Any], Report, WindowKeys]


@dataclass
class _ZoneControl:
    """The accepted schedule is the parent; the last trial may have been rejected."""

    context: dict[str, Any]
    best: Report
    candidate: Report
    usage: list[dict[str, Any]]
    phase: str = "initial"
    revised_keys: WindowKeys = field(default_factory=set)
    trace: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def start(cls, context: dict[str, Any], report: Report, reference: Any) -> _ZoneControl:
        baseline = attach_price_change_diagnostics(original_schedule(report, context), reference)
        initial = copy.deepcopy(report)
        calls = initial.get("agent_call_usage")
        return cls(context, baseline, initial, calls if isinstance(calls, list) else [])

    def assess(self, conditioned: Report, attempt: int) -> dict[str, Any]:
        report = assess_control_report(conditioned, attempt=attempt)
        parent_attempt = self.best["selected_attempt"]
        parent_windows = self.best["price_change_windows_3h"]
        for window, old in zip(report["price_change_windows_3h"], parent_windows, strict=True):
            delta = (optional_number(window.get("suggested_price_shift_pct")) or 0) - old["suggested_price_shift_pct"]
            stress = old["price_conditioned_load_stress_level"]
            window["direction_deviation"] = (
                delta >= 0 if stress in STRESS_LEVELS[:2] else
                delta <= 0 if stress in STRESS_LEVELS[3:] else delta != 0
            )
        snapshot = control_attempt_snapshot(
            report, attempt,
            previous_snapshot=self.trace[parent_attempt - 1] if parent_attempt else {"windows": parent_windows},
            revised_keys=self.revised_keys, agent_call_usage=self.usage, proposal_phase=self.phase,
            triggered_by_attempt=attempt - 1 if attempt > 1 else None,
        )
        score = schedule_score(report["price_change_windows_3h"])
        prior_score = schedule_score(parent_windows)
        reason = None
        if score is None:
            reason = "incomplete_or_invalid"
        elif prior_score is not None and score >= prior_score:
            reason = "no_improvement_over_accepted"
        else:
            self.best = dict(report, selected_attempt=attempt)
        snapshot.update(
            parent_attempt=parent_attempt, accepted=reason is None,
            selected_attempt=self.best["selected_attempt"], rejection_reason=reason,
        )
        self.trace.append(snapshot)
        return snapshot["agent_usage"]

    def retry_job(self) -> RetryJob:
        failed = {
            window_key(window) for window in self.best.get("price_change_windows_3h") or []
            if not window.get("control_success")
        }
        context = build_retry_context(
            self.context, self.best, last_trial=self.trace[-1],
            previous_trial=self.trace[-2] if len(self.trace) > 1 else None, replace_forecast=True,
        )
        return context, self.best, failed

    def next_proposal(self, revision: tuple[Report, WindowKeys] | None, agent_mode: str) -> None:
        if revision is None:
            # Frozen prices still take part in the next reforecast, without another call.
            self.candidate, self.usage, self.revised_keys, self.phase = self.best, [], set(), "frozen"
            return
        report, keys = revision
        self.candidate = merge_failed_window_revision(self.best, report, keys)
        calls = report.get("agent_call_usage")
        self.usage = calls if isinstance(calls, list) else []
        self.revised_keys = keys
        self.phase = retry_proposal_phase(agent_mode)


async def run_control_loop(
    *,
    reports: list[dict[str, Any]],
    contexts: list[dict[str, Any]],
    client: Any,
    heuristic_source: str,
    agent_mode: str,
    temperature: float,
    pipeline_data: Any,
    zone_load_thresholds: pd.DataFrame,
    price_change_reference: Any,
    forecast_parameters: dict[str, Any],
    scenario_artifacts: dict[str, NativeForecasterArtifact],
    agent_ablation: str | None = None,
    rule_based_price_limit: RulePriceLimit | None = None,
) -> list[dict[str, Any]]:
    """Run at most three forecast-validated price proposals."""

    contexts_by_zone = {str(context["zone_id"]): context for context in contexts}
    zones = {
        str(report["zone_id"]): _ZoneControl.start(contexts_by_zone[str(report["zone_id"])], report, price_change_reference)
        for report in reports
    }
    agent_round_usage = []
    for attempt in range(1, MAX_CONTROL_ATTEMPTS + 1):
        conditioned = apply_price_conditioned_baseline_forecasts(
            reports=[attach_price_change_diagnostics(state.candidate, price_change_reference) for state in zones.values()],
            contexts=[state.context for state in zones.values()],
            pipeline_data=pipeline_data, zone_load_thresholds=zone_load_thresholds,
            scenario_artifacts=scenario_artifacts, **forecast_runtime_parameters(forecast_parameters),
        )
        by_zone = {str(report["zone_id"]): report for report in conditioned}
        usage = []
        for zone, state in zones.items():
            calls = state.assess(by_zone[zone], attempt)
            usage.append({"zone_id": zone, **calls})
        agent_round_usage.append(build_global_agent_round_usage(
            attempt=attempt, zone_usage=usage,
            proposal_phase="initial" if attempt == 1 else retry_proposal_phase(agent_mode),
            triggered_by_attempt=attempt - 1 if attempt > 1 else None,
        ))
        if attempt == MAX_CONTROL_ATTEMPTS:
            break
        jobs = [state.retry_job() for state in zones.values() if state.best.get("control_status") != "success"]
        if not jobs:
            break
        revisions = await revise_control_reports(
            jobs, client=client, temperature=temperature, heuristic_source=heuristic_source, agent_mode=agent_mode,
            agent_ablation=agent_ablation, rule_based_price_limit=rule_based_price_limit,
        )
        revised = {str(report["zone_id"]): (report, keys) for report, keys in revisions}
        for zone, state in zones.items():
            state.next_proposal(revised.get(zone), agent_mode)

    totals = cumulative_global_agent_usage(agent_round_usage)
    return [_finalize(state.best, state.trace, agent_round_usage, totals) for state in zones.values()]


def _finalize(
    report: Report, trace: list[dict[str, Any]], agent_round_usage: list[dict[str, Any]],
    global_cumulative_usage: dict[str, Any],
) -> Report:
    updated = dict(report)
    updated.pop("_conditioned_hourly", None)
    updated["control_attempt_trace"] = trace
    updated["attempts_used"] = len(trace)
    final_windows = updated.get("price_change_windows_3h") or []
    selected_loads = [optional_number(w.get("price_conditioned_baseline_load_kwh")) for w in final_windows]
    updated["selected_forecast_total_kwh"] = (
        sum(selected_loads) if selected_loads and all(v is not None for v in selected_loads) else None
    )
    updated["selected_grid_stress"] = max_stress_level([
        w.get("price_conditioned_load_stress_level") for w in final_windows
    ]) if updated["selected_forecast_total_kwh"] is not None else None
    success = final_windows and all(window.get("control_success") for window in final_windows)
    updated["control_status"] = "success" if success else "fail"
    cumulative_usage, cumulative_calls = cumulative_zone_agent_usage(trace)
    updated["agent_cumulative_usage"] = cumulative_usage
    updated["agent_call_usage"] = cumulative_calls
    updated["agent_invoked"] = cumulative_usage["agent_invoked"]
    updated["agent_call_count"] = cumulative_usage["agent_call_count"]
    updated["agent_prompt_tokens"] = cumulative_usage["prompt_tokens"]
    updated["agent_completion_tokens"] = cumulative_usage[
        "completion_tokens"
    ]
    updated["agent_total_tokens"] = cumulative_usage["total_tokens"]
    updated["agent_token_usage_complete"] = cumulative_usage[
        "token_usage_complete"
    ]
    updated.update({f"agent_{key}": value for key, value in cache_usage_fields(cumulative_usage).items()})
    updated["agent_token_totals"] = token_total_summary(cumulative_usage)
    updated[CONTROL_AGENT_USAGE_KEY] = {
        "agent_round_usage": agent_round_usage,
        "agent_cumulative_usage": global_cumulative_usage,
        "agent_token_totals": token_total_summary(global_cumulative_usage),
    }
    return updated


async def revise_control_reports(
    jobs: list[RetryJob],
    *,
    client: Any,
    temperature: float,
    heuristic_source: str,
    agent_mode: str,
    agent_ablation: str | None = None,
    rule_based_price_limit: RulePriceLimit | None = None,
) -> list[tuple[Report, WindowKeys]]:
    async def revise(
        context: dict[str, Any],
        previous: dict[str, Any],
        failed_keys: WindowKeys,
    ) -> tuple[Report, WindowKeys]:
        if agent_mode in {
            "multi_agent_full_retry",
            "multi_agent_discussion_3rounds",
            "single_agent_full_retry",
        }:
            revision = await run_zone_chain(
                context,
                client=client,
                temperature=temperature,
                heuristic_source=heuristic_source,
                chain_mode=agent_chain_mode(agent_mode),
                agent_ablation=agent_ablation,
                rule_based_price_limit=rule_based_price_limit,
            )
        else:
            revision = await retry_zone_prices(
                context,
                previous,
                client=client,
                temperature=temperature,
                single_agent=agent_mode == "single_agent_price_retry",
                heuristic_source=heuristic_source,
            )
        return revision, failed_keys

    return await asyncio.gather(
        *(revise(context, previous, failed_keys) for context, previous, failed_keys in jobs)
    )
