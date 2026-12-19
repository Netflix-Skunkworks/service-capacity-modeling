"""Explainability types for the capacity planner.

**Experimental** — this API may change.

This module contains ExplainedPlans and ExplainedUncertainPlans, types used
to explain *why* the planner rejected certain instance/drive combinations.

Core contract types (Bottleneck, Excuse) live in interface.py because they
are part of the CapacityModel.capacity_plan() return type.

Consumer usage::

    from service_capacity_modeling.capacity_planner import planner
    from service_capacity_modeling.models.plan_comparison import compare_plans

    # Rejection explanations
    explained = planner.plan_certain_explained(
        model_name="org.netflix.cassandra",
        region="us-east-1",
        desires=desires,
        extra_model_arguments=extra,
    )

    # Current-vs-recommended comparison (separate concern)
    baseline = planner.extract_baseline_plan(
        model_name="org.netflix.cassandra",
        region="us-east-1",
        desires=desires,
        extra_model_arguments=extra,
    )
    comparison = compare_plans(baseline, explained.plans[0])

    # Serialize both for downstream consumers
    explained.model_dump_json()
    comparison.model_dump_json()

    # Uncertain (stochastic) explained mode
    explained_uncertain = planner.plan_explained(
        model_name="org.netflix.cassandra",
        region="us-east-1",
        desires=desires,
        extra_model_arguments=extra,
    )
    explained_uncertain.plan          # UncertainCapacityPlan
    explained_uncertain.excuses_by_model  # deduped across all simulations
"""

from __future__ import annotations

from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Set
from typing import Tuple

from pydantic import Field

from service_capacity_modeling.interface import Bottleneck
from service_capacity_modeling.interface import CapacityDesires
from service_capacity_modeling.interface import CapacityPlan
from service_capacity_modeling.interface import CapacityRegretParameters
from service_capacity_modeling.interface import CapacityRequirement
from service_capacity_modeling.interface import ExcludeUnsetModel
from service_capacity_modeling.interface import Excuse
from service_capacity_modeling.interface import Interval
from service_capacity_modeling.interface import UncertainCapacityPlan
from service_capacity_modeling.models import CapacityModel
from service_capacity_modeling.models.common import merge_plan


# Return type of Excuse.dedupe_key(); see that method for why these fields.
_ExcuseKey = Tuple[str, str, str, Optional[Bottleneck], Tuple[str, ...]]


def deduplicate_excuses(excuses: Sequence[Excuse]) -> Sequence[Excuse]:
    """Deduplicate excuses by (instance, drive, reason, bottleneck, tags).

    The dedup key includes bottleneck and tags so excuses with the same
    instance/drive/reason but different bottleneck or tag sets are preserved
    as separate entries. When duplicate excuses have conflicting context
    dicts, the context is cleared.
    """
    seen: Set[_ExcuseKey] = set()
    result_by_key: Dict[_ExcuseKey, Excuse] = {}
    ordered_keys: List[_ExcuseKey] = []
    for exc in excuses:
        key = exc.dedupe_key()
        if key not in seen:
            seen.add(key)
            result_by_key[key] = exc.model_copy(deep=True)
            ordered_keys.append(key)
            continue
        current = result_by_key[key]
        # Sample-specific numbers can disagree. Keep the excuse, drop arbitrary detail.
        if current.context != exc.context:
            current.context = {}
    return [result_by_key[key] for key in ordered_keys]


class SampledPlan(ExcludeUnsetModel):
    desires: CapacityDesires
    plan: CapacityPlan
    regret_plan: Optional[CapacityPlan] = None


class RegretCandidate(ExcludeUnsetModel):
    """Internal regret record for one candidate sampled from one input."""

    plan: CapacityPlan
    desires: CapacityDesires
    total_regret: float


class MergedRegretCandidate(ExcludeUnsetModel):
    """Merged plan plus total regret across composed models."""

    plan: CapacityPlan
    total_regret: float


def regret_detailed(
    capacity_plans: Sequence[SampledPlan],
    regret_params: CapacityRegretParameters,
    model: CapacityModel,
) -> Sequence[RegretCandidate]:
    """Return per-candidate regret totals sorted lowest-regret first."""
    plans_by_regret: List[RegretCandidate] = []

    for proposed_sample in capacity_plans:
        total_regret = 0.0
        for optimal_sample in capacity_plans:
            components = model.regret(
                regret_params=regret_params,
                optimal_plan=optimal_sample.regret_plan or optimal_sample.plan,
                proposed_plan=proposed_sample.regret_plan or proposed_sample.plan,
            )
            total_regret += sum(components.values())

        plans_by_regret.append(
            RegretCandidate(
                plan=proposed_sample.plan,
                desires=proposed_sample.desires,
                total_regret=total_regret,
            )
        )

    plans_by_regret.sort(key=lambda candidate: candidate.total_regret)
    return plans_by_regret


def merge_plan_components(plans: Sequence[CapacityPlan]) -> CapacityPlan:
    if not plans:
        raise ValueError("Cannot merge an empty plan sequence")

    merged_plan = plans[0]
    for plan in plans[1:]:
        next_plan = merge_plan(merged_plan, plan)
        if next_plan is None:
            raise RuntimeError("Failed to merge composed capacity plans")
        merged_plan = next_plan
    return merged_plan


def merge_regret_candidates_positional(
    regret_details_by_model: Dict[str, Sequence[RegretCandidate]],
    zonal_requirements: Dict[str, Dict[str, List[Interval]]],
    regional_requirements: Dict[str, Dict[str, List[Interval]]],
) -> List[MergedRegretCandidate]:
    """Positional merge of per-model regret lists.

    Each sub-model's regret list is sorted by total regret, so position i of
    the Cassandra list is paired with position i of EVCache, etc.
    """
    model_names = list(regret_details_by_model)
    if not model_names:
        return []

    counts = {
        name: len(candidates) for name, candidates in regret_details_by_model.items()
    }
    if any(count == 0 for count in counts.values()):
        counts_description = ", ".join(
            f"{name}={count}" for name, count in sorted(counts.items())
        )
        raise RuntimeError(
            "Cannot merge composed regret candidates with invalid candidate "
            f"counts: {counts_description}"
        )

    def accumulate_requirements(plan: CapacityPlan) -> None:
        for plan_requirements, accum in (
            (plan.requirements.zonal, zonal_requirements),
            (plan.requirements.regional, regional_requirements),
        ):
            for requirement in plan_requirements:
                by_field = accum.setdefault(requirement.requirement_type, {})
                for field in sorted(CapacityRequirement.model_fields):
                    value = getattr(requirement, field)
                    if isinstance(value, Interval):
                        by_field.setdefault(field, []).append(value)

    merged: List[MergedRegretCandidate] = []
    for components in zip(*(regret_details_by_model[name] for name in model_names)):
        candidate = MergedRegretCandidate(
            plan=merge_plan_components([detail.plan for detail in components]),
            total_regret=sum(detail.total_regret for detail in components),
        )
        merged.append(candidate)
        accumulate_requirements(candidate.plan)

    return merged


class ExplainedPlans(ExcludeUnsetModel):
    """Plans + sub-model excuses.

    Structured data for programmatic consumers. Serialize with
    .model_dump() / .model_dump_json().
    """

    plans: Sequence[CapacityPlan]
    excuses_by_model: Dict[str, Sequence[Excuse]] = Field(default_factory=dict)


class ExplainedUncertainPlans(ExcludeUnsetModel):
    """Uncertain plans + sub-model excuses.

    Mirrors ExplainedPlans but wraps UncertainCapacityPlan instead
    of deterministic plans. Returned by plan_explained().
    """

    plan: UncertainCapacityPlan
    excuses_by_model: Dict[str, Sequence[Excuse]] = Field(default_factory=dict)
