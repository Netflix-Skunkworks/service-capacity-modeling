#!/usr/bin/env python3
# pylint: disable=too-many-lines
"""
Capture current cost outputs for regression testing.

This script runs capacity planning for various scenarios and captures
the cost breakdowns to use as baselines for regression tests.

Uncertain baselines intentionally exercise the planner's seeded SciPy sampling
path. SciPy's numeric fitting can converge to different beta/gamma parameters
across SciPy releases and CPU/libm builds, so test environments pin the
supported SciPy range and the writer preserves existing cost values when a
regenerated value is within the documented drift tolerance. The snapshot should
catch recommendation shape changes, not tiny platform noise.

Usage:
    python -m service_capacity_modeling.tools.capture_baseline_costs
"""

import json
import math
import os
from copy import deepcopy
from dataclasses import dataclass
from difflib import unified_diff
from itertools import islice
from pathlib import Path
from typing import Any, cast

from service_capacity_modeling.capacity_planner import planner
from service_capacity_modeling.interface import (
    AccessConsistency,
    Buffer,
    BufferComponent,
    BufferIntent,
    Buffers,
    CapacityDesires,
    certain_float,
    Drive,
    certain_int,
    ClusterCapacity,
    Consistency,
    CurrentClusters,
    CurrentZoneClusterCapacity,
    DataShape,
    GlobalConsistency,
    Interval,
    QueryPattern,
)

BASELINE_UNCERTAIN_SIMULATIONS = 16
BASELINE_UNCERTAIN_NUM_RESULTS = 3
BASELINE_UNCERTAIN_SNAPSHOT_FORMAT = "seeded-scipy-cost-preserve-v2"
BASELINE_UNCERTAIN_COST_REL_TOLERANCE = 0.01
BASELINE_UNCERTAIN_COST_ABS_TOLERANCE = 1.0
COST_KEYS = frozenset(("annual_cost", "total_annual_cost", "instance_cost"))
BASELINE_UNCERTAIN_SNAPSHOT_NOTE = (
    "Uses the planner's seeded SciPy uncertainty sampling. When regenerating "
    "an existing snapshot, cost values are serialized to cents and values "
    "within 1% or $1 are preserved because scipy.optimize distribution fitting "
    "can produce output drift across SciPy releases and CPU/libm builds. "
    "Least-regret sampled plans with the same recommendation shape are also "
    "preserved, because the representative sampled desire can drift while the "
    "recommended topology does not. The test environments pin the supported "
    "SciPy range; widen it only with an intentional baseline refresh. Set "
    "SCM_BASELINE_PRESERVE_COSTS=0 for a fresh rewrite."
)


@dataclass
class CostPreservationStats:
    preserved: int = 0
    exceeded: int = 0
    least_regret_plans_preserved: int = 0
    max_abs_delta: float = 0.0
    max_rel_delta: float = 0.0
    max_delta_path: str = ""

    def record(
        self, path: str, actual: float, existing: float, preserved: bool
    ) -> None:
        abs_delta = abs(actual - existing)
        rel_delta = abs_delta / max(abs(existing), 1.0)
        if preserved:
            self.preserved += 1
        else:
            self.exceeded += 1
        if abs_delta > self.max_abs_delta:
            self.max_abs_delta = abs_delta
            self.max_rel_delta = rel_delta
            self.max_delta_path = path


def _is_number(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool)


def _is_cost_key(key: str) -> bool:
    return key in COST_KEYS or key == "annual_costs"


def _round_cost(value: Any) -> float:
    return round(float(value), 2)


def _round_cost_leaves(value: Any, cost_context: bool = False) -> Any:
    if _is_number(value) and cost_context:
        return _round_cost(value)
    if isinstance(value, list):
        return [_round_cost_leaves(item, cost_context) for item in value]
    if isinstance(value, dict):
        return {
            key: _round_cost_leaves(item, cost_context or _is_cost_key(key))
            for key, item in value.items()
        }
    return value


def _preserve_existing_cost(
    actual: float,
    existing: Any,
    path: str,
    stats: CostPreservationStats,
) -> float:
    if not isinstance(existing, (float, int)):
        return actual
    existing_float = float(existing)
    preserved = math.isclose(
        actual,
        existing_float,
        rel_tol=BASELINE_UNCERTAIN_COST_REL_TOLERANCE,
        abs_tol=BASELINE_UNCERTAIN_COST_ABS_TOLERANCE,
    )
    stats.record(path, actual, existing_float, preserved)
    if preserved:
        return existing
    return actual


def _preserve_existing_costs(
    actual: Any,
    existing: Any,
    stats: CostPreservationStats,
    path: str = "$",
    cost_context: bool = False,
) -> Any:
    if _is_number(actual) and cost_context:
        return _preserve_existing_cost(float(actual), existing, path, stats)

    if isinstance(actual, list) and isinstance(existing, list):
        if len(actual) != len(existing):
            return actual
        return [
            _preserve_existing_costs(
                actual_item,
                existing_item,
                stats,
                f"{path}[{idx}]",
                cost_context,
            )
            for idx, (actual_item, existing_item) in enumerate(zip(actual, existing))
        ]

    if isinstance(actual, dict) and isinstance(existing, dict):
        if set(actual) != set(existing):
            return actual
        return {
            key: _preserve_existing_costs(
                value,
                existing[key],
                stats,
                f"{path}.{key}",
                cost_context or _is_cost_key(key),
            )
            for key, value in actual.items()
        }

    return actual


def _load_existing_uncertain_results(path: Path) -> dict[str, dict[str, Any]]:
    if os.environ.get("SCM_BASELINE_PRESERVE_COSTS", "1") == "0" or not path.exists():
        return {}
    with open(path, encoding="utf-8") as existing_file:
        existing_results = json.load(existing_file)
    return {
        result["scenario"]: result
        for result in existing_results
        if isinstance(result, dict) and "scenario" in result
    }


def _cluster_recommendation_shape(cluster: dict[str, Any]) -> dict[str, Any]:
    return {
        "attached_drives": cluster.get("attached_drives", []),
        "cluster_type": cluster.get("cluster_type"),
        "count": cluster.get("count"),
        "deployment": cluster.get("deployment"),
        "instance": cluster.get("instance"),
    }


def _candidate_recommendation_shape(candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "annual_cost_keys": sorted(candidate.get("annual_costs", {})),
        "clusters": [
            _cluster_recommendation_shape(cluster)
            for cluster in candidate.get("clusters", [])
        ],
    }


def _preserve_existing_least_regret_shapes(
    actual: dict[str, Any],
    existing: dict[str, Any],
    stats: CostPreservationStats,
) -> dict[str, Any]:
    actual_plans = actual.get("least_regret")
    existing_plans = existing.get("least_regret")
    if (
        not isinstance(actual_plans, list)
        or not isinstance(existing_plans, list)
        or len(actual_plans) != len(existing_plans)
    ):
        return actual

    stabilized_plans = []
    stabilized = False
    for actual_plan, existing_plan in zip(actual_plans, existing_plans):
        if (
            isinstance(actual_plan, dict)
            and isinstance(existing_plan, dict)
            and actual_plan != existing_plan
            and _candidate_recommendation_shape(actual_plan)
            == _candidate_recommendation_shape(existing_plan)
        ):
            stabilized_plans.append(deepcopy(existing_plan))
            stats.least_regret_plans_preserved += 1
            stabilized = True
        else:
            stabilized_plans.append(actual_plan)

    if not stabilized:
        return actual

    result = dict(actual)
    result["least_regret"] = stabilized_plans
    return result


def _stabilize_uncertain_results(
    actual_results: list[dict[str, Any]],
    existing_results: dict[str, dict[str, Any]],
    stats: CostPreservationStats,
) -> list[dict[str, Any]]:
    if not existing_results:
        return actual_results

    stable_results = []
    for result in actual_results:
        existing_result = existing_results.get(result["scenario"], {})
        result = _preserve_existing_least_regret_shapes(result, existing_result, stats)
        stable_results.append(
            _preserve_existing_costs(
                result,
                existing_result,
                stats,
                f"$.{result['scenario']}",
            )
        )
    return stable_results


def _print_text_diff_preview(old_text: str, new_text: str, path: Path) -> None:
    diff_lines = unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        fromfile=f"{path} before",
        tofile=f"{path} after",
        lineterm="",
    )
    preview = list(islice(diff_lines, 80))
    if preview:
        print("  Diff preview:")
        for line in preview:
            print(f"    {line}")


def _write_json_snapshot(path: Path, data: Any) -> bool:
    old_text = path.read_text(encoding="utf-8") if path.exists() else None
    new_text = json.dumps(data, indent=2, sort_keys=True) + "\n"

    if old_text == new_text:
        return False

    path.write_text(new_text, encoding="utf-8")
    print(f"Snapshot changed: {path}")
    if old_text is not None:
        _print_text_diff_preview(old_text, new_text, path)
    return True


def _print_cost_preservation_summary(stats: CostPreservationStats) -> None:
    if (
        stats.preserved == 0
        and stats.exceeded == 0
        and stats.least_regret_plans_preserved == 0
    ):
        return
    if stats.least_regret_plans_preserved:
        print(
            "Uncertain least-regret preservation: "
            f"preserved {stats.least_regret_plans_preserved} sampled plan(s) "
            "with unchanged recommendation shape."
        )
    print(
        "Uncertain cost preservation: "
        f"preserved {stats.preserved} cost value(s), "
        f"left {stats.exceeded} beyond tolerance."
    )
    if stats.max_delta_path:
        print(
            "  Largest regenerated cost drift: "
            f"${stats.max_abs_delta:,.2f} ({stats.max_rel_delta:.4%}) at "
            f"{stats.max_delta_path}"
        )


def _format_cluster(cluster: ClusterCapacity, deployment: str) -> dict[str, Any]:
    """Format a single cluster's details."""
    info: dict[str, Any] = {
        "cluster_type": cluster.cluster_type,
        "deployment": deployment,
        "instance": cluster.instance.name,
        "count": cluster.count,
        "annual_cost": float(cluster.annual_cost),
    }

    # Add attached drives if present
    if cluster.attached_drives:
        drives = []
        for drive in cluster.attached_drives:
            size_gib = int(drive.size_gib) if drive.size_gib else 0
            drives.append(f"{drive.name} : {size_gib}GB")
        info["attached_drives"] = sorted(drives)

    # Add cluster_params if present (e.g., replica_count, partitions_per_node)
    if cluster.cluster_params:
        params = dict(sorted(cluster.cluster_params.items()))
        disk_io = params.get("evcache.disk_io")
        if disk_io is not None and disk_io["source"] == "requests":
            # Sampled request rates drift across SciPy platforms. Keep the
            # resulting IO constraint and policy, plus all explicit observations.
            params["evcache.disk_io"] = {
                key: value for key, value in disk_io.items() if key != "observation"
            }
        info["cluster_params"] = _round_cost_leaves(params)

    if cluster.alternative_instances:
        info["alternative_instances"] = [
            alt.name for alt in cluster.alternative_instances
        ]

    return cast(dict[str, Any], _round_cost_leaves(info))


def _capture_candidate(candidate: Any) -> dict[str, Any]:
    """Serialize a candidate cluster set into a stable regression snapshot."""
    cluster_details = []
    for zonal_cluster in candidate.zonal:
        cluster_details.append(_format_cluster(zonal_cluster, "zonal"))
    for regional_cluster in candidate.regional:
        cluster_details.append(_format_cluster(regional_cluster, "regional"))

    return cast(
        dict[str, Any],
        _round_cost_leaves(
            {
                "total_annual_cost": float(candidate.total_annual_cost),
                "clusters": cluster_details,
                "annual_costs": dict(
                    sorted((k, float(v)) for k, v in candidate.annual_costs.items())
                ),
            },
        ),
    )


def _capture_plan_sequence(plans: Any) -> list[dict[str, Any]]:
    return [_capture_candidate(plan.candidate_clusters) for plan in plans]


def _capture_error(
    scenario_name: str,
    error: Exception,
    model_name: str,
    region: str,
    desires: CapacityDesires,
) -> dict[str, Any]:
    return {
        "error": str(error),
        "scenario": scenario_name,
        "model": model_name,
        "region": region,
        "service_tier": desires.service_tier,
    }


def capture_costs(
    model_name: str,
    region: str,
    desires: CapacityDesires,
    extra_args: dict[str, Any] | None = None,
    scenario_name: str = "",
) -> dict[str, Any]:
    """Capture all cost breakdown for a planning scenario."""
    try:
        cap_plans = planner.plan_certain(
            model_name=model_name,
            region=region,
            desires=desires,
            num_results=1,
            extra_model_arguments=extra_args or {},
        )

        if not cap_plans:
            return {"error": "No capacity plans generated", "scenario": scenario_name}

        result = {
            "scenario": scenario_name,
            "model": model_name,
            "region": region,
            "service_tier": desires.service_tier,
        }
        result.update(_capture_candidate(cap_plans[0].candidate_clusters))
        return result
    except (ValueError, KeyError, AttributeError) as e:
        return _capture_error(scenario_name, e, model_name, region, desires)


def capture_uncertain(  # pylint: disable=too-many-positional-arguments
    model_name: str,
    region: str,
    desires: CapacityDesires,
    extra_args: dict[str, Any] | None = None,
    scenario_name: str = "",
    simulations: int = BASELINE_UNCERTAIN_SIMULATIONS,
    num_results: int = BASELINE_UNCERTAIN_NUM_RESULTS,
) -> dict[str, Any]:
    """Capture a compact snapshot from the stochastic planner."""
    try:
        cap_plan = planner.plan(
            model_name=model_name,
            region=region,
            desires=desires,
            simulations=simulations,
            num_results=num_results,
            extra_model_arguments=extra_args or {},
        )
        return {
            "scenario": scenario_name,
            "model": model_name,
            "region": region,
            "service_tier": desires.service_tier,
            "simulations": simulations,
            "num_results": num_results,
            "snapshot_format": BASELINE_UNCERTAIN_SNAPSHOT_FORMAT,
            "snapshot_note": BASELINE_UNCERTAIN_SNAPSHOT_NOTE,
            "least_regret": _capture_plan_sequence(cap_plan.least_regret),
            "mean": _capture_plan_sequence(cap_plan.mean),
            "percentiles": {
                str(percentile): _capture_plan_sequence(plans)
                for percentile, plans in sorted(cap_plan.percentiles.items())
            },
        }
    except (ValueError, KeyError, AttributeError) as e:
        return _capture_error(scenario_name, e, model_name, region, desires)


# Define test scenarios for each service
# Each scenario: (model_name, region, desires, extra_args, scenario_name)
scenarios: list[tuple[str, str, CapacityDesires, dict[str, Any] | None, str]] = []

# RDS scenarios
rds_small = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(200),
        estimated_write_per_second=certain_int(100),
        estimated_mean_read_latency_ms=certain_float(10),
        estimated_mean_write_latency_ms=certain_float(10),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(50),
    ),
)

rds_tier3 = CapacityDesires(
    service_tier=3,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(200),
        estimated_write_per_second=certain_int(100),
        estimated_mean_read_latency_ms=certain_float(20),
        estimated_mean_write_latency_ms=certain_float(20),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(200),
    ),
)

scenarios.extend(
    [
        ("org.netflix.rds", "us-east-1", rds_small, None, "rds_small_tier1"),
        ("org.netflix.rds", "us-east-1", rds_tier3, None, "rds_tier3"),
    ]
)

# Aurora scenarios
aurora_small = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(100),
        estimated_write_per_second=certain_int(100),
        estimated_mean_read_latency_ms=certain_float(10),
        estimated_mean_write_latency_ms=certain_float(10),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(50),
    ),
)

aurora_tier3 = CapacityDesires(
    service_tier=3,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(200),
        estimated_write_per_second=certain_int(100),
        estimated_mean_read_latency_ms=certain_float(10),
        estimated_mean_write_latency_ms=certain_float(10),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(200),
    ),
)

scenarios.extend(
    [
        ("org.netflix.aurora", "us-east-1", aurora_small, None, "aurora_small_tier1"),
        ("org.netflix.aurora", "us-east-1", aurora_tier3, None, "aurora_tier3"),
    ]
)

# Cassandra scenarios
cassandra_small_high_qps = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(100_000),
        estimated_write_per_second=certain_int(100_000),
        estimated_mean_read_latency_ms=certain_float(0.5),
        estimated_mean_write_latency_ms=certain_float(0.4),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(10),
    ),
)

cassandra_high_writes = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(10_000),
        estimated_write_per_second=certain_int(500_000),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(300),
    ),
)

scenarios.extend(
    [
        (
            "org.netflix.cassandra",
            "us-east-1",
            cassandra_small_high_qps,
            {"require_local_disks": True},
            "cassandra_small_high_qps_local",
        ),
        (
            "org.netflix.cassandra",
            "us-east-1",
            cassandra_high_writes,
            {"require_local_disks": False, "copies_per_region": 2},
            "cassandra_high_writes_ebs",
        ),
    ]
)

# Cassandra vertical scaling baseline — unconstrained instance sizing
# Documents which instances the planner prefers for a typical workload
cassandra_vertical_baseline = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(350_000),
        estimated_write_per_second=certain_int(30_000),
        estimated_mean_read_latency_ms=certain_float(0.8),
        estimated_mean_write_latency_ms=certain_float(0.5),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(500),
        estimated_compression_ratio=Interval(low=1, mid=1, high=1, confidence=1),
    ),
)

scenarios.append(
    (
        "org.netflix.cassandra",
        "us-east-1",
        cassandra_vertical_baseline,
        {"require_local_disks": False},
        "cassandra_vertical_baseline",
    )
)

# Cassandra timeseries — large write-heavy EBS cluster.
# Anonymized from a production cluster with ~200 TiB state, 64 nodes/zone.
# Key: NO memory_utilization_gib — the legacy model must infer working set
# from drive latency and read SLO alone, which overestimates memory needs
# and produces zero results for large archival clusters.
cassandra_timeseries_ebs = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=Interval(
            low=120_000, mid=240_000, high=480_000, confidence=0.98
        ),
        estimated_write_per_second=Interval(
            low=340_000, mid=680_000, high=1_000_000, confidence=0.98
        ),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=Interval(
            low=180_000, mid=200_000, high=220_000, confidence=0.98
        ),
        estimated_compression_ratio=certain_float(1.0),
    ),
    current_clusters=CurrentClusters(
        zonal=[
            CurrentZoneClusterCapacity(
                cluster_instance_name="r6a.4xlarge",
                cluster_drive=Drive(
                    name="gp3",
                    drive_type="attached-ssd",
                    size_gib=5600,
                ),
                cluster_instance_count=certain_int(64),
                cpu_utilization=Interval(low=5, mid=15, high=45, confidence=1),
                disk_utilization_gib=certain_float(3000),
                network_utilization_mbps=certain_float(50),
            ),
        ]
        * 3
    ),
    # Existing cluster: don't inflate observed disk by the model's storage buffer.
    buffers=Buffers(
        derived={
            "storage": Buffer(
                ratio=1.0,
                intent=BufferIntent.scale_down,
                components=[BufferComponent.storage],
            ),
        },
    ),
)

scenarios.append(
    (
        "org.netflix.cassandra",
        "us-east-1",
        cassandra_timeseries_ebs,
        {
            "require_local_disks": False,
            # The current fleet already has 64 nodes per zone. Leave room for
            # IOPS headroom to recommend growth instead of suppressing the plan.
            "max_regional_size": 384,
        },
        "cassandra_timeseries_ebs",
    )
)

# Cassandra KV dense — read-heavy lookup workload on small EBS instances.
# 50 TiB state served from a hot subset, 32 r6a.2xlarge nodes/zone.
# Exercises the page cache cap on small instances where memory easily becomes
# the bottleneck: the cap requires ~1024 GiB total page cache but disk/CPU
# only need ~9 nodes. Soft memory should reduce from ~24 → ~9 nodes.
cassandra_kv_dense_ebs = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=Interval(
            low=100_000, mid=200_000, high=400_000, confidence=0.98
        ),
        estimated_write_per_second=Interval(
            low=10_000, mid=20_000, high=40_000, confidence=0.98
        ),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=Interval(
            low=40_000, mid=50_000, high=60_000, confidence=0.98
        ),
        estimated_compression_ratio=certain_float(1.0),
    ),
    current_clusters=CurrentClusters(
        zonal=[
            CurrentZoneClusterCapacity(
                cluster_instance_name="r6a.2xlarge",
                cluster_drive=Drive(
                    name="gp3",
                    drive_type="attached-ssd",
                    size_gib=2400,
                ),
                cluster_instance_count=certain_int(32),
                cpu_utilization=Interval(low=8, mid=20, high=50, confidence=1),
                disk_utilization_gib=certain_float(1500),
                network_utilization_mbps=certain_float(30),
            ),
        ]
        * 3
    ),
    buffers=Buffers(
        derived={
            "storage": Buffer(
                ratio=1.0,
                intent=BufferIntent.scale_down,
                components=[BufferComponent.storage],
            ),
        },
    ),
)

scenarios.append(
    (
        "org.netflix.cassandra",
        "us-east-1",
        cassandra_kv_dense_ebs,
        {
            "require_local_disks": False,
            "require_attached_disks": True,
        },
        "cassandra_kv_dense_ebs",
    )
)

# Cassandra KV compact — small lookup workload on 2xlarge EBS instances.
# 20 TiB state, 16 r6a.2xlarge nodes/zone, light read traffic.
# Most extreme memory-bound case: page cache cap requires ~512 GiB total
# but disk/CPU only need ~4 nodes. Soft memory should reduce from ~12 → ~4.
cassandra_kv_compact_ebs = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=Interval(
            low=50_000, mid=100_000, high=200_000, confidence=0.98
        ),
        estimated_write_per_second=Interval(
            low=2_500, mid=5_000, high=10_000, confidence=0.98
        ),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=Interval(
            low=16_000, mid=20_000, high=24_000, confidence=0.98
        ),
        estimated_compression_ratio=certain_float(1.0),
    ),
    current_clusters=CurrentClusters(
        zonal=[
            CurrentZoneClusterCapacity(
                cluster_instance_name="r6a.2xlarge",
                cluster_drive=Drive(
                    name="gp3",
                    drive_type="attached-ssd",
                    size_gib=1800,
                ),
                cluster_instance_count=certain_int(16),
                cpu_utilization=Interval(low=5, mid=12, high=35, confidence=1),
                disk_utilization_gib=certain_float(1200),
                network_utilization_mbps=certain_float(15),
            ),
        ]
        * 3
    ),
    buffers=Buffers(
        derived={
            "storage": Buffer(
                ratio=1.0,
                intent=BufferIntent.scale_down,
                components=[BufferComponent.storage],
            ),
        },
    ),
)

scenarios.append(
    (
        "org.netflix.cassandra",
        "us-east-1",
        cassandra_kv_compact_ebs,
        {
            "require_local_disks": False,
            "require_attached_disks": True,
        },
        "cassandra_kv_compact_ebs",
    )
)

# Cassandra EBS with IOPS evidence — the model overestimates this cluster's
# IO count, and the deployed 64 r7a.4xlarge nodes/zone peak at 8,000 IOPS.
# Calibration scales IOPS and throughput down together; uncalibrated
# throughput would exceed the 1,000 MiB/s cap and add nodes.
cassandra_ebs_calibrated = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(3_000_000),
        estimated_write_per_second=certain_int(300_000),
    ),
    data_shape=DataShape(estimated_state_size_gib=certain_int(70_000)),
    current_clusters=CurrentClusters(
        zonal=[
            CurrentZoneClusterCapacity(
                cluster_instance_name="r7a.4xlarge",
                cluster_drive=Drive(
                    name="gp3",
                    drive_type="attached-ssd",
                    size_gib=1200,
                ),
                cluster_instance_count=certain_int(64),
                cpu_utilization=certain_float(20),
                disk_utilization_gib=certain_float(900),
                network_utilization_mbps=certain_float(100),
            ),
        ]
        * 3
    ),
)

scenarios.append(
    (
        "org.netflix.cassandra",
        "us-east-1",
        cassandra_ebs_calibrated,
        {
            "require_local_disks": False,
            "require_attached_disks": True,
            "cluster_size_mode": "unrestricted",
            "ebs_iops_evidence": {
                "peak_iops_per_node": 8_000,
                "configured_iops_per_node": 16_000,
                "observed_regional_workload": {
                    "read_per_second": 3_000_000,
                    "write_per_second": 300_000,
                    "mean_read_size_bytes": 1024,
                    "mean_write_size_bytes": 256,
                },
            },
        },
        "cassandra_ebs_calibrated",
    )
)

# Kafka scenarios - Kafka uses throughput-based sizing via write_size
# 100 MiB/s throughput with 2 consumers, 1 producer
throughput = 100 * 1024 * 1024  # 100 MiB/s
kafka_throughput = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=Interval(low=1, mid=2, high=2, confidence=0.98),
        estimated_write_per_second=Interval(low=1, mid=1, high=1, confidence=0.98),
        estimated_mean_write_size_bytes=Interval(
            low=throughput, mid=throughput, high=throughput * 2, confidence=0.98
        ),
    ),
)

# 500 MiB/s high-throughput Kafka — exercises EBS volume sizing in
# compute_stateful_zone to guard against regressions in max_node_disk_gib.
high_throughput = 500 * 1024 * 1024  # 500 MiB/s
kafka_high_throughput = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=Interval(low=2, mid=4, high=6, confidence=0.98),
        estimated_write_per_second=Interval(low=1, mid=1, high=1, confidence=0.98),
        estimated_mean_write_size_bytes=Interval(
            low=high_throughput,
            mid=high_throughput,
            high=high_throughput * 2,
            confidence=0.98,
        ),
    ),
)

scenarios.extend(
    [
        (
            "org.netflix.kafka",
            "us-east-1",
            kafka_throughput,
            {"require_local_disks": False},
            "kafka_100mib_throughput",
        ),
        (
            "org.netflix.kafka",
            "us-east-1",
            kafka_high_throughput,
            {"require_local_disks": False},
            "kafka_500mib_throughput",
        ),
    ]
)

# Elasticsearch scenarios span a small data tier, a large memory-heavy tier,
# and a CPU-bound tier sized by its sqrt-staffed cores.
elasticsearch_small = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(estimated_read_per_second=certain_int(10_000)),
    data_shape=DataShape(estimated_state_size_gib=certain_int(200)),
)
elasticsearch_medium = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(estimated_read_per_second=certain_int(10_000)),
    data_shape=DataShape(estimated_state_size_gib=certain_int(1024)),
)
elasticsearch_high_rps = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(estimated_read_per_second=certain_int(50_000)),
    data_shape=DataShape(estimated_state_size_gib=certain_int(8 * 1024)),
)
elasticsearch_large = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(estimated_read_per_second=certain_int(20_000)),
    data_shape=DataShape(estimated_state_size_gib=certain_int(32 * 1024)),
)
elasticsearch_cpu_bound = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(200_000),
        estimated_write_per_second=certain_int(20_000),
    ),
    data_shape=DataShape(estimated_state_size_gib=certain_int(50)),
)

scenarios.extend(
    [
        (
            "org.netflix.elasticsearch",
            "us-east-1",
            desires,
            None,
            name,
        )
        for desires, name in (
            (elasticsearch_small, "elasticsearch_200gib_10k_rps"),
            (elasticsearch_medium, "elasticsearch_1tib_10k_rps"),
            (elasticsearch_high_rps, "elasticsearch_8tib_50k_rps"),
            (elasticsearch_large, "elasticsearch_32tib_20k_rps"),
            (elasticsearch_cpu_bound, "elasticsearch_cpu_bound_200k_rps"),
        )
    ]
)

# Existing Elasticsearch clusters as callers describe them for a resize: the
# entered data size plus each zone's data-node shape, peak busy CPU and disk
# used per node. Measured disk is already compressed and holds every copy, so
# compression is 1 and the three default copies fill the measured disk.
scenarios.extend(
    [
        (
            "org.netflix.elasticsearch",
            "us-east-1",
            CapacityDesires(
                service_tier=1,
                data_shape=DataShape(
                    estimated_state_size_gib=certain_int(
                        nodes_per_zone * disk_gib_per_node
                    ),
                    estimated_compression_ratio=certain_float(1),
                ),
                current_clusters=CurrentClusters(
                    zonal=[
                        CurrentZoneClusterCapacity(
                            cluster_type="elasticsearch-data",
                            cluster_instance_name=instance_name,
                            cluster_instance_count=certain_int(nodes_per_zone),
                            cpu_utilization=certain_float(cpu_percent),
                            disk_utilization_gib=certain_float(disk_gib_per_node),
                        )
                    ]
                    * 3
                ),
            ),
            None,
            name,
        )
        for name, instance_name, nodes_per_zone, cpu_percent, disk_gib_per_node in (
            ("elasticsearch_existing_cpu_bound", "i4i.4xlarge", 10, 45, 1000),
            ("elasticsearch_existing_overprovisioned", "i4i.4xlarge", 10, 15, 1000),
            ("elasticsearch_existing_disk_bound", "i3en.2xlarge", 6, 8, 3000),
            # Much more RAM per GiB of data than a disk-dense family offers
            ("elasticsearch_existing_ram_dense", "r6id.8xlarge", 20, 5, 300),
            # More data nodes per zone than the model's default regional cap
            ("elasticsearch_existing_over_zone_cap", "i4i.2xlarge", 50, 20, 900),
        )
    ]
)

# EVCache scenarios
# Tiny EVCache - new cluster with a two-node minimum per zone
evcache_tiny = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(1_000),
        estimated_write_per_second=certain_int(100),
        estimated_mean_read_latency_ms=certain_float(1.0),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(1),
        estimated_state_item_count=Interval(
            low=10_000, mid=100_000, high=200_000, confidence=0.98
        ),
    ),
)

evcache_small = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(100_000),
        estimated_write_per_second=certain_int(10_000),
        estimated_mean_read_latency_ms=certain_float(1.0),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(10),
        estimated_state_item_count=Interval(
            low=1_000_000, mid=10_000_000, high=20_000_000, confidence=0.98
        ),
    ),
)

evcache_large = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(500_000),
        estimated_write_per_second=certain_int(50_000),
        estimated_mean_read_latency_ms=certain_float(1.0),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(500),
        estimated_state_item_count=Interval(
            low=10_000_000, mid=100_000_000, high=200_000_000, confidence=0.98
        ),
    ),
)

scenarios.extend(
    [
        (
            "org.netflix.evcache",
            "us-east-1",
            evcache_tiny,
            {"cross_region_replication": "none"},
            "evcache_tiny_minimum_nodes",
        ),
        (
            "org.netflix.evcache",
            "us-east-1",
            evcache_small,
            {"cross_region_replication": "none"},
            "evcache_small_no_replication",
        ),
        (
            "org.netflix.evcache",
            "us-east-1",
            evcache_large,
            {"cross_region_replication": "sets", "copies_per_region": 2},
            "evcache_large_with_replication",
        ),
    ]
)

# Key-Value scenarios (composite: Cassandra + EVCache)
# Uses evcache_large desires with eventual consistency to enable caching layer
kv_with_cache = evcache_large.model_copy(deep=True)
kv_with_cache.query_pattern.access_consistency = GlobalConsistency(
    same_region=Consistency(target_consistency=AccessConsistency.eventual),
    cross_region=Consistency(target_consistency=AccessConsistency.best_effort),
)

scenarios.extend(
    [
        (
            "org.netflix.key-value",
            "us-east-1",
            kv_with_cache,
            None,
            "kv_with_cache",
        ),
    ]
)

# Read-Only KV scenarios (partition-aware algorithm)
# Large dataset with many partitions
read_only_kv_large = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(20_000),
        estimated_mean_read_latency_ms=certain_float(2.0),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(48_000),
    ),
)

# Medium dataset
read_only_kv_medium = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(20_000),
        estimated_mean_read_latency_ms=certain_float(2.0),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(1397),
    ),
)

# Small dataset
read_only_kv_small = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(17_000),
        estimated_mean_read_latency_ms=certain_float(2.0),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(60),
    ),
)

scenarios.extend(
    [
        (
            "org.netflix.read-only-kv",
            "us-east-1",
            read_only_kv_large,
            {"total_num_partitions": 512, "min_replica_count": 4},
            "read_only_kv_large",
        ),
        (
            "org.netflix.read-only-kv",
            "us-east-1",
            read_only_kv_medium,
            {"total_num_partitions": 8, "min_replica_count": 3},
            "read_only_kv_medium",
        ),
        (
            "org.netflix.read-only-kv",
            "us-east-1",
            read_only_kv_small,
            {"total_num_partitions": 16, "min_replica_count": 4},
            "read_only_kv_small",
        ),
    ]
)

# Export as dict for tests to import (single source of truth)
SCENARIOS: dict[str, dict[str, Any]] = {
    name: {
        "model": model,
        "region": region,
        "desires": desires,
        "extra_args": extra_args,
    }
    for model, region, desires, extra_args, name in scenarios
}

UNCERTAIN_SCENARIOS: dict[str, dict[str, Any]] = {
    # Uncertain snapshots exercise sampling stability, not the default Cassandra
    # cluster-size mode. Certain snapshots own the unrestricted topology changes.
    "cassandra_timeseries_ebs": {
        **SCENARIOS["cassandra_timeseries_ebs"],
        "extra_args": {
            **(SCENARIOS["cassandra_timeseries_ebs"]["extra_args"] or {}),
            "cluster_size_mode": "doubling",
        },
    },
    "kafka_100mib_throughput": SCENARIOS["kafka_100mib_throughput"],
    "kv_with_cache": {
        **SCENARIOS["kv_with_cache"],
        "extra_args": {
            **(SCENARIOS["kv_with_cache"]["extra_args"] or {}),
            "cluster_size_mode": "doubling",
        },
    },
}

if __name__ == "__main__":
    # Capture all scenarios
    results = []
    for model, region, desires, extra_args, scenario_name in scenarios:
        print(f"Capturing: {scenario_name}...")
        result = capture_costs(model, region, desires, extra_args, scenario_name)
        results.append(result)

        if "error" in result:
            print(f"  ERROR: {result['error']}")
        else:
            print(f"  Total cost: ${result['total_annual_cost']:,.2f}")
            print(f"  Cost breakdown: {list(result['annual_costs'].keys())}")

    uncertain_results = []
    print(
        "\nCapturing uncertain baselines with seeded SciPy sampling. "
        "Costs are serialized to cents; existing snapshot costs within 1% "
        "or $1 are preserved while writing to avoid platform-specific noise "
        "from scipy.optimize distribution fitting. Least-regret sampled plans "
        "with unchanged recommendation shape are preserved for the same reason. "
        "The tested SciPy range is pinned to avoid optimizer-version churn. Set "
        "SCM_BASELINE_PRESERVE_COSTS=0 for a fresh rewrite."
    )
    for scenario_name, scenario in UNCERTAIN_SCENARIOS.items():
        print(f"Capturing uncertain: {scenario_name}...")
        result = capture_uncertain(
            model_name=scenario["model"],
            region=scenario["region"],
            desires=scenario["desires"],
            extra_args=scenario["extra_args"],
            scenario_name=scenario_name,
        )
        uncertain_results.append(result)
        if "error" in result:
            print(f"  ERROR: {result['error']}")
        else:
            print(
                "  Least regret families: "
                + ", ".join(
                    p["clusters"][0]["instance"]
                    for p in result["least_regret"]
                    if p["clusters"]
                )
            )

    # Save regression snapshots
    output_dir = Path(__file__).parent / "data"
    output_file = output_dir / "baseline_costs.json"
    _write_json_snapshot(output_file, results)

    uncertain_output_file = output_dir / "baseline_uncertain.json"
    cost_preservation_stats = CostPreservationStats()
    uncertain_results = _stabilize_uncertain_results(
        uncertain_results,
        _load_existing_uncertain_results(uncertain_output_file),
        cost_preservation_stats,
    )
    _print_cost_preservation_summary(cost_preservation_stats)
    _write_json_snapshot(uncertain_output_file, uncertain_results)

    print(f"\nResults saved to: {output_file}")
    success_count = len([r for r in results if "error" not in r])
    print(f"Total scenarios captured: {success_count}/{len(results)}")
    uncertain_success_count = len([r for r in uncertain_results if "error" not in r])
    print(f"Uncertain results saved to: {uncertain_output_file}")
    print(
        f"Total uncertain scenarios captured: "
        f"{uncertain_success_count}/{len(uncertain_results)}"
    )
