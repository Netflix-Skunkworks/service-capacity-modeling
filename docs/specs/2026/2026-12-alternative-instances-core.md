# Specification: Alternative instances

```
Status: draft
Date: December 2026
Author(s): Matthew Ho
```

## What am I trying to do?

Make capacity plans answer one practical question:

> When the primary instance type is unavailable, which other families can run this cluster at the same node count and launch template?

`plan_certain()` continues to return the same primary plans and baseline snapshots. Callers that opt in via `PlannerArguments.alternative_instances` receive an `alternative_instances` list on each opted-in model's main cluster, ordered cheapest first.

## Why did I do it this way?

### Keep the public surface small and opt-in

```python
# service_capacity_modeling/interface.py
class AlternativeInstanceOptions(ExcludeUnsetModel):
    max_alternatives: int = 3       # 0..5 inclusive; 0 disables and omits from JSON
    max_cost_increase: float = 0.5  # >= 0; fraction above primary cluster cost (+50%)

class ClusterCapacity(ExcludeUnsetModel):
    alternative_instances: Sequence[Instance] = ()

# service_capacity_modeling/capacity_planner.py
class PlannerArguments(ExcludeUnsetModel):
    alternative_instances: Optional[AlternativeInstanceOptions] = None  # None = disabled

# service_capacity_modeling/models/__init__.py
class CapacityModel:
    @staticmethod
    def same_cluster_topology_args(
        cluster: ClusterCapacity,
    ) -> Optional[Dict[str, Any]]:
        return None
```

Both callers and models opt in explicitly so existing JSON payloads, latency, and models do not change by surprise:

- **Caller opt-in:** `PlannerArguments.alternative_instances` defaults to `None` (disabled). Callers that want backup instance types pass `AlternativeInstanceOptions()`.
- **Model opt-in:** `CapacityModel.same_cluster_topology_args()` returns `None` by default. A model returns no alternatives until its owner implements `same_cluster_topology_args()`.

`ClusterCapacity` inherits from `ExcludeUnsetModel`, so clusters with no alternatives leave `alternative_instances` unset and omitted from serialized JSON. There is no `families` field on `AlternativeInstanceOptions` because `plan_certain(..., instance_families=...)` already filters the candidate families.

### Replan through the model instead of guessing from hardware specs

You cannot tell from a hardware table alone whether one instance family can safely replace another: each datastore has its own memory floors, drive rules, and partition layout.

After `plan_certain()` picks a winning plan, we re-run the model on other allowed families while holding the cluster topology fixed. An instance type qualifies as a backup if it:

- belongs to a different allowed family (within `plan_certain(..., instance_families=...)`),
- uses the same CPU architecture (x86 stays x86, ARM stays ARM),
- lands on the exact same node count and attached drives, and
- costs at most 50% more than the primary cluster (configurable via `max_cost_increase`).

We keep the cheapest qualifying size per family (tie-breaking by name), sort them cheapest first, and attach up to `max_alternatives` (default 3) to every cluster of the main `cluster_type`.

#### What `same_cluster_topology_args()` does

`same_cluster_topology_args(cluster)` tells the planner which `extra_model_arguments` pin a candidate replan to the exact topology of `cluster`. The planner overlays those arguments onto the caller's `extra_model_arguments` and calls `model.capacity_plan()` on each candidate instance type.

- **Default (`None`):** The model has not opted in; no alternatives are computed.
- **Count-only models (for example, `NflxCassandraCapacityModel`):** Return `{"required_cluster_size": cluster.count}` to hold the per-zone node count fixed.
- **Partitioned models (for example, `NflxReadOnlyKVCapacityModel`):** Return node count plus layout keys (`required_cluster_size`, `partitions_per_node`, `replica_count`) so backup instances hold the exact same partition layout.

### Leave uncertain planning untouched

Uncertain `plan()` leaves alternatives unpopulated and raises `ValueError` if `PlannerArguments.alternative_instances` is set.

## How would I use the new code?

Pass `PlannerArguments(alternative_instances=AlternativeInstanceOptions())` to `plan_certain(...)`:

```python
plan = planner.plan_certain(
    model_name="org.netflix.cassandra",
    region="us-east-1",
    desires=desires,
    planner_arguments=PlannerArguments(
        alternative_instances=AlternativeInstanceOptions()
    ),
)[0]

cluster = plan.candidate_clusters.zonal[0]
print(cluster.instance.name, "->", [i.name for i in cluster.alternative_instances])
```

### Example output

```json
{
  "cluster_type": "cassandra",
  "count": 3,
  "annual_cost": 7707.0,
  "instance": {"name": "c6id.4xlarge", "cpu": 16, "ram_gib": 30.52},
  "attached_drives": [],
  "alternative_instances": [
    {"name": "m6id.4xlarge", "cpu": 16, "ram_gib": 61.04},
    {"name": "m6idn.4xlarge", "cpu": 16, "ram_gib": 61.04}
  ]
}
```

## Verification

- End-to-end tests in `tests/test_alternatives.py` covering default opt-in omission, opted-out model omission, read-only KV partition-layout preservation, Cassandra zonal alternatives and `instance_families` filtering, `ValueError` on uncertain `plan()`, and caller-pinned node-count scaling.
- `mypy`, `pylint`, `black`, and `pytest` with zero baseline snapshot diffs.
