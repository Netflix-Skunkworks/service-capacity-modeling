# Specification: Alternative instances

```
Status: draft
Date: December 2026
Author(s): Matthew Ho
```

## What am I trying to do?

Make capacity plans answer one practical question:

> When the primary instance type is unavailable, which other families can run this cluster at the same node count and launch template?

`plan_certain()` returns the same primary plans as before, and for any model that implements `same_cluster_topology_args()`, attaches an `alternative_instances` list (ordered cheapest first) to the plan's main cluster by default.

## Why did I do it this way?

### Keep the public surface small, on by default for supported models

```python
# service_capacity_modeling/interface.py
class AlternativeInstanceOptions(ExcludeUnsetModel):
    max_alternatives: int = 3       # 0..5 inclusive; 0 disables and omits from JSON
    max_cost_increase: float = 0.5  # >= 0; fraction above primary cluster cost (+50%)

class ClusterCapacity(ExcludeUnsetModel):
    alternative_instances: Sequence[Instance] = ()

# service_capacity_modeling/capacity_planner.py
class PlannerArguments(ExcludeUnsetModel):
    alternative_instances: Optional[AlternativeInstanceOptions] = Field(
        default_factory=AlternativeInstanceOptions
    )  # None or max_alternatives=0 disables

# service_capacity_modeling/models/__init__.py
class CapacityModel:
    @staticmethod
    def same_cluster_topology_args(
        cluster: ClusterCapacity,
    ) -> Optional[Dict[str, Any]]:
        return None
```

- **On by default for callers:** `plan_certain()` computes alternatives automatically whenever a model supports them. Callers can tune limits or disable them with `alternative_instances=None` or `max_alternatives=0`.
- **Model opt-in:** Models return `None` by default, so unsupported models do no extra work and omit `alternative_instances` from serialized JSON (via `ExcludeUnsetModel`). There is no `families` field because `plan_certain(..., instance_families=...)` already filters allowed families.

### Why attach alternatives per plan instead of falling back to runner-up plans?

Top-level plans from `plan_certain()` compare different **cluster shapes** (e.g. 4 larger nodes vs. 8 smaller nodes, or local NVMe vs. EBS). Once you pick a plan, you cannot fall back to plan #2 or #3 if it changes node count or storage type:

- Plan #1: **3× `c6id.4xlarge`** (local NVMe)
- Plan #2: **6× `m6id.2xlarge`** — different node count (cannot swap into a 3-node cluster without resizing)
- Plan #3: **3× `r6a.4xlarge` + gp3 EBS** — different storage layout (requires a different launch template)

To find drop-in backups *within* a chosen shape, we re-run the model on other allowed families while pinning the primary cluster's topology. A candidate qualifies if it:

- belongs to a different allowed family (`instance_families`) with the same CPU architecture (x86 stays x86, ARM stays ARM),
- lands on the exact same node count and attached drives, and
- costs at most 50% more than the primary cluster (`max_cost_increase`).

We keep the cheapest qualifying size per family (tie-breaking by name), sort cheapest first, and attach up to `max_alternatives` full `Instance` objects to every cluster of the main `cluster_type`.

#### What `same_cluster_topology_args()` does

`same_cluster_topology_args(cluster)` returns the `extra_model_arguments` that pin a replan to `cluster`'s exact topology; the planner overlays them onto the caller's `extra_model_arguments` and calls `model.capacity_plan()`.

- **Default (`None`):** Model has not opted in.
- **Count-only models (e.g. `NflxCassandraCapacityModel`):** `{"required_cluster_size": cluster.count}`.
- **Partitioned models (e.g. `NflxReadOnlyKVCapacityModel`):** `required_cluster_size`, `partitions_per_node`, and `replica_count`.

### Leave uncertain planning untouched

Uncertain `plan()` leaves alternatives unpopulated by default, and raises `ValueError` if a caller explicitly passes an enabled `PlannerArguments.alternative_instances`.

## How would I use the new code?

No extra flags are needed for opted-in models (pass `PlannerArguments(alternative_instances=...)` only to tune or disable):

```python
plan = planner.plan_certain(
    model_name="org.netflix.cassandra", region="us-east-1", desires=desires
)[0]
cluster = plan.candidate_clusters.zonal[0]
print(cluster.instance.name, "->", [i.name for i in cluster.alternative_instances])

# Disable or tighten limits:
# planner_arguments=PlannerArguments(alternative_instances=AlternativeInstanceOptions(max_alternatives=2, max_cost_increase=0.25))
```

### Example output

Each entry in `alternative_instances` is a full `Instance` object (including `annual_cost`, `drive`, `net_mbps`, `platforms`, etc. — abbreviated below):

```json
{
  "cluster_type": "cassandra",
  "count": 3,
  "annual_cost": 7707.0,
  "instance": {"name": "c6id.4xlarge", "cpu": 16, "ram_gib": 30.52, "annual_cost": 2569.0, "drive": {"name": "ephem", "size_gib": 950}},
  "attached_drives": [],
  "alternative_instances": [
    {"name": "m6id.4xlarge", "cpu": 16, "ram_gib": 61.04, "annual_cost": 3006.0, "drive": {"name": "ephem", "size_gib": 950}},
    {"name": "m6idn.4xlarge", "cpu": 16, "ram_gib": 61.04, "annual_cost": 3678.0, "drive": {"name": "ephem", "size_gib": 950}}
  ]
}
```

## Verification

- End-to-end tests in `tests/test_alternatives.py` covering default alternatives on opted-in models, caller disable (`None` / `max_alternatives=0`), opted-out model omission, read-only KV partition-layout preservation, Cassandra zonal alternatives and `instance_families` filtering, `ValueError` on explicit uncertain `plan()`, and caller-pinned node-count scaling.
- `ruff`, `mypy`, `pylint`, and `pytest` pass, with baseline snapshots unchanged on primary plans and opted-out models and populated with `alternative_instances` on opted-in models.
