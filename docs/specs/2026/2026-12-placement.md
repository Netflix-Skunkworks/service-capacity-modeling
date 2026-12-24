# Specification: Shape-free placement (`place()`)

```
Status: draft
Date: December 2026
Author(s): Matthew Ho
```

## What am I trying to do?

Make capacity models answer one practical question:

> Given total workload demand and one candidate node's capacity, how many nodes fit the requirement, or why doesn't it fit?

Stateful models currently calculate CPU, memory, disk, and node count inside a loop over the EC2 catalog. This spec adds a `place()` function that separates total workload demand (`Requirement`) from one candidate host's capacity (`NodeCapacity`), so a central planner can size any EC2 instance or fractional container slice without changing existing plans or baseline snapshots.

## Why did I do it this way?

### Keep the interface cleanly split: demand vs. single-node capacity

```python
# service_capacity_modeling/models/placement.py
def place(
    requirement: Requirement,               # total buffered demand (no queueing headroom)
    node: NodeCapacity,                     # one candidate host or container slice
    *,
    cluster_size: Optional[Callable[[int], int]] = None,
    min_count: int = 0,
    max_count: Optional[int] = None,
    count: Optional[int] = None,
    layout: Optional[Layout] = None,
) -> Union[Placement, NodeCannotServe, LimitNotMet]: ...

# service_capacity_modeling/models/common.py
stateful_node_capacity(instance, reserve_memory=..., write_buffer=...) -> NodeCapacity
size_stateful_zone(requirement, node, drive, ...) -> Union[ZoneClusterCapacity, DoesNotFit]
```

The group covers one zone for zonal models or one region for regional partitioned models; the caller controls spread across failure domains.

### Requirement is total buffered demand, not per-node

Callers multiply raw observed utilization by workload buffers before building `Requirement`, and never add per-node queueing headroom: `place()` reserves each candidate node's queueing headroom automatically.

`Requirement.cpu.count` is buffered busy vCPUs (`>= 0`) measured on `reference_shape: Instance`. `reference_shape` is only the measurement unit, not the target host; `place()` converts both sides to internal normalized compute units (NCUs). Optional `cpu.parallelism` (`>= 0`) sets minimum physical cores per node. Optional `cpu.min_total` and `cpu.max_total` bound total provisioned CPU using full node CPU before queueing headroom; the floor wins on conflict, and the ceiling applies only to CPU.

Optional evenly divided demand includes `memory.gib`, `memory.write_buffer_gib`, `disk.gib`, `disk.io_bytes_per_s`, `disk.read_fraction` (`0..1` inclusive), and `network_mbps`. Callers that only constrain CPU and disk omit `memory` (all optional fields default to `0`).

For indivisible whole-partition workloads (such as read-only key-value stores), `partitions` carries `count`, `disk_gib_per_partition`, optional `memory_gib_per_partition`, `min_replicas`, and optional `max_partitions_per_node`. Combining `partitions` with evenly divided totals, CPU bounds, or `cluster_size` raises `ValueError`.

### NodeCapacity is per-node supply after reservations

`NodeCapacity` describes what **one** candidate host supplies after OS and sidecar reservations. Its `shape: Instance` provides CPU clock, IPC scale, and physical-core ratio. `cpu.count` (`> 0`) can be smaller than `shape.cpu` for a container slice. It also carries per-node `memory.gib`, `memory.write_buffer_gib`, `disk.gib`, optional `disk.read_bytes_per_s` and `disk.write_bytes_per_s`, and `network_mbps`.

### Report every blocking bottleneck together

- **Evenly divided:** `place()` computes `ceil(demand / per_node_capacity)` per resource (avoiding spurious extra nodes from floating-point noise on exact CPU speed ratios), takes the max, applies optional `cluster_size` rounding, and raises to `min_count` (default `0`). `max_count=None` and `count=None` leave the count unbounded and unpinned.
- **Partitioned:** `place()` searches whole-partition packing densities bounded by disk, memory, and `max_partitions_per_node`. Among layouts meeting `min_replicas` and inclusive count bounds, it picks fewest nodes, then more replicas, then denser packing. Passing `layout` pins the layout.
- **Results:** `Placement` returns `node_count` plus `node_counts` (evenly divided) or `layout` (partitioned). `DoesNotFit` returns `NodeCannotServe` (any-count failure) or `LimitNotMet` (`max_count` or pin failure) with `reason`, `shapes`, all blocking `bottlenecks` in deterministic order, and `.excuse(instance, drive)`.

### Roll out incrementally and defer multi-shape isolation

`size_stateful_zone` delegates node sizing to `place()`, then sizes attached EBS drives; `compute_stateful_zone` stays a thin wrapper, and `demand_from_staffed_cores` bridges legacy square-root-staffed cores so existing single-shape plans match the last release.

TODO (future work): workload isolation and mixed-shape clusters. `place()` uses one scalar CPU clock/IPC factor per node and sizes one shape at a time. Once the hardware catalog adds per-family core-consistency metadata, a follow-up will cover `performance`, `balanced`, and `efficient` classes (turbo variance, noisy neighbors, PSI queueing) and mixed-shape clusters.

## How would I use the new code?

```python
requirement = Requirement(
    cpu=CPURequirement(count=72, reference_shape=r6id_4xl),
    disk=DiskRequirement(gib=2_000),  # memory/network optional
)
ec2_result = place(requirement, stateful_node_capacity(i4i_2xl))
slice_result = place(
    requirement,
    NodeCapacity(shape=i4i_2xl, cpu=NodeCPU(count=4), memory=NodeMemory(gib=32), disk=NodeDisk(gib=500)),
)
```

### Example output

```json
{
  "node_count": 13,
  "node_counts": {
    "required_nodes_by_type": {
      "cpu": 13, "memory": 0, "network": 0,
      "disk_capacity": 2, "disk_iops": 0,
      "cluster_size": 13, "min_count": 0
    },
    "resource_bottleneck": "cpu"
  },
  "layout": null
}
```

## Verification

- Unit-test evenly divided demand and whole-partition placement (replication, packing tie-breakers, `count`/`max_count`/`layout` pins, container slices, exact CPU speed-ratio rounding, and `min_total`/`max_total` bounds).
- Assert `DoesNotFit` reports every blocking bottleneck in deterministic order.
- Compare baseline snapshots before and after each model migration and require zero diff.
