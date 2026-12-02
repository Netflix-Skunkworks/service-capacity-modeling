# Placement interface spec

This spec covers the interface in [#367](https://github.com/Netflix-Skunkworks/service-capacity-modeling/pull/367) and how the models in [#368](https://github.com/Netflix-Skunkworks/service-capacity-modeling/pull/368)–[#372](https://github.com/Netflix-Skunkworks/service-capacity-modeling/pull/372) use it. It is here for agreement before the code is reviewed. Once it merges, the code PRs are judged against it.

## Problem

Each stateful model loops over every instance type and works out CPU, memory and disk for each one separately. The requirement only exists inside that per-instance calculation, so a model can't state what a workload needs until it has picked an instance type. That has three costs:

- **One instance type per plan:** each instance is sized on its own, so nothing can say whether a mix of types, such as c7a, m7a and r7a at one size, can serve the same plan.
- **Nothing but EC2:** a container slice, or anything else that isn't an `Instance`, can't be sized.
- **No reasons:** when an instance doesn't fit, the model gets a node count or an exception, not which resource blocked it.

The interface below flips the order: state the requirement once, then place it on one node type or several.

## The interface

A model states what the workload needs once (a `Requirement`). Each candidate node states what it offers after reservations (`NodeResources`). `place()` returns how many nodes are needed, or why none fit.

```python
place(requirement, [node], cluster_size=even, min_count=2)
# -> Placement(node_count=24, node_counts=...)
# or NodeCannotServe | LimitNotMet | ShapesDoNotMix
```

### `Requirement`: what the workload needs, on no particular node

| Field | Meaning |
|---|---|
| `cpu.count` + `cpu.reference_shape` | vCPUs the workload keeps busy, on the shape they were measured on |
| `cpu.min_total` / `cpu.max_total` | Bounds on the cluster's total CPU, for example keeping a current cluster's CPU |
| `cpu.parallelism` | Fewest physical cores one node must have |
| `memory.gib`, `memory.write_buffer_gib` | Totals, divided over the nodes |
| `disk.gib`, `disk.io_bytes_per_s`, `disk.read_fraction` | Totals on local disk |
| `network_mbps` | Total |
| `isolation` | Which shapes one cluster may mix (below) |
| `partitions` | Optional. Data stored in whole partitions (below) |

### `NodeResources`: what one node offers

| Field | Meaning |
|---|---|
| `shape` | The `Instance`. Sets each vCPU's speed and physical cores, and is what a plan reports |
| `cpu.count` | vCPUs given to the workload. A container can get fewer than `shape.cpu` |
| `memory.gib`, `memory.write_buffer_gib` | After sidecar reservations |
| `disk.gib`, `disk.read_bytes_per_s`, `disk.write_bytes_per_s` | Local disk. `None` throughput means unknown and places no limit, `0` means none |
| `network_mbps` | Per node |

`stateful_node_resources(instance, reserve_memory, write_buffer)` builds this for an EC2 instance, so models don't fill it in by hand.

### Results

| Result | When |
|---|---|
| `Placement(node_count, node_counts \| layout)` | It fits. `node_counts` says how many nodes each resource asked for. `layout` says partitions per node and replicas |
| `NodeCannotServe` | A node lacks something at any count: too few physical cores, or no memory, disk, network or disk IO the requirement needs |
| `LimitNotMet` | The nodes could serve it, but not within `max_count` or at a pinned count or layout |
| `ShapesDoNotMix` | `isolation` forbids running these shapes together |

Every misfit is a `DoesNotFit` with a `reason`, the `shapes` involved and every `bottleneck`, in a fixed order. Adding one missing resource never reveals another one that was hidden. `DoesNotFit.excuse()` turns it into the model's existing `Excuse`.

## How `place()` counts nodes

### Evenly divided data (Cassandra, Kafka, EVCache, Elasticsearch)

1. Each resource asks for `ceil(total / per-node amount)` nodes.
2. **CPU** converts both sides to NCUs, where one NCU is one vCPU of `default_reference_shape`. Each node keeps its queueing headroom idle, derived from its vCPUs: 28% on 8 vCPUs, 15% on 32. Callers never set headroom.
3. The largest count is rounded by `cluster_size` (for example to even or a power of two), then raised to `min_count`.
4. `count` pins the node count and `max_count` caps it. Missing either one returns `LimitNotMet`, naming each resource that alone needs more nodes.
5. With several node types, every node takes an equal share, so the count is the most any one of them needs alone.

### Partitioned data (read-only KV)

1. As many whole partitions go on a node as fit its disk, its memory and `max_partitions_per_node`.
2. Node count = nodes per copy × replicas. Replicas are at least `min_replicas`, and more if CPU needs them.
3. The fewest nodes between `min_count` and `max_count` win. Ties go to more replicas, then denser packing.
4. `layout` pins the layout and `count` pins the node count. `cluster_size` doesn't apply.

Example: 10 partitions of 300 GiB, with 2 replicas, on 500 GiB nodes need 20 nodes, one partition each. Dividing the same 6,000 GiB evenly would ask for 12.

### `isolation`

| Value | Shapes one cluster may mix |
|---|---|
| `performance` (default) | One shape |
| `balanced` | One CPU (clock, IPC, cores per vCPU) at one vCPU count, any memory. c7a, m7a and r7a 4xlarge mix |
| `efficient` | Any |

## How models use it

- **New cluster, CPU from sqrt staffing:** those cores already include a queueing margin. The model passes `demand_from_staffed_cores(cores, instance)`, which takes that instance's headroom back out, so `place()` adding it back gives main's count.
- **Current cluster, measured CPU:** this is busy CPU already, so it goes in unchanged and `place()` adds headroom.
- **Attached drives:** `size_stateful_zone` places CPU, memory, network and local disk, then sizes EBS volumes for that node count, as `compute_stateful_zone` does today.
- **`compute_stateful_zone`** keeps its signature and becomes a wrapper over `place()`. Callers outside the stack don't change.

## No regression: what must hold

Every plan the models produce stays identical to main. These checks enforce that:

1. **Cost baselines ([#378](https://github.com/Netflix-Skunkworks/service-capacity-modeling/pull/378), merged):** 25 scenarios across every model. Each one checks total cost within 1% and the exact topology: instance, deployment, node count and attached drives per cluster. Every PR in the stack must leave `baseline_costs.json` byte-identical.
2. **Core parity:** for any core count, candidate shape and reference shape, `place()` with `demand_from_staffed_cores` returns main's `ceil(normalize_cores_float(cores, candidate, reference) / candidate.cpu)`, including exact-boundary cases.
3. **Sweep:** 198 desires × 6 models give the same plans before and after each PR. This was run outside CI, with 0 differences on all six branches.
4. **Mutation check:** removing any model's CPU conversion must fail at least one baseline scenario. Today it fails between 2 and 16 per PR.

## Out of scope

- Sending pure demand from sqrt staffing, which drops `demand_from_staffed_cores`. That changes plans and is a separate decision.
- Partitioned network, disk IO, write buffer and CPU bounds. Setting them with `partitions` raises an error.
- Choosing between candidate node types. `place()` sizes the nodes it's given, and the planner still picks.
