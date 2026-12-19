# pylint: disable=too-many-lines
import logging
import math
import random
from decimal import Decimal
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import NamedTuple
from typing import Optional
from typing import Sequence
from typing import Set
from typing import Tuple
from typing import Union

from pydantic import BaseModel
from pydantic import Field

from service_capacity_modeling.hardware import shapes
from service_capacity_modeling.interface import AVG_ITEM_SIZE_BYTES
from service_capacity_modeling.interface import Buffer
from service_capacity_modeling.interface import BufferComponent
from service_capacity_modeling.interface import BufferIntent
from service_capacity_modeling.interface import Bottleneck
from service_capacity_modeling.interface import Buffers
from service_capacity_modeling.interface import CapacityDesires
from service_capacity_modeling.interface import CapacityPlan
from service_capacity_modeling.interface import CapacityRequirement
from service_capacity_modeling.interface import certain_float
from service_capacity_modeling.interface import certain_int
from service_capacity_modeling.interface import ClusterCapacity
from service_capacity_modeling.interface import Clusters
from service_capacity_modeling.interface import CurrentClusterCapacity
from service_capacity_modeling.interface import CurrentClusters
from service_capacity_modeling.interface import default_reference_shape
from service_capacity_modeling.interface import Drive
from service_capacity_modeling.interface import Excuse
from service_capacity_modeling.interface import Instance
from service_capacity_modeling.interface import Interval
from service_capacity_modeling.interface import NodeCountConstraint
from service_capacity_modeling.interface import RegionClusterCapacity
from service_capacity_modeling.interface import RegionContext
from service_capacity_modeling.interface import Requirements
from service_capacity_modeling.interface import ServiceCapacity
from service_capacity_modeling.interface import ZoneClusterCapacity
from service_capacity_modeling.models import utils
from service_capacity_modeling.models.headroom_strategy import HeadroomStrategy
from service_capacity_modeling.models.placement import ceil_ignoring_float_error
from service_capacity_modeling.models.placement import count_limit_not_met
from service_capacity_modeling.models.placement import cpu_to_ncu
from service_capacity_modeling.models.placement import CPURequirement
from service_capacity_modeling.models.placement import DiskRequirement
from service_capacity_modeling.models.placement import DoesNotFit
from service_capacity_modeling.models.placement import MemoryRequirement
from service_capacity_modeling.models.placement import NodeCPU
from service_capacity_modeling.models.placement import NodeDisk
from service_capacity_modeling.models.placement import NodeMemory
from service_capacity_modeling.models.placement import NodeCapacity
from service_capacity_modeling.models.placement import place
from service_capacity_modeling.models.placement import queueing_headroom
from service_capacity_modeling.models.placement import Requirement
from service_capacity_modeling.models.placement import round_zone_count
from service_capacity_modeling.models.headroom_strategy import (
    QueuingBasedHeadroomStrategy,
)

logger = logging.getLogger(__name__)

SECONDS_IN_YEAR = 31556926

EFFECTIVE_DISK_PER_NODE_GIB = "effective_disk_per_node_gib"
_ATTACHED_DRIVE_MAX_ITERATIONS = 10
ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT = 200


def upsert_params(cluster: ClusterCapacity, params: Dict[str, Any]) -> None:
    """Update or set cluster parameters on any cluster type."""
    if not params:
        return
    cluster.cluster_params = {**cluster.cluster_params, **params}


def cluster_infra_cost(
    service_type: str,
    zonal_clusters: Sequence[ClusterCapacity],
    regional_clusters: Sequence[ClusterCapacity],
    cluster_type: Optional[str] = None,
) -> Dict[str, float]:
    """Sum cluster annual_costs, optionally filtering by cluster_type."""
    if cluster_type is not None:
        zonal_clusters = [c for c in zonal_clusters if c.cluster_type == cluster_type]
        regional_clusters = [
            c for c in regional_clusters if c.cluster_type == cluster_type
        ]

    costs: Dict[str, float] = {}
    if zonal_clusters:
        costs[f"{service_type}.zonal-clusters"] = sum(
            c.annual_cost for c in zonal_clusters
        )
    if regional_clusters:
        costs[f"{service_type}.regional-clusters"] = sum(
            c.annual_cost for c in regional_clusters
        )
    return costs


# In square root staffing we have to take into account the QOS parameter
# Which is related to the probability that a user queues. On low tier clusters
# (aka critical clusters) we want a lower probability of queueing
def _QOS(tier: int) -> float:
    # Halfin-Whitt delay function
    # P(queue) ~= [1 + B * normal_cdf(B) / normal_pdf(B)] ^ -1
    #
    # P(queue) ~= 0.01
    if tier == 0:
        return 2.375
    # P(queue) ~= 0.05
    elif tier == 1:
        return 1.761
    # P(queue) ~= 0.2
    elif tier == 2:
        return 1.16
    # P(queue) ~= 0.29 ~= 0.3
    else:
        return 1


def combine_buffer_ratios(left: Optional[float], right: Optional[float]) -> float:
    """
    Strategy for how two buffers for the same component are combined.
    - Multiply two buffers by multiplying if both are not None
    """

    if left is None and right is None:
        raise ValueError("Cannot combine buffer ratios when both values are None")
    if left is None:
        assert right is not None  # MyPy
        return right
    if right is None:
        assert left is not None  # MyPy
        return left
    return left * right


def _sqrt_staffed_cores(rps: float, latency_s: float, qos: float) -> int:
    # Square root staffing
    # s = a + Q*sqrt(a)
    return math.ceil((rps * latency_s) + qos * math.sqrt(rps * latency_s))


def get_disk_size_gib(
    cluster_drive: Optional[Drive],
    instance: Instance,
) -> float:
    if cluster_drive is not None:
        return cluster_drive.size_gib or 0.0
    if instance.drive is not None:
        return instance.drive.size_gib or 0.0
    return 0.0


def get_effective_disk_per_node_gib(
    instance: Instance,
    drive: Drive,
    disk_buffer_ratio: float,
    max_local_data_per_node_gib: float = float("inf"),
    max_attached_data_per_node_gib: float = float("inf"),
) -> float:
    """Calculate usable disk for an instance while respecting per-node data limits
    and desired disk buffer ratio

    Prevents overloading nodes with too much data, which causes slow bootstrapping and
    recovery times

    Args:
        instance: The compute instance configuration
        drive: The drive configuration for the instance
        disk_buffer_ratio: Buffer ratio for operational headroom
        max_local_data_per_node_gib: Maximum data per node for local drives
        max_attached_data_per_node_gib: Maximum data per node for attached drives

    Returns:
        float: Maximum usable disk capacity per node in GiB
    """
    # TODO: @homatthew / @vrayini: Incorporate disk headroom for attached / local drives
    if instance.drive is None:
        if max_attached_data_per_node_gib == float("inf"):
            return drive.max_size_gib

        attached_disk_limit_gib = max_attached_data_per_node_gib * disk_buffer_ratio
        # Attached disks are provisioned in 100GB limits
        rounded_size = utils.next_n(attached_disk_limit_gib, n=100)
        return min(rounded_size, drive.max_size_gib)

    local_disk_limit_gib = max_local_data_per_node_gib * disk_buffer_ratio
    return min(local_disk_limit_gib, instance.drive.size_gib)


def sqrt_staffed_cores(desires: CapacityDesires) -> int:
    """Computes cores given a sqrt staffing model

    Little's Law: Concurrency = Average Rate * Average Latency
    For example: 0.1 average concurrency = 100 / second * 1 millisecond

    However, if you provision for average, when statistically unlikely traffic
    spikes happen, you will queue, creating _latency_.

    Square root staffing says to avoid that latency instead of provisioning
    average number of cores, you provision

    Cores = (Rate * Latency) + (QoS * sqrt(Rate * Latency))
    Cores = (Required cores) + (Safety margin)

    Pick higher QoS to minimize the probability of queueing. In our case we do it
    based on tier.
    """
    qos = _QOS(desires.service_tier)
    read_rps, read_lat = (
        desires.query_pattern.estimated_read_per_second.mid,
        desires.query_pattern.estimated_mean_read_latency_ms.mid / 1000.0,
    )
    write_rps, write_lat = (
        desires.query_pattern.estimated_write_per_second.mid,
        desires.query_pattern.estimated_mean_write_latency_ms.mid / 1000.0,
    )

    total_rate = read_rps + write_rps
    weighted_latency = (
        (read_rps / total_rate) * read_lat + (write_rps / total_rate) * write_lat
        if total_rate > 0
        else 0
    )
    # The alternative is to staff each workload separately, but that over
    # provisions cores as f(x) + f(y) > f(x+y) (sqrt staffing isn't linear)
    # read_cores = _sqrt_staffed_cores(read_rps, read_lat, qos)
    # write_cores = _sqrt_staffed_cores(write_rps, write_lat, qos)

    return _sqrt_staffed_cores(total_rate, weighted_latency, qos)


def normalize_cores(
    core_count: float,
    target_shape: Instance,
    reference_shape: Optional[Instance] = None,
) -> int:
    """Convert vCPUs of reference_shape to vCPUs of target_shape, rounded up.

    reference_shape is the shape being converted from; when None it is
    default_reference_shape, so core_count is in NCUs. Returns a ceiling int
    suitable for provisioning (you can't provision half a vCPU).

    Uses each shape's clock speed and IPC factor, so this is a rough
    estimate of how many target_shape vCPUs match core_count reference_shape
    vCPUs.

    Faster target → fewer cores needed; Slower target → more cores needed.

    See normalize_cores_float() for a float variant used in comparisons.
    """
    return max(
        1,
        ceil_ignoring_float_error(
            normalize_cores_float(core_count, target_shape, reference_shape)
        ),
    )


def normalize_cores_float(
    core_count: float,
    target_shape: Instance,
    reference_shape: Optional[Instance] = None,
) -> float:
    """Like normalize_cores(), but returns exact float for comparisons.

    Use this when comparing compute capacity across different instance types
    (e.g., plan comparison, property tests). The ceiling in normalize_cores()
    distorts ratios by up to ~3%, which matters for equivalence checks.

    The core_count vCPUs of reference_shape (default_reference_shape when
    None) are converted to NCUs, then divided by one target_shape vCPU's NCUs.
    """
    if reference_shape is None:
        reference_shape = default_reference_shape
    return cpu_to_ncu(core_count, reference_shape) / cpu_to_ncu(1, target_shape)


def _reserved_headroom(
    cpu: int, cpu_boost: float = 1.0, strategy: Optional[HeadroomStrategy] = None
) -> float:
    # Adjust effective cores if e.g. is enabled
    # This accounts for the reduced effectiveness of virtual cores
    effective_cpu = float(cpu) * cpu_boost

    if strategy is None:
        strategy = QueuingBasedHeadroomStrategy()  # default strategy
    return strategy.calculate_reserved_headroom(effective_cpu)


def with_effective_cpu(instance: Instance, effective_cpu: int) -> Instance:
    """Return a copy of instance with its vCPU count adjusted, preserving HT ratio.

    Callers that need to reason about a subset of an instance's vCPUs (for
    example, penalizing a wide fan-out candidate down to a smaller effective
    core count) must not change `cpu` without also scaling `cpu_cores` by the
    same ratio: doing so silently flips the `cores < cpu` hyper-threading
    signal that `cpu_headroom_target` relies on to pick the right headroom
    multiplier.
    """
    ht_ratio = instance.cores / instance.cpu
    new_cores = max(1, round(effective_cpu * ht_ratio))
    return instance.model_copy(update={"cpu": effective_cpu, "cpu_cores": new_cores})


def cpu_headroom_target(instance: Instance, buffers: Optional[Buffers] = None) -> float:
    """Determine an approximate headroom target for an instance.

    The headroom target should be the percentage of CPU that should be
    reserved for headroom to ensure sensible performance profile. In other words,
    we want to avoid queueing and just have service time.

    If buffer is None we leave the ultimate utilization_target to the caller, since
    we do not know how much operational headroom they want to leave
    (ie: success buffer). If passed, we will return the headroom for that buffer.

    For example, a response here of "headroom = 15%", means caller could
    decide with a success_buffer=1 to use a utilization_target of 85%.
    For success_buffer>1, they should target below 85% utilization.

    This is only suitable for "single-thread-like" workloads, which
    fortunately many stateless services are.

    For implementation see /notebooks/headroom-estimator.ipynb
    """

    # Physical cores(no hyper-threading) provide a performance boost.
    # For headroom, physical cores are weighted = 1.66 vs 1.0 for virtual cores.
    cpu_boost = 1.0 if instance.cores < instance.cpu else 1.0 / 0.6
    reserved_headroom = _reserved_headroom(instance.cpu, cpu_boost)
    if buffers is not None:
        cpu_ratio = buffer_for_components(
            buffers=buffers, components=[BufferComponent.cpu]
        ).ratio
        buffer_adjusted_headroom = (1.0 - reserved_headroom) / cpu_ratio
        effective_headroom = 1.0 - buffer_adjusted_headroom
        return round(effective_headroom, 2)
    else:
        return round(reserved_headroom, 2)


# When someone asks for the key, return any buffers that
# influence the component in the value
_default_buffer_fallbacks: Dict[str, List[str]] = {
    BufferComponent.cpu: [BufferComponent.compute],
    BufferComponent.network: [BufferComponent.compute],
    BufferComponent.memory: [BufferComponent.storage],
    BufferComponent.disk: [BufferComponent.storage],
}


def _expand_components(
    components: List[str],
    component_fallbacks: Optional[Dict[str, List[str]]] = None,
) -> Set[str]:
    """Expand and dedupe components to include their fallbacks

    Args:
        components: List of component names to expand
        component_fallbacks: Optional fallback mapping (uses default if None)

    Returns:
        Set of expanded component names including fallbacks
    """

    # Semantically it does not make sense to fetch buffers for the generic category
    generic_components = [c for c in components if BufferComponent.is_generic(c)]
    if generic_components:
        all_specific_components = [
            c for c in BufferComponent if BufferComponent.is_specific(c)
        ]
        raise ValueError(
            f"Only specific components allowed. Generic components found: "
            f"{', '.join(str(c) for c in generic_components)}. "
            f"Use specific components instead: "
            f"{', '.join(str(c) for c in all_specific_components)}"
        )

    if component_fallbacks is None:
        component_fallbacks = _default_buffer_fallbacks

    expanded_components = set(components)
    for component in components:
        expanded_components = expanded_components | set(
            component_fallbacks.get(component, [])
        )
    return expanded_components


def buffer_for_components(
    buffers: Buffers,
    components: List[str],
    current_capacity: Optional[CurrentClusterCapacity] = None,
    component_fallbacks: Optional[Dict[str, List[str]]] = None,
) -> Buffer:
    """Calculates buffer for a given set of components, handling fallbacks

    Typical usage would be buffer_for_components(buffers, ["cpu"]) to get the
    cpu buffer or buffer_for_components(buffers, ["disk"]) to get the disk buffer,
    but you can also do like buffer_for_components(buffers, ["compute"]) which will
    pull any compute buffers or cpu buffers.

    Returns a Buffer containing:
        ratio: the composite ratio (e.g. 2.0 for 2x combined buffer)
        components: the components that ultimately matched after applying
        source: All the component buffers that made up the composite ratio
    """
    expanded_components = _expand_components(components, component_fallbacks)

    desired = {k: v.model_copy() for k, v in buffers.desired.items()}
    if current_capacity:
        if current_capacity.cluster_instance is None:
            cluster_instance = shapes.instance(current_capacity.cluster_instance_name)
        else:
            cluster_instance = current_capacity.cluster_instance
        # TODO: use cluster instance to reverse compute the buffers
        _ = cluster_instance

    ratio = 1.0
    sources = {}
    for name, buffer in desired.items():
        if expanded_components.intersection(buffer.components):
            sources[name] = buffer
            ratio = combine_buffer_ratios(ratio, buffer.ratio)
    if not sources:
        ratio = buffers.default.ratio

    return Buffer(
        ratio=ratio, components=sorted(list(expanded_components)), sources=sources
    )


def simple_network_mbps(desires: CapacityDesires) -> int:
    """Computes network mbps with a simple model"""
    read_bytes_per_second = (
        desires.query_pattern.estimated_read_per_second.mid
        * desires.query_pattern.estimated_mean_read_size_bytes.mid
    )
    write_bytes_per_second = (
        desires.query_pattern.estimated_write_per_second.mid
        * desires.query_pattern.estimated_mean_write_size_bytes.mid
    )

    net_bytes_per_sec = read_bytes_per_second + write_bytes_per_second

    return int(max(1, math.ceil(net_bytes_per_sec / 125000)))


def network_services(
    service_type: str,
    context: RegionContext,
    desires: CapacityDesires,
    copies_per_region: int,
) -> List[ServiceCapacity]:
    """Estimate one region's share of write replication transfer costs.

    Cross-zone transfer is charged for each replica beyond the local zone.
    Cross-region transfer is divided by the number of modeled regions so adding
    the same regional plan for every region yields the fleetwide transfer cost.
    """
    result = []
    # Network transfer is for every other zone and every other region, but
    # service costs on the returned plan are scoped to the modeled region.
    num_zones = max(copies_per_region - 1, 0)
    inter_region_count = max(context.num_regions - 1, 0)
    region_count = max(context.num_regions, 1)

    # have bytes and / second
    size = desires.query_pattern.estimated_mean_write_size_bytes.mid
    wps = desires.query_pattern.estimated_write_per_second.mid
    # need gib and / year

    txfer_gib = (wps * size / (1024 * 1024 * 1024)) * (SECONDS_IN_YEAR)

    # Cross-region replication pays to move writes to each remote region.
    inter_txfer = context.services.get("net.inter.region", None)
    if inter_txfer:
        # Return this region's share: base * remote regions / total regions.
        result.append(
            ServiceCapacity(
                service_type=f"{service_type}.net.inter.region",
                annual_cost=(
                    inter_txfer.annual_cost_gib(txfer_gib)
                    * inter_region_count
                    / region_count
                ),
                service_params={
                    "txfer_gib": txfer_gib,
                    "num_regions": inter_region_count,
                },
            )
        )

    # Same-zone transfer is free; cross-zone transfer pays for each remote copy.
    intra_txfer = context.services.get("net.intra.region", None)
    if intra_txfer:
        result.append(
            ServiceCapacity(
                service_type=f"{service_type}.net.intra.region",
                annual_cost=(
                    intra_txfer.annual_cost_gib(txfer_gib)
                    * num_zones
                    * context.num_regions
                    / region_count
                ),
                service_params={
                    "txfer_gib": txfer_gib,
                    "num_zones": num_zones,
                    "num_regions": context.num_regions,
                },
            )
        )
    return result


# ---------------------------------------------------------------------------
# Stateless region
# ---------------------------------------------------------------------------


def compute_stateless_region(  # pylint: disable=too-many-positional-arguments
    instance: Instance,
    needed_cores: int,
    needed_memory_gib: float,
    needed_network_mbps: float,
    num_zones: int = 3,
) -> RegionClusterCapacity:
    """Computes a regional cluster of a stateless app

    Basically just takes into cpu, memory, and network

    returns: (count of instances, annual cost in dollars)
    """

    # Stateless apps basically just use CPU resources and network
    count = max(2, math.ceil(needed_cores / instance.cpu))

    # Now take into account the network bandwidth
    count = max(count, math.ceil(needed_network_mbps / instance.net_mbps))

    # Now take into account the needed memory
    count = max(count, math.ceil(needed_memory_gib / instance.ram_gib))

    # Try to keep zones balanced
    count = utils.next_n(count, num_zones)

    return RegionClusterCapacity(
        cluster_type="stateless-app",
        count=count,
        instance=instance,
        annual_cost=count * instance.annual_cost,
    )


# ---------------------------------------------------------------------------
# Stateful zone
# ---------------------------------------------------------------------------


def usable_memory_gib(
    instance: Instance, reserve_memory: Callable[[float], float]
) -> float:
    """RAM one node can give the datastore after reservations.

    Reservations are things like the JVM heap, sidecars, and the OS. Zero or
    less means the shape cannot host the workload at all: no node count
    satisfies a memory requirement, so callers must reject the shape rather
    than size a cluster out of it.
    """
    return instance.ram_gib - reserve_memory(instance.ram_gib)


def check_cluster_size_requirement(
    instance: Instance,
    drive: Drive,
    cluster: ClusterCapacity,
    required_cluster_size: Optional[int],
    context: Optional[Dict[str, Any]] = None,
) -> Optional[Excuse]:
    """Return a ``cluster_size`` excuse when the zone's planned count differs
    from ``required_cluster_size``, or None when it matches or is unset.

    Models raise their minimum count to the required size first, so a mismatch
    means the workload needs more nodes than required. The excuse names the
    resource that set the count when the cluster records it, and includes any
    model-specific ``context``."""
    if required_cluster_size is None or cluster.count == required_cluster_size:
        return None
    node_counts = cluster.node_count_context
    required_nodes_by_type = (
        {k.value: v for k, v in node_counts.required_nodes_by_type.items()}
        if node_counts is not None
        else {}
    )
    resource_bottleneck = (
        node_counts.resource_bottleneck.value
        if node_counts is not None and node_counts.resource_bottleneck is not None
        else "unknown"
    )
    return Excuse(
        instance=instance.name,
        drive=drive.name,
        reason=(
            f"Cluster size {cluster.count} "
            f"(resource bottleneck: {resource_bottleneck}) "
            f"!= required {required_cluster_size}"
        ),
        context={
            "computed_count": cluster.count,
            "required_cluster_size": required_cluster_size,
            "required_nodes_by_type": required_nodes_by_type,
            "resource_bottleneck": resource_bottleneck,
            **(context or {}),
        },
        bottleneck=Bottleneck.cluster_size,
    )


# pylint: disable=too-many-locals
# pylint: disable=too-many-statements
def compute_stateful_zone(  # pylint: disable=too-many-positional-arguments
    instance: Instance,
    drive: Drive,
    needed_cores: float,
    needed_disk_gib: float,
    needed_memory_gib: float,
    needed_network_mbps: float,
    # Cloud drives may need to scale for IOs, and datastores might need more
    # or less IOs for a given data size as well as space
    # Contract for disk ios is
    # (per_node_size_gib, node_count) -> (read_ios, write_ios)
    required_disk_ios: Callable[
        [float, int], Tuple[float, float]
    ] = lambda size_gib, count: (0, 0),
    # Provisioned attached-drive throughput in MiB/s, same contract as disk ios
    required_disk_throughput: Callable[[float, int], float] = lambda size_gib, count: 0,
    # Some stateful clusters have sidecars that take memory
    reserve_memory: Callable[[float], float] = lambda x: 0,
    # How much write buffer we get per instance (usually a percentage of
    # the reserved memory, e.g. for buffering writes in heap)
    write_buffer: Callable[[float], float] = lambda x: 0,
    required_write_buffer_gib: float = 0,
    # Round the raw node count to a technology-specific cluster size
    # (for example even counts, powers of two, or an existing base size).
    cluster_size: Callable[[int], int] = lambda x: x,
    min_count: int = 0,
    adjusted_disk_io_needed: float = 0.0,
    read_write_ratio: float = 0.0,
    # Maximum EBS volume size per node. Default caps at 1/3 max to leave
    # growth headroom. Models can override for clusters with known disk needs.
    max_node_disk_gib: Callable[[Drive], int] = lambda d: math.ceil(d.max_size_gib / 3),
) -> ZoneClusterCapacity:
    """Size one zone from needs in ``instance``'s cores; see size_stateful_zone."""
    cluster = size_stateful_zone(
        Requirement(
            cpu=CPURequirement(
                count=demand_from_staffed_cores(needed_cores, instance),
                reference_shape=instance,
            ),
            memory=MemoryRequirement(
                gib=needed_memory_gib, write_buffer_gib=required_write_buffer_gib
            ),
            disk=DiskRequirement(
                gib=needed_disk_gib,
                io_bytes_per_s=adjusted_disk_io_needed,
                read_fraction=read_write_ratio,
            ),
            network_mbps=needed_network_mbps,
        ),
        stateful_node_capacity(instance, reserve_memory, write_buffer),
        drive,
        required_disk_ios=required_disk_ios,
        required_disk_throughput=required_disk_throughput,
        cluster_size=cluster_size,
        min_count=min_count,
        max_node_disk_gib=max_node_disk_gib,
    )
    # Without parallelism or isolation, every requirement fits a node with
    # memory, which stateful_node_capacity ensures.
    assert isinstance(cluster, ZoneClusterCapacity), cluster
    return cluster


def demand_from_staffed_cores(cores: float, instance: Instance) -> float:
    """CPU demand from ``cores`` that already allow for queueing on ``instance``.

    Sqrt staffing and ``needed_cores`` include a queueing margin, and
    ``place`` keeps each node's queueing headroom idle on top of demand.
    Taking ``instance``'s headroom back out sizes ``instance`` as before.
    """
    return cores * (1 - queueing_headroom(instance, instance.cpu))


def stateful_node_capacity(
    instance: Instance,
    reserve_memory: Callable[[float], float] = lambda x: 0,
    write_buffer: Callable[[float], float] = lambda x: 0,
) -> NodeCapacity:
    """What one node of ``instance`` offers a stateful zone.

    Local disk counts as disk; an instance without one offers none, and the
    zone's disk goes on attached drives instead.
    """
    memory_gib = usable_memory_gib(instance, reserve_memory)
    if memory_gib <= 0:
        raise ValueError(
            f"{instance.name} reserves "
            f"{instance.ram_gib - memory_gib} GiB of its "
            f"{instance.ram_gib} GiB of RAM, leaving {memory_gib} GiB "
            "for the datastore. No node count satisfies the memory "
            "requirement, so this shape must be rejected before sizing "
            "a cluster."
        )
    local = instance.drive if _has_local_disk(instance) else None
    return NodeCapacity(
        shape=instance,
        cpu=NodeCPU(count=instance.cpu),
        memory=NodeMemory(
            gib=memory_gib, write_buffer_gib=write_buffer(instance.ram_gib)
        ),
        disk=(
            NodeDisk(
                gib=local.size_gib,
                read_bytes_per_s=_io_bytes_per_s(local, local.read_io_per_s),
                write_bytes_per_s=_io_bytes_per_s(local, local.write_io_per_s),
            )
            if local
            else NodeDisk()
        ),
        network_mbps=instance.net_mbps,
    )


def size_stateful_zone(  # pylint: disable=too-many-arguments
    requirement: Requirement,
    node: NodeCapacity,
    drive: Drive,
    *,
    # Cloud drives may need to scale for IOs, and datastores might need more
    # or less IOs for a given data size as well as space
    # Contract for disk ios is
    # (per_node_size_gib, node_count) -> (read_ios, write_ios)
    required_disk_ios: Callable[
        [float, int], Tuple[float, float]
    ] = lambda size_gib, count: (0, 0),
    # Provisioned attached-drive throughput in MiB/s, same contract as disk ios
    required_disk_throughput: Callable[[float, int], float] = lambda size_gib, count: 0,
    # Round the raw node count to a technology-specific cluster size
    # (for example even counts, powers of two, or an existing base size).
    cluster_size: Callable[[int], int] = lambda x: x,
    min_count: int = 0,
    count: Optional[int] = None,
    max_count: Optional[int] = None,
    # Maximum EBS volume size per node. Default caps at 1/3 max to leave
    # growth headroom. Models can override for clusters with known disk needs.
    max_node_disk_gib: Callable[[Drive], int] = lambda d: math.ceil(d.max_size_gib / 3),
    cluster_type: str = "stateful-cluster",
    # Model parameters reported after the per-resource node counts.
    cluster_params: Optional[Dict[str, Any]] = None,
) -> Union[ZoneClusterCapacity, DoesNotFit]:
    """Size one zone of ``node`` for an evenly divided ``requirement``.

    ``place`` counts nodes for CPU, memory, network and local disk. On a
    node without local disk, the zone's disk goes on ``drive`` volumes sized
    for the node count the other resources need. ``count`` and
    ``max_count`` are ``place``'s, held on the final count. Returns
    ``place``'s ``DoesNotFit`` when the node cannot serve the requirement or
    a count limit is not met, for the model to report as an ``Excuse``.
    """
    if requirement.partitions is not None:
        raise ValueError(
            "size_stateful_zone divides the requirement evenly; place a "
            "partitioned requirement with place()"
        )
    instance = node.shape
    on_attached_drives = node.disk.gib == 0
    placement = place(
        (
            requirement.model_copy(update={"disk": DiskRequirement()})
            if on_attached_drives
            else requirement
        ),
        node,
        cluster_size=cluster_size,
        min_count=min_count,
        count=count,
        max_count=max_count,
    )
    if isinstance(placement, DoesNotFit):
        return placement
    assert placement.node_counts is not None
    min_count = max(min_count, count or 0)

    attached_drives: List[Drive] = []
    if on_attached_drives and requirement.disk.gib > 0:
        by_type = placement.node_counts.required_nodes_by_type
        attached_drive_plan = _attached_drive_plan(
            drive=drive,
            needed_disk_gib=requirement.disk.gib,
            count_cpu=by_type[NodeCountConstraint.cpu],
            count_memory=by_type[NodeCountConstraint.memory],
            count_network=by_type[NodeCountConstraint.network],
            cluster_size=cluster_size,
            min_count=min_count,
            required_disk_ios=required_disk_ios,
            required_disk_throughput=required_disk_throughput,
            max_node_disk_gib=max_node_disk_gib,
        )
        attached_drives = attached_drive_plan.attached_drives
        placement = round_zone_count(
            count_cpu=by_type[NodeCountConstraint.cpu],
            count_memory=by_type[NodeCountConstraint.memory],
            count_network=by_type[NodeCountConstraint.network],
            count_disk_capacity=attached_drive_plan.count_disk_capacity,
            count_disk_iops=attached_drive_plan.count_disk_iops,
            cluster_size=cluster_size,
            min_count=min_count,
        )

    # Attached drives can need more nodes than place() counted.
    over = count_limit_not_met(placement, count, max_count, [instance.name])
    if over is not None:
        return over
    # Both placements above divide evenly, so each has node_counts.
    assert placement.node_counts is not None
    count = placement.node_count
    logger.debug(
        "For (cpu, memory_gib, disk_gib) = (%s, %s, %s) need (%s, %s, %s, %s)",
        requirement.cpu,
        requirement.memory.gib,
        requirement.disk.gib,
        count,
        instance.name,
        attached_drives,
        count * instance.annual_cost
        + (attached_drives[0].annual_cost * count if attached_drives else 0),
    )

    return ZoneClusterCapacity(
        cluster_type=cluster_type,
        count=count,
        instance=instance,
        attached_drives=attached_drives,
        cluster_params={
            **placement.node_counts.model_dump(mode="json"),
            **(cluster_params or {}),
        },
    )


def _has_local_disk(instance: Instance) -> bool:
    return instance.drive is not None and instance.drive.size_gib > 0


def _io_bytes_per_s(drive: Drive, io_per_s: Optional[int]) -> Optional[float]:
    """A local drive's IOPS in bytes/s, or None when it lists none."""
    if io_per_s is None:
        return None
    return float(io_per_s) * drive.block_size_kib * 1024.0


class _AttachedDrivePlanResult(NamedTuple):
    count_disk_capacity: int
    count_disk_iops: int
    attached_drives: List[Drive]


def _attached_drive_plan(  # noqa: C901
    *,
    drive: Drive,
    needed_disk_gib: float,
    count_cpu: int,
    count_memory: int,
    count_network: int,
    cluster_size: Callable[[int], int],
    min_count: int,
    required_disk_ios: Callable[[float, int], Tuple[float, float]],
    required_disk_throughput: Callable[[float, int], float],
    max_node_disk_gib: Callable[[Drive], int],
) -> _AttachedDrivePlanResult:
    preliminary_resource_count = max(count_cpu, count_memory, count_network)
    min_count = int(math.ceil(min_count))
    initial_count = max(cluster_size(preliminary_resource_count), min_count)
    max_size_gib = max_node_disk_gib(drive)

    class AttachedDriveSizing(NamedTuple):
        count_disk_capacity: int
        count_disk_iops: int
        drive_size_gib: int
        read_io: float
        write_io: float
        provisioned_io: float
        throughput: int
        next_count: int

    def sizing_for_count(node_count: int) -> AttachedDriveSizing:
        space_gib = max(1, math.ceil(needed_disk_gib / node_count))
        read_io, write_io = required_disk_ios(space_gib, node_count)
        read_io, write_io = (
            utils.next_n(read_io, n=ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT),
            utils.next_n(write_io, n=ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT),
        )
        throughput = math.ceil(required_disk_throughput(space_gib, node_count))
        # gp3 caps throughput per provisioned IOPS, so throughput demand can
        # require more IOPS than the workload's IO count.
        provisioned_io = read_io + write_io
        if drive.max_scale_throughput_per_io > 0:
            provisioned_io = max(
                provisioned_io,
                utils.next_n(
                    throughput / drive.max_scale_throughput_per_io,
                    n=ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT,
                ),
            )
        io_gib = cloud_gib_for_io(drive, provisioned_io, space_gib)
        drive_size_gib = utils.next_n(max(1, io_gib, space_gib), n=100)

        count_disk_capacity = 0
        if max_size_gib > 0:
            count_disk_capacity = max(
                math.ceil(needed_disk_gib / max_size_gib),
                math.ceil(node_count * drive_size_gib / max_size_gib),
            )
            drive_size_gib = min(drive_size_gib, int(max_size_gib))

        count_disk_iops = 0
        if provisioned_io > drive.max_io_per_s:
            count_disk_iops = math.ceil(
                node_count * (provisioned_io / drive.max_io_per_s)
            )
        if throughput > drive.max_throughput:
            count_disk_iops = max(
                count_disk_iops,
                math.ceil(node_count * throughput / drive.max_throughput),
            )

        next_count = int(
            math.ceil(
                max(
                    cluster_size(
                        max(
                            preliminary_resource_count,
                            count_disk_capacity,
                            count_disk_iops,
                        )
                    ),
                    min_count,
                )
            )
        )
        return AttachedDriveSizing(
            count_disk_capacity=count_disk_capacity,
            count_disk_iops=count_disk_iops,
            drive_size_gib=drive_size_gib,
            read_io=read_io,
            write_io=write_io,
            provisioned_io=provisioned_io,
            throughput=throughput,
            next_count=next_count,
        )

    effective_count = initial_count
    final_count = effective_count
    final_sizing: AttachedDriveSizing
    final_count_source: Optional[str] = None

    for _ in range(_ATTACHED_DRIVE_MAX_ITERATIONS):
        sizing = sizing_for_count(effective_count)
        final_count = effective_count
        final_sizing = sizing

        if sizing.next_count <= effective_count:
            break
        final_count_source = (
            "disk_iops"
            if sizing.count_disk_iops >= sizing.count_disk_capacity
            else "disk_capacity"
        )
        effective_count = sizing.next_count

    candidate_counts = sorted(
        count
        for count in {
            int(math.ceil(max(cluster_size(raw_count), min_count)))
            for raw_count in range(initial_count, effective_count + 1)
        }
        if count <= effective_count
    )
    for candidate_count in candidate_counts:
        candidate_sizing = sizing_for_count(candidate_count)
        if candidate_sizing.next_count <= candidate_count:
            final_count = candidate_count
            final_sizing = candidate_sizing
            break
        final_count_source = (
            "disk_iops"
            if candidate_sizing.count_disk_iops >= candidate_sizing.count_disk_capacity
            else "disk_capacity"
        )

    count_disk_capacity = final_sizing.count_disk_capacity
    count_disk_iops = final_sizing.count_disk_iops
    reported_count = final_sizing.next_count
    if final_count > initial_count and reported_count < final_count:
        if final_count_source == "disk_capacity":
            count_disk_capacity = final_count
        else:
            count_disk_iops = final_count

    attached_drive = drive.model_copy()
    attached_drive.size_gib = final_sizing.drive_size_gib
    attached_drive.read_io_per_s = int(round(final_sizing.read_io, 2))
    attached_drive.write_io_per_s = int(round(final_sizing.write_io, 2))
    if attached_drive.annual_cost_per_io:
        attached_drive.provisioned_io_per_s = int(final_sizing.provisioned_io)
    if final_sizing.throughput > 0:
        attached_drive.throughput = final_sizing.throughput
    return _AttachedDrivePlanResult(
        count_disk_capacity=count_disk_capacity,
        count_disk_iops=count_disk_iops,
        attached_drives=[attached_drive],
    )


# ---------------------------------------------------------------------------
# Disk math (shared with stateless models)
# ---------------------------------------------------------------------------


def gp2_gib_for_io(read_ios: float) -> int:
    return int(max(1, read_ios // 3))


def cloud_gib_for_io(drive: Drive, total_ios: float, space_gib: float) -> int:
    if drive.name == "gp2":
        return gp2_gib_for_io(total_ios)
    if drive.max_scale_io_per_s_per_gib > 0:
        return int(
            max(
                space_gib,
                math.ceil(total_ios / drive.max_scale_io_per_s_per_gib),
            )
        )
    return int(space_gib)


class WorkingSetEstimator:
    def __init__(self) -> None:
        self._cache: Dict[Any, Interval] = {}

    def working_set_percent(
        self,
        # latency distributions of the read SLOs versus the drives
        # expressed as scipy rv_continuous objects
        drive_read_latency_dist: Any,
        read_slo_latency_dist: Any,
        # what percentile of disk latency should we target for keeping in
        # memory. Not as this is _increased_ more memory will be reserved
        target_percentile: float = 0.90,
        min_working_set: float = 0.01,
    ) -> Interval:
        # random cache eviction
        if len(self._cache) >= 100:
            self._cache.pop(random.choice(tuple(self._cache.keys())))

        cache_key = (
            id(drive_read_latency_dist),
            id(read_slo_latency_dist),
            target_percentile,
        )
        # Cached because ppf in particular is _really_ slow
        if cache_key not in self._cache:
            # How fast is the drive at the target percentile
            minimum_drive_latency = drive_read_latency_dist.ppf(target_percentile)

            # How much of the read latency SLO lies below the minimum
            # drive latency. So for example if EBS's 99% is 1.7ms and we
            # 45% of our read SLO lies below that then we need at least 45%
            # of our data to be stored in memory.
            required_percent = float(read_slo_latency_dist.cdf(minimum_drive_latency))

            self._cache[cache_key] = certain_float(
                max(required_percent, min_working_set)
            )
        return self._cache[cache_key]


_working_set_estimator = WorkingSetEstimator()


def working_set_from_drive_and_slo(
    # latency distributions of the read SLOs versus the drives
    # expressed as scipy rv_continuous objects
    drive_read_latency_dist: Any,
    read_slo_latency_dist: Any,
    estimated_working_set: Optional[Interval] = None,
    # what percentile of disk latency should we target for keeping in
    # memory. Not as this is _increased_ more memory will be reserved
    target_percentile: float = 0.90,
    min_working_set: float = 0.01,
) -> Interval:
    if estimated_working_set is not None:
        return estimated_working_set

    return _working_set_estimator.working_set_percent(
        drive_read_latency_dist=drive_read_latency_dist,
        read_slo_latency_dist=read_slo_latency_dist,
        target_percentile=target_percentile,
        min_working_set=min_working_set,
    )


def item_count_from_state(
    estimated_state_size_gib: Interval,
    estimated_state_item_count: Optional[Interval] = None,
) -> Interval:
    if estimated_state_item_count is not None:
        return estimated_state_item_count

    return certain_int(
        int(estimated_state_size_gib.mid * 1024 * 1024 * 1024) // AVG_ITEM_SIZE_BYTES
    )


def _add_optional_float(
    left: Optional[float], right: Optional[float]
) -> Optional[float]:
    if left is None and right is None:
        return None
    if left is None:
        return right
    if right is None:
        return left
    return left + right


def _add_interval(left: Interval, right: Interval) -> Interval:
    return Interval(
        low=(left.low + right.low),
        mid=(left.mid + right.mid),
        high=(left.high + right.high),
        confidence=min(left.confidence, right.confidence),
        model_with=left.model_with,
        minimum_value=_add_optional_float(left.minimum_value, right.minimum_value),
        maximum_value=_add_optional_float(left.maximum_value, right.maximum_value),
    )


def _noop_zone(x: ZoneClusterCapacity) -> ZoneClusterCapacity:
    return x


def _noop_region(x: RegionClusterCapacity) -> RegionClusterCapacity:
    return x


def merge_requirements(
    left_req: Requirements,
    right_req: Requirements,
) -> Requirements:
    merged_zonal, merged_regional = [], []
    for req in list(left_req.zonal) + list(right_req.zonal):
        merged_zonal.append(req)
    for req in list(left_req.regional) + list(right_req.regional):
        merged_regional.append(req)

    merged_regrets = set(left_req.regrets) | set(right_req.regrets)

    return Requirements(
        zonal=merged_zonal, regional=merged_regional, regrets=tuple(merged_regrets)
    )


def merge_plan(
    left: Optional[CapacityPlan],
    right: Optional[CapacityPlan],
    zonal_transform: Callable[[ZoneClusterCapacity], ZoneClusterCapacity] = _noop_zone,
    regional_transform: Callable[
        [RegionClusterCapacity], RegionClusterCapacity
    ] = _noop_region,
) -> Optional[CapacityPlan]:
    if left is None or right is None:
        return None

    merged_requirements = merge_requirements(left.requirements, right.requirements)

    left_cluster = left.candidate_clusters
    right_cluster = right.candidate_clusters

    merged_annual_costs = {}
    all_sources = set(
        left_cluster.annual_costs.keys() | right_cluster.annual_costs.keys()
    )

    merged_annual_costs = {
        k: (
            left_cluster.annual_costs.get(k, Decimal(0))
            + right_cluster.annual_costs.get(k, Decimal(0))
        )
        for k in all_sources
    }

    merged_clusters = Clusters(
        annual_costs=merged_annual_costs,
        zonal=(
            [zonal_transform(z) for z in left_cluster.zonal]
            + [zonal_transform(z) for z in right_cluster.zonal]
        ),
        regional=(
            [regional_transform(z) for z in left_cluster.regional]
            + [regional_transform(z) for z in right_cluster.regional]
        ),
        services=(list(left_cluster.services) + list(right_cluster.services)),
    )
    return CapacityPlan(
        requirements=merged_requirements, candidate_clusters=merged_clusters
    )


class DerivedBuffers(BaseModel):
    scale: float = Field(default=1, gt=0)
    # When present, this is the maximum ratio of existing capacity.
    ceiling: Optional[float] = Field(
        default=None,
        gt=0,
    )
    # When present, this is the minimum ratio of existing capacity.
    floor: Optional[float] = Field(default=None, gt=0)

    @property
    def is_preserve(self) -> bool:
        """True when this policy pins the requirement to existing capacity.

        Equivalent to the old ``preserve=True`` boolean: the requirement is
        both floored and capped at 1x existing capacity with no scaling.
        """
        return self.scale == 1 and self.floor == 1 and self.ceiling == 1

    @staticmethod
    def for_components(
        buffer: Dict[str, Buffer],
        components: List[str],
        component_fallbacks: Optional[Dict[str, List[str]]] = None,
    ) -> "DerivedBuffers":
        expanded_components = _expand_components(components, component_fallbacks)

        scale = 1.0
        ceiling: Optional[float] = None
        floor: Optional[float] = None

        for bfr in buffer.values():
            if not expanded_components.intersection(bfr.components):
                continue

            if bfr.intent == BufferIntent.preserve:
                # Preserve pins both bounds to existing capacity, no scale change
                floor = max(floor or 0, 1.0)
                ceiling = min(ceiling if ceiling is not None else float("inf"), 1.0)
            elif bfr.intent in (
                BufferIntent.scale,
                BufferIntent.scale_up,
                BufferIntent.scale_down,
            ):
                scale = combine_buffer_ratios(scale, bfr.ratio)
                if bfr.intent == BufferIntent.scale_up:
                    floor = max(floor or 0, 1.0)
                elif bfr.intent == BufferIntent.scale_down:
                    ceiling = min(ceiling if ceiling is not None else float("inf"), 1.0)
            elif bfr.intent == BufferIntent.floor:
                floor = max(floor or 0, bfr.ratio)
            elif bfr.intent == BufferIntent.ceiling:
                ceiling = min(
                    ceiling if ceiling is not None else float("inf"), bfr.ratio
                )
            # desired intent: no derived policy

        if floor is not None and ceiling is not None and floor > ceiling:
            raise ValueError(
                f"Merged derived policy has floor ({floor}) > ceiling ({ceiling})"
            )

        return DerivedBuffers(scale=scale, ceiling=ceiling, floor=floor)

    def calculate_requirement(
        self,
        current_usage: float,
        existing_capacity: float,
        desired_buffer_ratio: float = 1.0,
    ) -> float:
        requirement = self.scale * current_usage * desired_buffer_ratio
        if self.ceiling is not None:
            requirement = min(requirement, self.ceiling * existing_capacity)
        if self.floor is not None:
            requirement = max(requirement, self.floor * existing_capacity)

        return requirement


class RequirementFromCurrentCapacity(BaseModel):
    current_capacity: CurrentClusterCapacity
    buffers: Buffers

    @property
    def current_instance(self) -> Instance:
        if self.current_capacity.cluster_instance is not None:
            return self.current_capacity.cluster_instance
        return shapes.instance(self.current_capacity.cluster_instance_name)

    def cpu(self, instance_candidate: Instance) -> int:
        current_cpu_util = self.current_capacity.cpu_utilization.mid / 100
        current_total_cpu = float(
            self.current_instance.cpu * self.current_capacity.cluster_instance_count.mid
        )

        derived_buffers = DerivedBuffers.for_components(
            self.buffers.derived, [BufferComponent.cpu]
        )

        # The ideal CPU% that accomodates the headroom + desired buffer, sometimes
        # referred to as the "success buffer"
        target_cpu_util = 1 - cpu_headroom_target(instance_candidate, self.buffers)
        # current_util / target_util ratio indicates CPU scaling direction:
        # > 1: scale up, < 1: scale down, = 1: no change needed
        used_cpu = (current_cpu_util / target_cpu_util) * current_total_cpu
        return math.ceil(
            # Desired buffer is omitted because the cpu_headroom already
            # includes it
            derived_buffers.calculate_requirement(
                current_usage=used_cpu,
                existing_capacity=current_total_cpu,
            )
        )

    def cpu_requirement(self) -> CPURequirement:
        """The zone's CPU in vCPUs of the current instance.

        ``count`` is current busy vCPUs times the desired CPU buffer and any
        derived scale; ``place`` leaves each candidate node its
        own queueing headroom. A derived ceiling or floor bounds the zone's
        total CPU against the current zone's, as ``cpu()`` bounds cores.
        """
        current = self.current_instance
        current_vcpus = current.cpu * self.current_capacity.cluster_instance_count.mid
        busy = self.current_capacity.cpu_utilization.mid / 100 * current_vcpus
        cpu_buffer = buffer_for_components(
            buffers=self.buffers, components=[BufferComponent.cpu]
        )
        derived = DerivedBuffers.for_components(
            self.buffers.derived, [BufferComponent.cpu]
        )
        return CPURequirement(
            count=derived.scale * busy * cpu_buffer.ratio,
            reference_shape=current,
            min_total=None if derived.floor is None else derived.floor * current_vcpus,
            max_total=(
                None if derived.ceiling is None else derived.ceiling * current_vcpus
            ),
        )

    def exact_cpu(self, instance_candidate: Instance) -> float:
        """vCPUs of instance_candidate the zone needs, unrounded.

        Busy compute times the desired CPU buffer and any derived scale,
        over the share of each candidate vCPU left after the candidate's own
        queueing headroom, then held between any derived floor and ceiling
        of the current zone's compute. Unlike ``cpu()``, nothing is rounded
        until the node count, so a zone needs the same compute on every
        shape.
        """
        current = self.current_instance
        current_ncu = cpu_to_ncu(
            current.cpu * self.current_capacity.cluster_instance_count.mid, current
        )
        busy_ncu = self.current_capacity.cpu_utilization.mid / 100 * current_ncu
        cpu_ratio = buffer_for_components(
            buffers=self.buffers, components=[BufferComponent.cpu]
        ).ratio
        derived = DerivedBuffers.for_components(
            self.buffers.derived, [BufferComponent.cpu]
        )
        ncu_per_vcpu = cpu_to_ncu(1, instance_candidate)
        usable = 1 - cpu_headroom_target(instance_candidate)
        cores = derived.scale * busy_ncu * cpu_ratio / (ncu_per_vcpu * usable)
        if derived.ceiling is not None:
            cores = min(cores, derived.ceiling * current_ncu / ncu_per_vcpu)
        if derived.floor is not None:
            cores = max(cores, derived.floor * current_ncu / ncu_per_vcpu)
        return cores

    @property
    def mem_gib(self) -> float:
        current_memory_utilization = float(
            self.current_capacity.memory_utilization_gib.mid
            * self.current_capacity.cluster_instance_count.mid
        )
        zonal_ram_allocated = float(
            self.current_instance.ram_gib
            * self.current_capacity.cluster_instance_count.mid
        )

        desired_buffer = buffer_for_components(
            buffers=self.buffers, components=[BufferComponent.memory]
        )
        derived_buffer = DerivedBuffers.for_components(
            self.buffers.derived, [BufferComponent.memory]
        )

        return derived_buffer.calculate_requirement(
            current_usage=current_memory_utilization,
            existing_capacity=zonal_ram_allocated,
            desired_buffer_ratio=desired_buffer.ratio,
        )

    @property
    def disk_gib(self) -> int:
        current_cluster_disk_util_gib = float(
            self.current_capacity.disk_utilization_gib.mid
            * self.current_capacity.cluster_instance_count.mid
        )
        current_node_disk_gib = get_disk_size_gib(
            self.current_capacity.cluster_drive, self.current_instance
        )

        zonal_disk_allocated = float(
            current_node_disk_gib * self.current_capacity.cluster_instance_count.mid
        )
        # These are the desired buffers
        disk_buffer = buffer_for_components(
            buffers=self.buffers, components=[BufferComponent.disk]
        )

        derived_buffer = DerivedBuffers.for_components(
            self.buffers.derived, [BufferComponent.disk]
        )
        required_disk = derived_buffer.calculate_requirement(
            current_usage=current_cluster_disk_util_gib,
            existing_capacity=zonal_disk_allocated,
            desired_buffer_ratio=disk_buffer.ratio,
        )
        return math.ceil(required_disk)

    @property
    def network_mbps(self) -> int:
        current_network_utilization = float(
            self.current_capacity.network_utilization_mbps.mid
            * self.current_capacity.cluster_instance_count.mid
        )
        zonal_network_allocated = float(
            self.current_instance.net_mbps
            * self.current_capacity.cluster_instance_count.mid
        )

        # These are the desired buffers
        network_buffer = buffer_for_components(
            buffers=self.buffers, components=[BufferComponent.network]
        )
        derived_buffer = DerivedBuffers.for_components(
            self.buffers.derived, [BufferComponent.network]
        )

        return math.ceil(
            derived_buffer.calculate_requirement(
                current_usage=current_network_utilization,
                existing_capacity=zonal_network_allocated,
                desired_buffer_ratio=network_buffer.ratio,
            )
        )


def zonal_requirements_from_current(
    current_cluster: CurrentClusters,
    buffers: Buffers,
    instance: Instance,
    reference_shape: Instance,
) -> CapacityRequirement:
    if current_cluster is not None and current_cluster.zonal[0] is not None:
        current_capacity: CurrentClusterCapacity = current_cluster.zonal[0]

        # Adjust the CPUs (vCPU + cores) based on generation / instance type
        requirement = RequirementFromCurrentCapacity(
            current_capacity=current_capacity,
            buffers=buffers,
        )
        normalized_cpu = ceil_ignoring_float_error(
            normalize_cores_float(
                requirement.cpu(instance),
                instance,
                reference_shape,
            )
        )

        needed_network_mbps = requirement.network_mbps
        needed_disk_gib = requirement.disk_gib
        needed_memory_gib = requirement.mem_gib

        return CapacityRequirement(
            requirement_type="zonal-capacity",
            cpu_cores=certain_int(normalized_cpu),
            mem_gib=certain_float(needed_memory_gib),
            disk_gib=certain_float(needed_disk_gib),
            network_mbps=certain_float(needed_network_mbps),
            reference_shape=reference_shape,
        )
    else:
        raise ValueError("Please check if current_cluster is populated correctly.")
