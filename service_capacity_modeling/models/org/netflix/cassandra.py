# pylint: disable=too-many-lines
import logging
import math
from decimal import Decimal
from functools import lru_cache
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Literal
from typing import Optional
from typing import Sequence
from typing import Set
from typing import Tuple
from typing import Union

from pydantic import BaseModel
from pydantic import Field
from pydantic import model_validator

from service_capacity_modeling.enum_utils import enum_docstrings
from service_capacity_modeling.enum_utils import StrEnum
from service_capacity_modeling.interface import AccessConsistency
from service_capacity_modeling.interface import AccessPattern
from service_capacity_modeling.interface import Buffer
from service_capacity_modeling.interface import BufferComponent
from service_capacity_modeling.interface import Buffers
from service_capacity_modeling.interface import CapacityDesires
from service_capacity_modeling.interface import CapacityPlan
from service_capacity_modeling.interface import CapacityRegretParameters
from service_capacity_modeling.interface import CapacityRequirement
from service_capacity_modeling.interface import certain_float
from service_capacity_modeling.interface import certain_int
from service_capacity_modeling.interface import Clusters
from service_capacity_modeling.interface import Consistency
from service_capacity_modeling.interface import ClusterCapacity
from service_capacity_modeling.interface import CurrentClusterCapacity
from service_capacity_modeling.interface import DataShape
from service_capacity_modeling.interface import Drive
from service_capacity_modeling.interface import DriveType
from service_capacity_modeling.interface import Bottleneck
from service_capacity_modeling.interface import Excuse
from service_capacity_modeling.interface import FixedInterval
from service_capacity_modeling.interface import GlobalConsistency
from service_capacity_modeling.interface import Instance
from service_capacity_modeling.interface import normalized_aws_size
from service_capacity_modeling.interface import Interval
from service_capacity_modeling.interface import QueryPattern
from service_capacity_modeling.interface import RegionContext
from service_capacity_modeling.interface import Requirements
from service_capacity_modeling.interface import ServiceCapacity
from service_capacity_modeling.interface import ZoneClusterCapacity
from service_capacity_modeling.models import CapacityModel
from service_capacity_modeling.models import CostAwareModel
from service_capacity_modeling.models import RANK_PENALTIES
from service_capacity_modeling.models.common import buffer_for_components
from service_capacity_modeling.models.common import (
    ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT,
)
from service_capacity_modeling.models.common import cloud_gib_for_io
from service_capacity_modeling.models.common import DerivedBuffers
from service_capacity_modeling.models.common import EFFECTIVE_DISK_PER_NODE_GIB
from service_capacity_modeling.models.common import get_disk_size_gib
from service_capacity_modeling.models.common import get_effective_disk_per_node_gib
from service_capacity_modeling.models.common import network_services
from service_capacity_modeling.models.common import normalize_cores
from service_capacity_modeling.models.common import RequirementFromCurrentCapacity
from service_capacity_modeling.models.common import size_stateful_zone
from service_capacity_modeling.models.common import stateful_node_resources
from service_capacity_modeling.models.common import upsert_params
from service_capacity_modeling.models.common import check_cluster_size_requirement
from service_capacity_modeling.models.common import simple_network_mbps
from service_capacity_modeling.models.common import sqrt_staffed_cores
from service_capacity_modeling.models.common import working_set_from_drive_and_slo
from service_capacity_modeling.models.common import zonal_requirements_from_current
from service_capacity_modeling.models.placement import CPURequirement
from service_capacity_modeling.models.placement import DiskRequirement
from service_capacity_modeling.models.placement import DoesNotFit
from service_capacity_modeling.models.placement import MemoryRequirement
from service_capacity_modeling.models.placement import Requirement
from service_capacity_modeling.models.org.netflix.cassandra_memory import (
    DEFAULT_MAX_PAGE_CACHE_GIB,
    base_memory_gib,
    MemoryLayout,
    MemoryInputs,
    estimate_memory,
)
from service_capacity_modeling.models.utils import is_power_of_2
from service_capacity_modeling.models.utils import next_doubling
from service_capacity_modeling.models.utils import next_n
from service_capacity_modeling.models.utils import next_power_of_2
from service_capacity_modeling.stats import dist_for_interval

logger = logging.getLogger(__name__)

BACKGROUND_BUFFER = "background"
CASSANDRA_DISK_UTILIZATION_LIMIT = "CASSANDRA_DISK_UTILIZATION_LIMIT"
CRITICAL_TIERS: Set[int] = {0, 1}
# cluster size aka nodes per ASG
CRITICAL_TIER_MIN_CLUSTER_SIZE = 2
CASSANDRA_MAX_DISK_UTILIZATION = 0.55
CASSANDRA_DISK_IOPS_TARGET_UTILIZATION = 0.90
CASSANDRA_EBS_SATURATION_TOLERANCE_IOPS = 200
CASSANDRA_MAX_ATTACHED_DATA_PER_NODE_GIB = 1536
# With the default 90% target, 1.8 modeled IOs provision the same two IOs per
# level as the previous cache-miss baseline. This makes ranking less pessimistic
# without consuming the provisioned IOPS safety margin.
CASSANDRA_READ_IO_PER_LCS_LEVEL = 1.8
CASSANDRA_TIME_SERIES_READ_IO_PER_LCS_LEVEL = 1.0
CASSANDRA_MIN_EBS_IOPS_PER_NODE = 16_000
CASSANDRA_MAX_EBS_IOPS_PER_NODE = 16_000
CASSANDRA_MIN_EBS_THROUGHPUT_MIB_PER_S = 1_000
CASSANDRA_MAX_EBS_THROUGHPUT_MIB_PER_S = 1_000
CASSANDRA_GP3_MAX_IOPS_PER_VOLUME = 80_000
_CASSANDRA_WORKING_SET_READ_IO_PER_LCS_LEVEL = 2.0
_CURRENT_TOPOLOGY_DATA_REL_TOLERANCE = 0.05
_CURRENT_TOPOLOGY_NODE_TOLERANCE = 1
_EPHEMERAL_MAINTENANCE_THRESHOLD_GIB_PER_NODE = 300
_EPHEMERAL_MAINTENANCE_CAP_GIB_PER_NODE = 1024


def _with_disk_utilization_buffer(
    desires: CapacityDesires,
    max_disk_utilization: float,
    *,
    exact: bool = False,
) -> CapacityDesires:
    """Set the disk target without changing the memory storage buffer.

    EBS uses an exact volume target. Local disks retain any stronger adaptive
    buffer and use the target only as a floor.
    """
    target_disk_buffer_ratio = 1 / max_disk_utilization
    existing_disk_buffer = buffer_for_components(
        buffers=desires.buffers,
        components=[BufferComponent.disk],
    )
    if exact:
        disk_utilization_ratio = target_disk_buffer_ratio / existing_disk_buffer.ratio
    elif not existing_disk_buffer.sources:
        disk_utilization_ratio = target_disk_buffer_ratio
    else:
        disk_utilization_ratio = max(
            1.0, target_disk_buffer_ratio / existing_disk_buffer.ratio
        )
    disk_utilization_buffer = Buffer(
        ratio=disk_utilization_ratio,
        components=[BufferComponent.disk],
    )
    buffers = desires.buffers.model_copy(
        update={
            "desired": {
                **desires.buffers.desired,
                (
                    "EBS_VOLUME_TARGET" if exact else CASSANDRA_DISK_UTILIZATION_LIMIT
                ): disk_utilization_buffer,
            }
        }
    )
    return desires.model_copy(update={"buffers": buffers})


class EbsVolumeStrategy(StrEnum):
    """The physical-state basis for an EBS volume recommendation."""

    new_midpoint = "new_midpoint"
    sampled_demand = "sampled_demand"
    existing_no_shrink = "existing_no_shrink"
    existing_rightsize = "existing_rightsize"


def _ebs_volume_strategy(
    current_capacity: Optional[CurrentClusterCapacity],
    initial_physical_state_gib: Optional[float],
    allow_volume_shrink: bool,
) -> EbsVolumeStrategy:
    if current_capacity is not None:
        return (
            EbsVolumeStrategy.existing_rightsize
            if allow_volume_shrink
            else EbsVolumeStrategy.existing_no_shrink
        )
    if initial_physical_state_gib is not None:
        return EbsVolumeStrategy.new_midpoint
    return EbsVolumeStrategy.sampled_demand


def _initial_ebs_physical_state_gib(
    desires: CapacityDesires, args: "NflxCassandraArguments"
) -> Optional[float]:
    """Initial state for a new EBS purchase, shared by certain and uncertain plans."""
    if args.initial_ebs_physical_state_gib is not None:
        return args.initial_ebs_physical_state_gib
    if (
        args.provisioning_lifecycle != "new"
        or _get_current_capacity(desires) is not None
        or args.keyspace_topology is not None
    ):
        return None
    return (
        desires.data_shape.estimated_state_size_gib.mid
        / desires.data_shape.estimated_compression_ratio.mid
    )


def _apply_ebs_volume_strategy(
    *,
    strategy: EbsVolumeStrategy,
    cluster: ZoneClusterCapacity,
    drive: Drive,
    initial_zonal_disk_gib: Optional[int],
    existing_volume_floor_gib: int,
    max_volume_gib: int,
) -> None:
    """Size the recommended volume, without initiating a resize operation."""
    if not cluster.attached_drives:
        return
    attached = cluster.attached_drives[0]
    if strategy is EbsVolumeStrategy.new_midpoint:
        assert initial_zonal_disk_gib is not None
        initial_per_node_gib = max(1, math.ceil(initial_zonal_disk_gib / cluster.count))
        required_for_io_gib = cloud_gib_for_io(
            drive,
            attached.provisioned_io_per_s
            or (attached.read_io_per_s or 0) + (attached.write_io_per_s or 0),
            initial_per_node_gib,
        )
        attached.size_gib = min(
            max_volume_gib,
            next_n(max(initial_per_node_gib, required_for_io_gib), 100),
        )
    elif strategy is EbsVolumeStrategy.existing_no_shrink:
        attached.size_gib = max(attached.size_gib, existing_volume_floor_gib)


def _with_sampled_ebs_cost_for_regret(plan: CapacityPlan) -> CapacityPlan:
    """Price sampled EBS demand while preserving today's returned purchase."""
    if not any(
        "cassandra.ebs_initial_allocation" in cluster.cluster_params
        for cluster in plan.candidate_clusters.zonal
    ):
        return plan
    sampled = plan.model_copy(deep=True)
    for cluster in sampled.candidate_clusters.zonal:
        allocation = cluster.cluster_params.get("cassandra.ebs_initial_allocation")
        if allocation and cluster.attached_drives:
            cluster.attached_drives[0].size_gib = allocation[
                "sampled_requirement_volume_gib"
            ]
    sampled.candidate_clusters.annual_costs["cassandra.zonal-clusters"] = Decimal(
        str(sum(cluster.annual_cost for cluster in sampled.candidate_clusters.zonal))
    )
    return sampled


@enum_docstrings
class CassandraClusterSizeMode(StrEnum):
    """Controls Cassandra zonal cluster count rounding."""

    doubling = "doubling"
    """Round constrained Cassandra counts by doubling from an existing non-power
    current cluster size. New clusters still round to the next power of two.
    required_cluster_size remains a floor and does not become the doubling base."""

    unrestricted = "unrestricted"
    """Use the raw required cluster count without Cassandra cluster-size rounding."""


@enum_docstrings
class CassandraIopsWorkloadProfile(StrEnum):
    """Fleet fallback used to estimate IOPS without deployment evidence."""

    kv = "kv"
    """Use the fleet fallback for KeyValue workloads."""

    ts = "ts"
    """Use the fleet fallback for TimeSeries workloads."""


class CassandraKeyspacePlacement(BaseModel):
    """Keyspaces sharing one Cassandra replication placement.

    State is once-counted logical GiB before replication, writes are fleetwide
    logical writes per second, and ``regions`` names the complete region span.
    """

    keyspaces: List[str] = Field(min_length=1)
    copies_per_region: int = Field(gt=0)
    regions: List[str] = Field(min_length=1)
    logical_state_size_gib: float = Field(ge=0, allow_inf_nan=False)
    write_per_second: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_regions(self) -> "CassandraKeyspacePlacement":
        if any(not r or r != r.strip() for r in self.regions):
            raise ValueError("regions must contain canonical non-empty names")
        if len(set(self.regions)) != len(self.regions):
            raise ValueError("regions must not contain duplicates")
        return self

    @property
    def replicated_region_count(self) -> int:
        """Return the validated number of regions containing the keyspaces."""
        return len(self.regions)


class CassandraKeyspaceTopology(BaseModel):
    """Complete fleet topology used for homogeneous sizing and regional costs."""

    planning_region: str
    placements: List[CassandraKeyspacePlacement] = Field(min_length=1)
    physical_state_size_gib_by_region: Dict[str, float] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_topology(self) -> "CassandraKeyspaceTopology":
        regions = set(self.physical_state_size_gib_by_region)
        if any(not region or region != region.strip() for region in regions):
            raise ValueError(
                "physical_state_size_gib_by_region must use canonical region names"
            )
        if self.planning_region not in regions:
            raise ValueError(
                "planning_region must exist in physical_state_size_gib_by_region"
            )
        if any(
            not math.isfinite(state_size_gib) or state_size_gib < 0
            for state_size_gib in self.physical_state_size_gib_by_region.values()
        ):
            raise ValueError(
                "physical_state_size_gib_by_region values must be finite and nonnegative"
            )

        placement_regions: Set[str] = set()
        keyspaces: Set[str] = set()
        duplicate_keyspaces: Set[str] = set()
        for placement in self.placements:
            placement_regions.update(placement.regions)
            for keyspace in placement.keyspaces:
                if keyspace in keyspaces:
                    duplicate_keyspaces.add(keyspace)
                keyspaces.add(keyspace)
        if duplicate_keyspaces:
            raise ValueError(
                f"placements must not repeat keyspaces: {sorted(duplicate_keyspaces)!r}"
            )
        if missing_regions := placement_regions - regions:
            raise ValueError(
                "placement regions must exist in physical_state_size_gib_by_region: "
                f"{sorted(missing_regions)!r}"
            )
        if unplaced_regions := {
            region
            for region, state_size_gib in self.physical_state_size_gib_by_region.items()
            if state_size_gib > 0 and region not in placement_regions
        }:
            raise ValueError(
                "positive physical state requires a keyspace placement: "
                f"{sorted(unplaced_regions)!r}"
            )
        return self


class CassandraObservedRegionalWorkload(BaseModel):
    """Regional Cassandra workload aligned with an EBS IOPS observation.

    This is the current workload measured during the same observation window as
    ``peak_iops_per_node``. It is distinct from ``CapacityDesires.query_pattern``,
    which describes the target workload being planned. The two are commonly equal
    for status-quo planning, but differ when planning for a forecasted workload.

    This model-specific input is the initial integration point. If aligned runtime
    workload evidence becomes useful to other capacity models, promote an optional
    generalized form into the shared current-deployment interface rather than
    introducing parallel model-specific representations.
    """

    read_per_second: float = Field(ge=0, allow_inf_nan=False)
    write_per_second: float = Field(ge=0, allow_inf_nan=False)
    mean_read_size_bytes: Optional[float] = Field(
        default=None, gt=0, allow_inf_nan=False
    )
    mean_write_size_bytes: Optional[float] = Field(
        default=None, gt=0, allow_inf_nan=False
    )

    @model_validator(mode="after")
    def _check_traffic(self) -> "CassandraObservedRegionalWorkload":
        if self.read_per_second + self.write_per_second <= 0:
            raise ValueError("observed workload requires read or write traffic")
        return self


class CassandraEbsIopsEvidence(BaseModel):
    """Aligned EBS evidence for the current deployment in the planning region.

    The IOPS measurement and regional workload must cover the same observation
    window. Keeping them together prevents a current IOPS peak from being
    calibrated against the future workload in ``CapacityDesires.query_pattern``.
    """

    peak_iops_per_node: float = Field(gt=0, allow_inf_nan=False)
    configured_iops_per_node: int = Field(gt=ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT)
    observed_regional_workload: CassandraObservedRegionalWorkload

    @model_validator(mode="after")
    def _check_observation(self) -> "CassandraEbsIopsEvidence":
        if self.peak_iops_per_node > self.configured_iops_per_node:
            raise ValueError(
                "peak_iops_per_node must be less than or equal to "
                "configured_iops_per_node"
            )
        return self


def _desires_with_keyspace_topology(
    desires: CapacityDesires, topology: CassandraKeyspaceTopology
) -> Tuple[CapacityDesires, int]:
    """Apply the homogeneous fleet requirement encoded by a keyspace topology."""
    copies_per_region = max(
        placement.copies_per_region for placement in topology.placements
    )
    fleet_desires = desires.model_copy(deep=True)
    fleet_desires.data_shape.estimated_state_size_gib = certain_float(
        max(topology.physical_state_size_gib_by_region.values()) / copies_per_region
    )
    fleet_desires.data_shape.estimated_compression_ratio = certain_float(1)
    return fleet_desires, copies_per_region


# --- CRR network and backup cost helpers ---
#
# Empirically derived from billing validation against 10 production clusters.
# Two clusters with known app-level write sizes were used to fit a linear model:
#   - cluster A: app=240B, billing=1,241B
#   - cluster B: app=6,700B (20KB / 3:1 compression), billing=10,415B
#
# Linear regression: wire_bytes = intercept + slope * app_bytes
#   slope = (10415 - 1241) / (6700 - 240) = 1.42
#   intercept = 1241 - 1.42 * 240 = 900
#
# Physical interpretation:
#   - 900B fixed: internode MessageOut framing, partition key, clustering column
#     metadata, per-mutation timestamps, CRC checksums
#   - 1.42x proportional: per-cell serialization overhead (column name, flags,
#     timestamp, TTL per cell ~ 42% of raw value bytes)
#
# Validated against 5 additional clusters using default write sizes (256B):
#   wire = 900 + 1.42*256 = 1,264B vs billing median 1,136-1,467B (within 15%)
_CASSANDRA_MUTATION_FIXED_OVERHEAD_BYTES = 900
_CASSANDRA_SERIALIZATION_AMPLIFICATION = 1.42

# Empirically derived from 8 production clusters (Feb 2026).
# For each cluster: effective_retention = (actual_backup_gib - state_gib) / daily_write_gib
# Across 6 LCS clusters (excluding TTL-heavy outliers): median = 14.4 days
#
# This reflects the SSTable lifecycle under LCS:
#   1. SSTable created on memtable flush -> backed up to S3
#   2. Compacted into new SSTable -> new SSTable backed up
#   3. Old SSTable deleted from live cluster
#   4. Retained in backup for ~7 additional days post-deletion
#
# Configurable via backup_retention_days in extra_model_arguments for clusters
# with different compaction strategies (TWCS) or aggressive TTLs.
_DEFAULT_BACKUP_RETENTION_DAYS = 14.0

# Atlas series per Cassandra node, measured on a 96-node-per-region prod
# cluster with 11 application tables (Nov 2026): every table reports about 208
# cass.cf.* series on every node, and each node also reports about 4,085
# node-level series plus 52 system-keyspace tables. Atlas bills per distinct
# series, so node count and table count drive the cost.
_ATLAS_SERIES_PER_TABLE = 208
_ATLAS_SYSTEM_TABLES = 52
_ATLAS_SERIES_PER_NODE = 4085 + _ATLAS_SYSTEM_TABLES * _ATLAS_SERIES_PER_TABLE

# Known Cassandra write size defaults (from default_desires() and interface.py).
# Used to detect whether estimated_mean_write_size_bytes was user-supplied or
# model-defaulted. Interval has frozen=True (hashable), so set membership works.
_KNOWN_WRITE_SIZE_DEFAULTS = {
    Interval(low=64, mid=256, high=1024, confidence=0.95),  # latency pattern
    Interval(low=128, mid=1024, high=65536, confidence=0.95),  # throughput pattern
    Interval(low=512, mid=512, high=512, confidence=1.0),  # interface fallback
}


def _cassandra_wire_write_size(app_write_size_bytes: float) -> int:
    """Convert application-level write size to on-wire bytes for network cost.

    Cassandra mutations carry fixed protocol overhead (internode framing,
    partition metadata) plus proportional serialization overhead (per-cell
    metadata). See module-level constants for derivation.
    """
    return int(
        _CASSANDRA_MUTATION_FIXED_OVERHEAD_BYTES
        + _CASSANDRA_SERIALIZATION_AMPLIFICATION * app_write_size_bytes
    )


def _is_write_size_defaulted(desires: CapacityDesires) -> bool:
    """Detect whether estimated_mean_write_size_bytes was user-supplied or defaulted.

    After merge_with(), user-supplied values override model defaults via
    ExcludeUnsetModel.model_dump(exclude_unset=True). We detect defaults by
    exact equality against the known default Intervals (all 4 params: low, mid,
    high, confidence).
    """
    return (
        desires.query_pattern.estimated_mean_write_size_bytes
        in _KNOWN_WRITE_SIZE_DEFAULTS
    )


def _write_buffer_gib_zone(
    desires: CapacityDesires, zones_per_region: int, flushes_before_compaction: int = 4
) -> float:
    # Cassandra has to buffer writes before flushing to disk, and assuming
    # we will compact every 4 flushes and we want no more than 2 redundant
    # compactions in an hour, we want <= 4**2 = 16 flushes per hour
    # or a flush of data every 3600 / 16 = 225 seconds
    write_bytes_per_second = (
        desires.query_pattern.estimated_write_per_second.mid
        * desires.query_pattern.estimated_mean_write_size_bytes.mid
    )

    compactions_per_hour = 2
    hour_in_seconds = 60 * 60

    write_buffer_gib = (
        (write_bytes_per_second * hour_in_seconds)
        / (flushes_before_compaction**compactions_per_hour)
    ) / (1 << 30)

    return float(write_buffer_gib) / zones_per_region


def _get_cores_from_desires(desires: CapacityDesires, instance: Instance) -> int:
    cpu_buffer = buffer_for_components(
        buffers=desires.buffers, components=[BACKGROUND_BUFFER]
    )

    # We have no existing utilization to go from
    reference_shape = desires.reference_shape
    # Keep half of the cores free for background work (compaction, backup, repair).
    needed_cores = math.ceil(sqrt_staffed_cores(desires) * cpu_buffer.ratio)

    needed_cores = normalize_cores(
        core_count=needed_cores,
        target_shape=instance,
        reference_shape=reference_shape,
    )
    return needed_cores


def _get_disk_from_desires(desires: CapacityDesires, copies_per_region: int) -> int:
    disk_buffer = buffer_for_components(
        buffers=desires.buffers, components=[BufferComponent.disk]
    )
    # Do not add disk buffers now as memory calculation is done on the disk usage
    return math.ceil(
        (1.0 / desires.data_shape.estimated_compression_ratio.mid)
        * desires.data_shape.estimated_state_size_gib.mid
        * copies_per_region
        * disk_buffer.ratio
    )


def _get_min_count(
    tier: int,
    required_cluster_size: Optional[int],
    needed_disk_gib: float,
    disk_per_node_gib: float,
    cluster_size_lambda: Callable[[int], int],
) -> int:
    """
    Compute the minimum number of nodes required for a zone.

    This function is used to prevent the planner from allocating clusters that
    would exceed the max data per node or under the required cluster size for
    a tier or existing cluster
    """

    # Cassandra clusters should aim to be at least 2 nodes per zone to start
    # out with for tier 0 or tier 1. This gives us more room to "up-color"]
    # clusters.
    min_nodes_for_tier = 2 if tier in CRITICAL_TIERS else 0

    # Prevent allocating clusters that exceed the max data per node.
    min_nodes_for_disk = math.ceil(needed_disk_gib / disk_per_node_gib)

    # Take the max of the following in order to avoid:
    # (1) if `required_cluster_size` < `min_nodes_for_disk`, don't let the planner
    #     pick a shape that would exceed the max data per node
    #
    #     For example, if we need 4TiB of disk, and the max data per node is 1TiB,
    #     Regardless of the `required_cluster_size`, we cannot allocate less than 4
    #     nodes because that would exceed the max data per node.
    #
    # (2) if `required_cluster_size` > `min_nodes_for_disk`, don't let the
    #     node density requirement affect the min count because the required
    #     cluster size already meets the node density requirement.
    #
    #     For example, if we need 4TiB of disk, and the max data per node is 1TiB,
    #     and the upstream requires >= 8 nodes, we can allocate 8 nodes because
    #     each node would only have 500GB of data.
    min_count = max(
        min_nodes_for_tier,
        required_cluster_size or 0,
        min_nodes_for_disk,
    )
    # Apply any Cassandra cluster-size constraint after the hard floor is known.
    return cluster_size_lambda(min_count)


def _zonal_requirement_for_new_cluster(
    desires: CapacityDesires,
    instance: Instance,
    copies_per_region: int,
    zones_per_region: int,
) -> CapacityRequirement:
    needed_cores = _get_cores_from_desires(desires, instance)
    needed_disk = _get_disk_from_desires(desires, copies_per_region)

    # Keep some of the bandwidth available for backup and repair streaming
    network_buffer = buffer_for_components(
        buffers=desires.buffers, components=[BACKGROUND_BUFFER]
    )
    needed_network_mbps = simple_network_mbps(desires) * network_buffer.ratio

    # Now convert to per zone
    needed_cores = max(1, needed_cores // zones_per_region)
    needed_disk = max(1, needed_disk // zones_per_region)

    return CapacityRequirement(
        requirement_type=NflxCassandraCapacityModel.cluster_type,
        cpu_cores=certain_int(needed_cores),
        disk_gib=certain_float(needed_disk),
        network_mbps=certain_float(needed_network_mbps),
    )


def _hard_page_cache_requirement_gib(
    *,
    memory_derived: DerivedBuffers,
    current_capacity: Optional[CurrentClusterCapacity],
    base_mem_gib: float,
) -> float:
    if current_capacity is None or current_capacity.cluster_instance is None:
        return 1.0

    current_page_cache_per_node = MemoryLayout.for_ram(
        ram_gib=current_capacity.cluster_instance.ram_gib,
        base_reserves_gib=base_mem_gib,
        max_page_cache_gib=current_capacity.cluster_instance.ram_gib,
    ).page_cache_capacity_gib

    return memory_derived.calculate_requirement(
        current_usage=1.0,
        existing_capacity=(
            current_capacity.cluster_instance_count.mid * current_page_cache_per_node
        ),
    )


def _derived_write_buffer_requirement_gib(
    *,
    memory_derived: DerivedBuffers,
    current_capacity: Optional[CurrentClusterCapacity],
    base_mem_gib: float,
    raw_write_buffer_gib: float,
    max_write_buffer_percent: float,
) -> float:
    if current_capacity is None or current_capacity.cluster_instance is None:
        return raw_write_buffer_gib

    current_layout = MemoryLayout.for_ram(
        ram_gib=current_capacity.cluster_instance.ram_gib,
        base_reserves_gib=base_mem_gib,
    )
    return memory_derived.calculate_requirement(
        current_usage=raw_write_buffer_gib,
        existing_capacity=(
            current_capacity.cluster_instance_count.mid
            * current_layout.heap_gib
            * max_write_buffer_percent
            * 0.25
        ),
    )


class _CassandraRequirementEstimate(BaseModel):
    requirement: CapacityRequirement
    disk_used_gib: float
    write_buffer_gib: float
    compaction_min_threshold: int
    # The zone's CPU on no particular shape; requirement.cpu_cores is the
    # same need in this instance's vCPUs, for the plan to report.
    cpu: CPURequirement
    # None keeps each node's own queueing headroom; 0 when sqrt staffing
    # already allows for queueing.
    node_headroom: Optional[float]


# pylint: disable=too-many-locals
# pylint: disable=too-many-positional-arguments
# pylint: disable=too-many-statements
def _estimate_cassandra_requirement(
    instance: Instance,
    desires: CapacityDesires,
    disk_slo_working_set: float,
    reads_per_second: float,
    max_rps_to_disk: int,
    zones_per_region: int = 3,
    copies_per_region: int = 3,
    max_page_cache_gib: float = DEFAULT_MAX_PAGE_CACHE_GIB,
    max_write_buffer_percent: float = 0.25,
) -> _CassandraRequirementEstimate:
    # Input: regional desires → Output: zonal requirement
    disk_buffer = buffer_for_components(
        buffers=desires.buffers, components=[BufferComponent.disk]
    )
    reference_shape = desires.reference_shape
    current_capacity = _get_current_capacity(desires)

    # If the cluster is already provisioned
    if current_capacity and desires.current_clusters is not None:
        capacity_requirement = zonal_requirements_from_current(
            desires.current_clusters,
            desires.buffers,
            instance,
            reference_shape,
        )
        disk_derived_buffer = DerivedBuffers.for_components(
            desires.buffers.derived, [BufferComponent.disk]
        )
        disk_used_gib = (
            current_capacity.disk_utilization_gib.mid
            * current_capacity.cluster_instance_count.mid
            * disk_derived_buffer.scale
        )
    else:
        # If the cluster is not yet provisioned
        capacity_requirement = _zonal_requirement_for_new_cluster(
            desires, instance, copies_per_region, zones_per_region
        )
        disk_used_gib = capacity_requirement.disk_gib.mid / disk_buffer.ratio

    needed_cores = math.ceil(capacity_requirement.cpu_cores.mid)
    needed_disk = capacity_requirement.disk_gib.mid
    needed_network_mbps = capacity_requirement.network_mbps.mid
    base_mem = base_memory_gib(desires)

    # it can be 0 for cases where disk utilization is not passed as a part of current cluster capacity
    if needed_disk == 0:
        needed_disk = max(
            1, _get_disk_from_desires(desires, copies_per_region) // zones_per_region
        )
        # We want to compute memory based on the data size.
        disk_used_gib = needed_disk / disk_buffer.ratio

    # Rough estimate of how many instances we would need just for the CPU
    # Note that this is a lower bound, we might end up with more.
    estimated_cores_per_region = math.ceil(
        (needed_cores * zones_per_region) / instance.cpu
    )

    # Generally speaking we want fewer than some number of reads per second
    # hitting disk per instance. If we don't have many reads we don't need to
    # hold much data in memory.
    # The SLO working set pushes page cache up when disk misses are too slow.
    # The RPS working set pulls page cache down when read volume is low enough
    # that disk can absorb more misses without crossing the per-node read
    # budget.
    instance_rps = max(1, reads_per_second // estimated_cores_per_region)
    disk_rps = instance_rps * _cass_io_per_read(
        max(1, (disk_used_gib * zones_per_region) // estimated_cores_per_region),
        read_io_per_lcs_level=_CASSANDRA_WORKING_SET_READ_IO_PER_LCS_LEVEL,
    )
    rps_working_set = min(1.0, disk_rps / max_rps_to_disk)

    # Cassandra can defer writes either by buffering in memory or by
    # waiting longer before recompacting (the min-threshold on the
    # L0 compactions or STCS compactions)
    min_threshold = 4
    write_buffer_gib = _write_buffer_gib_zone(
        desires=desires,
        zones_per_region=zones_per_region,
        flushes_before_compaction=min_threshold,
    )

    while write_buffer_gib > 12 and min_threshold < 16:
        min_threshold *= 2
        write_buffer_gib = _write_buffer_gib_zone(
            desires=desires,
            zones_per_region=zones_per_region,
            flushes_before_compaction=min_threshold,
        )

    # Compute effective working set and memory requirement.
    mem_inputs = MemoryInputs(
        disk_used_gib=disk_used_gib,
        write_buffer_gib=write_buffer_gib,
        disk_slo_working_set=disk_slo_working_set,
        rps_working_set=rps_working_set,
        effective_page_cache_gib_per_node=MemoryLayout.for_ram(
            ram_gib=instance.ram_gib,
            base_reserves_gib=base_mem,
            max_page_cache_gib=max_page_cache_gib,
        ).page_cache_capacity_gib,
    )
    mem = estimate_memory(mem_inputs)
    effective_working_set = mem.effective_ws_fraction
    memory_derived = DerivedBuffers.for_components(
        desires.buffers.derived,
        [BufferComponent.memory],
        component_fallbacks={},
    )
    hard_page_cache_gib = _hard_page_cache_requirement_gib(
        memory_derived=memory_derived,
        current_capacity=current_capacity,
        base_mem_gib=base_mem,
    )
    write_buffer_gib = _derived_write_buffer_requirement_gib(
        memory_derived=memory_derived,
        current_capacity=current_capacity,
        base_mem_gib=base_mem,
        raw_write_buffer_gib=mem.write_buffer_gib,
        max_write_buffer_percent=max_write_buffer_percent,
    )

    logger.debug(
        "Need (cpu, hard mem, disk, working) = (%s, %s, %s, %f)",
        needed_cores,
        hard_page_cache_gib,
        needed_disk,
        disk_slo_working_set,
    )

    cpu, node_headroom = _zonal_cpu(desires, zones_per_region)
    return _CassandraRequirementEstimate(
        requirement=CapacityRequirement(
            requirement_type=NflxCassandraCapacityModel.cluster_type,
            reference_shape=reference_shape,
            cpu_cores=certain_int(needed_cores),
            mem_gib=certain_float(hard_page_cache_gib),
            disk_gib=certain_float(needed_disk),
            network_mbps=certain_float(needed_network_mbps),
            context={
                "effective_working_set": effective_working_set,
                "rps_working_set": rps_working_set,
                "disk_slo_working_set": disk_slo_working_set,
                "replication_factor": copies_per_region,
                "compression_ratio": round(
                    1.0 / desires.data_shape.estimated_compression_ratio.mid, 2
                ),
                "read_per_second": reads_per_second,
            },
        ),
        disk_used_gib=disk_used_gib,
        write_buffer_gib=write_buffer_gib,
        compaction_min_threshold=min_threshold,
        cpu=cpu,
        node_headroom=node_headroom,
    )


def _zonal_cpu(
    desires: CapacityDesires, zones_per_region: int
) -> Tuple[CPURequirement, Optional[float]]:
    """The zone's CPU, on no particular shape, and the node headroom to keep.

    From a current cluster it is measured busy CPU, so each candidate node
    keeps its own queueing headroom free, bounded by any derived buffer.
    Without one, sqrt staffing already allows for queueing: headroom 0.
    """
    current_capacity = _get_current_capacity(desires)
    if current_capacity and desires.current_clusters is not None:
        return RequirementFromCurrentCapacity(
            current_capacity=desires.current_clusters.zonal[0],
            buffers=desires.buffers,
        ).cpu_requirement(), None
    cpu_buffer = buffer_for_components(
        buffers=desires.buffers, components=[BACKGROUND_BUFFER]
    )
    cores = math.ceil(sqrt_staffed_cores(desires) * cpu_buffer.ratio)
    return (
        CPURequirement(
            count=cores / zones_per_region, reference_shape=desires.reference_shape
        ),
        0,
    )


def _get_current_cluster_size(desires: CapacityDesires) -> int:
    current_capacity = _get_current_capacity(desires)
    if current_capacity is None:
        return 0
    return math.ceil(current_capacity.cluster_instance_count.mid)


def _get_current_capacity(desires: CapacityDesires) -> Optional[CurrentClusterCapacity]:
    if desires.current_clusters is None:
        return None
    if desires.current_clusters.zonal:
        return desires.current_clusters.zonal[0]
    if desires.current_clusters.regional:
        return desires.current_clusters.regional[0]
    return None


def _has_homogeneous_current_zonal_topology(
    desires: CapacityDesires,
    current_capacity: CurrentClusterCapacity,
    zones_per_region: int,
) -> bool:
    """Require an order-independent, homogeneous deployed zonal topology."""
    current_zonal = (
        list(desires.current_clusters.zonal)
        if desires.current_clusters is not None
        else []
    )
    current_drive = current_capacity.cluster_drive
    zonal_counts = [
        math.ceil(capacity.cluster_instance_count.mid) for capacity in current_zonal
    ]
    zonal_data_per_node_gib = [
        capacity.disk_utilization_gib.mid for capacity in current_zonal
    ]
    current_drive_size_gib = current_drive.size_gib if current_drive is not None else 0
    return (
        len(current_zonal) in (1, zones_per_region)
        and current_drive is not None
        and max(zonal_counts) - min(zonal_counts) <= _CURRENT_TOPOLOGY_NODE_TOLERANCE
        and math.isclose(
            min(zonal_data_per_node_gib),
            max(zonal_data_per_node_gib),
            rel_tol=_CURRENT_TOPOLOGY_DATA_REL_TOLERANCE,
            abs_tol=1.0,
        )
        and all(
            capacity.cluster_instance_name == current_capacity.cluster_instance_name
            and capacity.cluster_drive is not None
            and capacity.cluster_drive.name == current_drive.name
            and capacity.cluster_drive.drive_type == current_drive.drive_type
            and capacity.cluster_drive.size_gib == current_drive_size_gib
            for capacity in current_zonal
        )
    )


def _get_cluster_size_lambda(
    cluster_size_mode: CassandraClusterSizeMode = CassandraClusterSizeMode.unrestricted,
    current_cluster_size: int = 0,
    required_cluster_size: Optional[int] = None,
) -> Callable[[int], int]:
    if cluster_size_mode == CassandraClusterSizeMode.unrestricted:
        return lambda x: x

    if current_cluster_size and not is_power_of_2(current_cluster_size):
        return lambda x: next_doubling(x, base=current_cluster_size)

    if required_cluster_size:
        return lambda x: x

    return next_power_of_2


def _compute_penalties(
    instance: Instance,
    large_instance_regret: float,
    data_per_node_gib: float,
    ephemeral_maintenance_regret: float,
    current_family: Optional[str] = None,
    different_family_regret: float = 0.10,  # Empirical; see NflxCassandraArguments
) -> Dict[str, float]:
    """Compute named penalties from regret coefficients.

    Penalties inflate the plan rank used by plan_certain() sorting:
        rank = compute_cost * (1 + sum(penalties.values())) + service_cost

    All plans get a cost-proportional rank, so penalties act as
    percentage cost adjustments rather than absolute barriers.
    """
    penalties: Dict[str, float] = {}

    # Prefer horizontal scaling: penalize instance sizes above 8xlarge
    instance_size = float(normalized_aws_size(instance.name))
    if large_instance_regret > 0 and instance_size > 8:
        penalties["large_instance"] = large_instance_regret * (instance_size - 8) / 8

    # Attached storage is easier to grow and replace independently of compute.
    # Local disks must provide meaningful savings even at low density, and the
    # required savings grow with data per node because replacement streams more
    # data. The gradual ramp keeps local NVMe competitive until a node owns about
    # 1 TiB, where the premium caps at 1.5 times the baseline.
    if instance.drive is not None and ephemeral_maintenance_regret > 0:
        density_fraction = min(
            1,
            max(
                0,
                (data_per_node_gib - _EPHEMERAL_MAINTENANCE_THRESHOLD_GIB_PER_NODE)
                / (
                    _EPHEMERAL_MAINTENANCE_CAP_GIB_PER_NODE
                    - _EPHEMERAL_MAINTENANCE_THRESHOLD_GIB_PER_NODE
                ),
            ),
        )
        penalties["ephemeral_maintenance"] = ephemeral_maintenance_regret * (
            1 + 0.5 * density_fraction
        )

    # Penalize switching to a different instance family
    if (
        different_family_regret > 0
        and current_family
        and instance.family != current_family
    ):
        penalties["family_migration"] = different_family_regret

    return penalties


# pylint: disable=too-many-locals
# pylint: disable=too-many-branches
# pylint: disable=too-many-return-statements
# flake8: noqa: C901
def _estimate_cassandra_cluster_zonal(  # pylint: disable=too-many-positional-arguments
    instance: Instance,
    drive: Drive,
    context: RegionContext,
    desires: CapacityDesires,
    zones_per_region: int = 3,
    copies_per_region: int = 3,
    require_local_disks: bool = False,
    require_attached_disks: bool = False,
    required_cluster_size: Optional[int] = None,
    max_rps_to_disk: int = 500,
    max_local_data_per_node_gib: int = 1280,
    max_attached_data_per_node_gib: int = CASSANDRA_MAX_ATTACHED_DATA_PER_NODE_GIB,
    max_regional_size: int = 192,
    max_write_buffer_percent: float = 0.25,
    max_table_buffer_percent: float = 0.11,
    cluster_size_mode: CassandraClusterSizeMode = CassandraClusterSizeMode.unrestricted,
    allow_ebs_volume_shrink: bool = False,
    large_instance_regret: float = 0.2,
    ephemeral_maintenance_regret: float = 0.2,
    different_family_regret: float = 0.10,
    max_page_cache_gib: float = DEFAULT_MAX_PAGE_CACHE_GIB,
    backup_retention_days: Optional[float] = None,
    keyspace_topology: Optional[CassandraKeyspaceTopology] = None,
    max_disk_utilization: float = CASSANDRA_MAX_DISK_UTILIZATION,
    initial_ebs_physical_state_gib: Optional[float] = None,
    min_instance_ram_gib_exclusive: float = 16.0,
    ebs_iops_evidence: Optional[CassandraEbsIopsEvidence] = None,
    read_io_per_lcs_level: float = CASSANDRA_READ_IO_PER_LCS_LEVEL,
    min_ebs_iops_per_node: int = CASSANDRA_MIN_EBS_IOPS_PER_NODE,
    max_ebs_iops_per_node: int = CASSANDRA_MAX_EBS_IOPS_PER_NODE,
    min_ebs_throughput_mib_per_s: int = CASSANDRA_MIN_EBS_THROUGHPUT_MIB_PER_S,
    max_ebs_throughput_mib_per_s: int = CASSANDRA_MAX_EBS_THROUGHPUT_MIB_PER_S,
    table_count: int = 10,
) -> Union[CapacityPlan, Excuse, None]:
    drive_name = drive.name

    # Netflix Cassandra doesn't like to deploy on really small instances
    if instance.cpu < 2 or instance.ram_gib <= min_instance_ram_gib_exclusive:
        return Excuse(
            instance=instance.name,
            drive=drive_name,
            reason=(
                f"Instance too small: {instance.cpu} vCPUs "
                f"(min 2), {instance.ram_gib:.2f} GiB RAM "
                f"(requires > {min_instance_ram_gib_exclusive:g} GiB)"
            ),
            context={
                "cpu": instance.cpu,
                "ram_gib": instance.ram_gib,
                "min_cpu": 2,
                "min_ram_gib_exclusive": min_instance_ram_gib_exclusive,
            },
            bottleneck=Bottleneck.cpu if instance.cpu < 2 else Bottleneck.memory,
        )

    # The 16 GiB floor above is workload independent, but the reserved app and
    # system memory is not. Once the JVM heap and those reserves are carved out
    # there has to be RAM left for page cache, otherwise Cassandra has nowhere
    # to keep its working set and this shape cannot run the workload at all.
    base_mem = base_memory_gib(desires)
    node_memory = MemoryLayout.for_ram(
        ram_gib=instance.ram_gib,
        base_reserves_gib=base_mem,
        max_page_cache_gib=max_page_cache_gib,
    )
    if node_memory.page_cache_capacity_gib <= 0:
        return Excuse(
            instance=instance.name,
            drive=drive_name,
            reason=(
                f"No page cache left: {instance.ram_gib:.0f} GiB RAM - "
                f"{node_memory.heap_gib:.0f} GiB heap - {base_mem:.0f} GiB "
                f"reserved app and system memory"
            ),
            context={
                "ram_gib": instance.ram_gib,
                "heap_gib": node_memory.heap_gib,
                "base_reserves_gib": base_mem,
            },
            bottleneck=Bottleneck.memory,
        )

    # if we're not allowed to use gp2, skip EBS only types
    if instance.drive is None and require_local_disks:
        return Excuse(
            instance=instance.name,
            drive=drive_name,
            reason=f"Requires local disks but {instance.name} is EBS-only",
            context={
                "has_local_drive": False,
                "require_local_disks": True,
            },
            bottleneck=Bottleneck.drive_type,
        )

    # if we're not allowed to use local disks, skip ephems
    if instance.drive is not None and require_attached_disks:
        return Excuse(
            instance=instance.name,
            drive=drive_name,
            reason=f"Requires attached disks but {instance.name} has local drives",
            context={
                "instance_drive": str(instance.drive),
                "require_attached_disks": True,
            },
            bottleneck=Bottleneck.drive_type,
        )

    # Cassandra deploys on gp3 only (gp2 is legacy)
    if drive.name != "gp3":
        return Excuse(
            instance=instance.name,
            drive=drive_name,
            reason=f"Unsupported drive type: {drive_name}",
            context={
                "drive_name": drive_name,
                "supported_drives": ["gp3"],
            },
            bottleneck=Bottleneck.drive_type,
        )

    rps = desires.query_pattern.estimated_read_per_second.mid // zones_per_region
    write_per_sec = (
        desires.query_pattern.estimated_write_per_second.mid // zones_per_region
    )
    write_bytes_per_sec = round(
        write_per_sec * desires.query_pattern.estimated_mean_write_size_bytes.mid
    )
    read_bytes_per_sec = rps * desires.query_pattern.estimated_mean_read_size_bytes.mid
    # Write IO will be 1 to commitlog + 2 writes (plus 2 reads) in the first
    # hour during compaction.
    # Writes are sequential
    # Reads are random
    write_io_per_sec = (1 + 4) * max(
        1, write_bytes_per_sec // (drive.seq_io_size_kib * 1024)
    )
    read_io_per_sec = max(rps, read_bytes_per_sec // (drive.rand_io_size_kib * 1024))

    # Based on the disk latency and the read latency SLOs we adjust our
    # working set to keep more or less data in RAM. Faster drives need
    # less fronting RAM.
    ws_drive = instance.drive or drive
    disk_slo_working_set = working_set_from_drive_and_slo(
        drive_read_latency_dist=dist_for_interval(ws_drive.read_io_latency_ms),
        read_slo_latency_dist=dist_for_interval(
            desires.query_pattern.read_latency_slo_ms
        ),
        estimated_working_set=desires.data_shape.estimated_working_set_percent,
        # This is about right for a database, a cache probably would want
        # to increase this even more.
        target_percentile=0.95,
    ).mid

    is_ebs = instance.drive is None
    if is_ebs:
        # Cap the volume at the performance bounds so the shared attached-drive
        # plan adds nodes instead of buying more IOPS or throughput per node.
        # The shared gp3 catalog keeps its 16k IOPS limit for other models;
        # Cassandra's own bound may go up to gp3's 80k per-volume limit.
        drive = drive.model_copy(deep=True)
        drive.max_scale_io_per_s = min(
            max_ebs_iops_per_node, CASSANDRA_GP3_MAX_IOPS_PER_VOLUME
        )
        drive.max_scale_throughput = min(
            max_ebs_throughput_mib_per_s, drive.max_throughput
        )
        if (
            min_ebs_iops_per_node > drive.max_scale_io_per_s
            or min_ebs_throughput_mib_per_s > drive.max_scale_throughput
        ):
            return Excuse(
                instance=instance.name,
                drive=drive_name,
                reason="EBS performance floor exceeds the volume limit",
                context={
                    "min_iops_per_node": min_ebs_iops_per_node,
                    "max_iops_per_node": drive.max_scale_io_per_s,
                    "min_throughput_mib_per_s": min_ebs_throughput_mib_per_s,
                    "max_throughput_mib_per_s": drive.max_scale_throughput,
                },
                bottleneck=Bottleneck.disk_iops,
            )
    capacity_desires = _with_disk_utilization_buffer(
        desires,
        max_disk_utilization,
        exact=is_ebs,
    )
    requirement_desires = capacity_desires
    if keyspace_topology is not None:
        # Current regional evidence still constrains migration and candidate
        # selection below, but cannot replace the homogeneous fleet demand.
        requirement_desires = capacity_desires.model_copy(deep=True)
        requirement_desires.current_clusters = None
    requirement_estimate = _estimate_cassandra_requirement(
        instance=instance,
        desires=requirement_desires,
        disk_slo_working_set=disk_slo_working_set,
        reads_per_second=rps,
        max_rps_to_disk=max_rps_to_disk,
        zones_per_region=zones_per_region,
        copies_per_region=copies_per_region,
        max_page_cache_gib=max_page_cache_gib,
        max_write_buffer_percent=max_write_buffer_percent,
    )
    requirement = requirement_estimate.requirement

    disk_buffer_ratio = buffer_for_components(
        buffers=capacity_desires.buffers, components=[BufferComponent.disk]
    ).ratio
    disk_iops_buffer_ratio = (
        buffer_for_components(
            buffers=capacity_desires.buffers, components=[BufferComponent.disk_iops]
        ).ratio
        if is_ebs
        else 1.0
    )
    needed_disk_gib = math.ceil(requirement.disk_gib.mid)
    current_capacity = _get_current_capacity(desires)
    ebs_volume_strategy = (
        _ebs_volume_strategy(
            current_capacity,
            initial_ebs_physical_state_gib,
            allow_ebs_volume_shrink,
        )
        if is_ebs
        else None
    )
    initial_ebs_disk_gib = None
    if ebs_volume_strategy is EbsVolumeStrategy.new_midpoint:
        assert initial_ebs_physical_state_gib is not None
        initial_ebs_disk_gib = math.ceil(
            initial_ebs_physical_state_gib
            * copies_per_region
            / zones_per_region
            / max_disk_utilization
        )

    # For existing EBS clusters, raise disk caps to at least the observed
    # values so _get_min_count and size_stateful_zone don't reject the
    # current topology or inflate node count.
    current_zonal = (
        list(desires.current_clusters.zonal)
        if desires.current_clusters is not None
        else []
    )
    current_data_per_node_gib = (
        current_capacity.disk_utilization_gib.mid if current_capacity is not None else 0
    )
    hottest_current_data_per_node_gib = max(
        (capacity.disk_utilization_gib.mid for capacity in current_zonal),
        default=current_data_per_node_gib,
    )
    ebs_disk_floor = 0
    if ebs_volume_strategy is EbsVolumeStrategy.existing_no_shrink:
        assert current_capacity is not None
        current_drive_size_gib = max(
            (
                get_disk_size_gib(capacity.cluster_drive, instance)
                for capacity in current_zonal
            ),
            default=get_disk_size_gib(current_capacity.cluster_drive, instance),
        )
        ebs_disk_floor = int(current_drive_size_gib)
        if hottest_current_data_per_node_gib > 0:
            observed_disk_per_node = int(hottest_current_data_per_node_gib)
            max_attached_data_per_node_gib = max(
                max_attached_data_per_node_gib, observed_disk_per_node
            )
            ebs_disk_floor = max(
                int(observed_disk_per_node * disk_buffer_ratio), ebs_disk_floor
            )

    effective_disk_per_node_gib = get_effective_disk_per_node_gib(
        instance,
        drive,
        disk_buffer_ratio,
        max_local_data_per_node_gib=max_local_data_per_node_gib,
        max_attached_data_per_node_gib=max_attached_data_per_node_gib,
    )
    # Preserve the exact default density for node-count sizing while retaining
    # legacy rounding behavior for explicit density overrides.
    sizing_disk_per_node_gib = effective_disk_per_node_gib
    if (
        is_ebs
        and max_attached_data_per_node_gib == CASSANDRA_MAX_ATTACHED_DATA_PER_NODE_GIB
    ):
        sizing_disk_per_node_gib = min(
            sizing_disk_per_node_gib,
            max_attached_data_per_node_gib * disk_buffer_ratio,
        )

    current_cluster_size = _get_current_cluster_size(desires)
    current_count = math.ceil(current_cluster_size)
    deployed_zonal_count_floor = (
        max(
            math.ceil(capacity.cluster_instance_count.mid) for capacity in current_zonal
        )
        if current_zonal
        else current_count
    )
    iops_calibration_factor = 1.0
    iops_calibration_applied = False
    reported_io_calibration: Dict[str, Any] = {}
    current_topology_iops_governor: Optional[str] = None
    deployed_topology_iops_min_count: Optional[int] = None
    if is_ebs and current_cluster_size > 0 and ebs_iops_evidence is not None:
        assert current_capacity is not None
        current_drive = current_capacity.cluster_drive
        observed_regional_workload = ebs_iops_evidence.observed_regional_workload
        observed_mean_read_size_bytes = observed_regional_workload.mean_read_size_bytes
        observed_mean_read_size_source = "observed_regional_workload"
        if observed_mean_read_size_bytes is None:
            observed_mean_read_size_bytes = (
                desires.query_pattern.estimated_mean_read_size_bytes.mid
            )
            observed_mean_read_size_source = "planning_query_pattern"
        observed_mean_write_size_bytes = (
            observed_regional_workload.mean_write_size_bytes
        )
        observed_mean_write_size_source = "observed_regional_workload"
        if observed_mean_write_size_bytes is None:
            observed_mean_write_size_bytes = (
                desires.query_pattern.estimated_mean_write_size_bytes.mid
            )
            observed_mean_write_size_source = "planning_query_pattern"
        homogeneous_deployed_zones = _has_homogeneous_current_zonal_topology(
            desires,
            current_capacity,
            zones_per_region,
        )
        deployed_evidence_matches_current_cluster = (
            homogeneous_deployed_zones
            and current_data_per_node_gib > 0
            and current_drive is not None
            and current_drive.drive_type == DriveType.attached_ssd
        )
        same_deployed_topology = (
            deployed_evidence_matches_current_cluster
            and current_drive is not None
            and instance.name == current_capacity.cluster_instance_name
            and drive.name == current_drive.name
            and drive.drive_type == current_drive.drive_type
        )
        observation_at_configured_limit = (
            ebs_iops_evidence.peak_iops_per_node
            > ebs_iops_evidence.configured_iops_per_node
            - CASSANDRA_EBS_SATURATION_TOLERANCE_IOPS
        )
        modeled_current_iops_per_node: Optional[float] = None
        raw_iops_calibration_factor: Optional[float] = None
        if deployed_evidence_matches_current_cluster:
            assert current_drive is not None
            observed_current_count = min(
                math.ceil(capacity.cluster_instance_count.mid)
                for capacity in current_zonal
            )
            observed_read_per_zone = (
                observed_regional_workload.read_per_second / zones_per_region
            )
            observed_write_per_zone = (
                observed_regional_workload.write_per_second / zones_per_region
            )
            observed_read_bytes_per_second = (
                observed_read_per_zone * observed_mean_read_size_bytes
            )
            observed_write_bytes_per_second = round(
                observed_write_per_zone * observed_mean_write_size_bytes
            )
            observed_read_io_per_second = max(
                observed_read_per_zone,
                observed_read_bytes_per_second
                // (current_drive.rand_io_size_kib * 1024),
            )
            observed_write_io_per_second = 5 * max(
                1,
                observed_write_bytes_per_second
                // (current_drive.seq_io_size_kib * 1024),
            )
            modeled_current_iops_per_node = (
                _cass_io_per_read(
                    hottest_current_data_per_node_gib,
                    read_io_per_lcs_level=read_io_per_lcs_level,
                )
                * math.ceil(observed_read_io_per_second / observed_current_count)
                + observed_write_io_per_second / observed_current_count
            )
            raw_iops_calibration_factor = (
                ebs_iops_evidence.peak_iops_per_node / modeled_current_iops_per_node
            )
            iops_calibration_factor = (
                max(1.0, raw_iops_calibration_factor)
                if observation_at_configured_limit
                else raw_iops_calibration_factor
            )
            iops_calibration_applied = True
            if same_deployed_topology:
                deployed_topology_iops_min_count = deployed_zonal_count_floor
            if observation_at_configured_limit:
                current_topology_iops_governor = (
                    "candidate_model_observation_at_configured_limit"
                )
            elif same_deployed_topology:
                current_topology_iops_governor = "deployed_topology"
            else:
                current_topology_iops_governor = "candidate_model_different_topology"
        else:
            current_topology_iops_governor = "deployed_evidence_topology_mismatch"

        reported_io_calibration.update(
            {
                "observed_max_total_iops_per_node": (
                    ebs_iops_evidence.peak_iops_per_node
                ),
                "modeled_current_iops_per_node": modeled_current_iops_per_node,
                "raw_iops_calibration_factor": raw_iops_calibration_factor,
                "iops_calibration_factor": (
                    iops_calibration_factor if iops_calibration_applied else None
                ),
                "calibration_workload": {
                    "read_per_second": observed_regional_workload.read_per_second,
                    "write_per_second": observed_regional_workload.write_per_second,
                    "mean_read_size_bytes": observed_mean_read_size_bytes,
                    "mean_write_size_bytes": observed_mean_write_size_bytes,
                    "mean_read_size_source": observed_mean_read_size_source,
                    "mean_write_size_source": observed_mean_write_size_source,
                },
                "candidate_drive_max_iops_per_node": drive.max_io_per_s,
                "deployed_configured_iops_limit": (
                    ebs_iops_evidence.configured_iops_per_node
                ),
                "observation_at_configured_limit": observation_at_configured_limit,
                "current_topology_iops_governor": current_topology_iops_governor,
                "same_deployed_topology": same_deployed_topology,
                "deployed_evidence_matches_current_cluster": (
                    deployed_evidence_matches_current_cluster
                ),
                "homogeneous_deployed_zones": homogeneous_deployed_zones,
            }
        )
    cluster_size_lambda = _get_cluster_size_lambda(
        cluster_size_mode,
        current_cluster_size=current_cluster_size,
        required_cluster_size=required_cluster_size,
    )
    min_count = _get_min_count(
        tier=desires.service_tier,
        required_cluster_size=required_cluster_size,
        needed_disk_gib=max(needed_disk_gib, initial_ebs_disk_gib or 0),
        disk_per_node_gib=sizing_disk_per_node_gib,
        cluster_size_lambda=cluster_size_lambda,
    )
    if deployed_topology_iops_min_count is not None:
        # The evidence floor already represents a deployed per-zone count. Do
        # not send a one-node rolling skew back through a doubling ladder.
        evidence_min_count = (
            deployed_topology_iops_min_count
            if deployed_topology_iops_min_count == deployed_zonal_count_floor
            else cluster_size_lambda(deployed_topology_iops_min_count)
        )
        min_count = max(min_count, evidence_min_count)
        reported_io_calibration["deployed_topology_min_count_floor"] = (
            evidence_min_count
        )
        if "deployed_topology_saturation_min_count" in reported_io_calibration:
            reported_io_calibration["deployed_topology_saturation_min_count"] = (
                evidence_min_count
            )

    @lru_cache(maxsize=None)
    def memory_layout(ram_gib: float) -> MemoryLayout:
        return MemoryLayout.for_ram(
            ram_gib=ram_gib,
            base_reserves_gib=base_mem,
            max_page_cache_gib=max_page_cache_gib,
        )

    def heap_fn(ram_gib: float) -> float:
        return memory_layout(ram_gib).heap_gib

    def max_node_disk(d: Drive) -> int:
        return max(math.ceil(d.max_size_gib / 3), ebs_disk_floor)

    modeled_disk_iops_by_count: Dict[int, float] = {}
    unbuffered_disk_iops_by_count: Dict[int, float] = {}
    expected_throughput_by_count: Dict[int, float] = {}

    def modeled_disk_ios(_size: float, count: int) -> Tuple[float, float]:
        return (
            _cass_io_per_read(_size, read_io_per_lcs_level=read_io_per_lcs_level)
            * math.ceil(read_io_per_sec / count),
            write_io_per_sec / count,
        )

    def required_disk_ios(_size: float, count: int) -> Tuple[float, float]:
        modeled_read_iops, modeled_write_iops = modeled_disk_ios(_size, count)
        selected_read_iops = modeled_read_iops * iops_calibration_factor
        selected_write_iops = modeled_write_iops * iops_calibration_factor
        modeled_disk_iops_by_count[count] = modeled_read_iops + modeled_write_iops
        unbuffered_disk_iops_by_count[count] = selected_read_iops + selected_write_iops
        if is_ebs:
            # gp3 exposes one shared IOPS setting. Apply the floor and round the
            # total once, then split it into 200-IOPS read/write quanta.
            selected_total_iops = selected_read_iops + selected_write_iops
            buffered_total_iops = (
                math.ceil(
                    max(
                        min_ebs_iops_per_node,
                        selected_total_iops * disk_iops_buffer_ratio,
                    )
                    / ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT
                )
                * ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT
            )
            buffered_read_iops = (
                math.floor(
                    buffered_total_iops
                    * selected_read_iops
                    / selected_total_iops
                    / ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT
                )
                * ATTACHED_DRIVE_IOPS_ROUNDING_INCREMENT
            )
            return buffered_read_iops, buffered_total_iops - buffered_read_iops
        return (
            selected_read_iops * disk_iops_buffer_ratio,
            selected_write_iops * disk_iops_buffer_ratio,
        )

    def required_disk_throughput(_size: float, count: int) -> float:
        if not is_ebs:
            return 0
        modeled_read_iops, modeled_write_iops = modeled_disk_ios(_size, count)
        # Throughput is IO count times IO size, so it uses the same calibrated
        # IO count as required_disk_ios. Uncalibrated, a cluster the model
        # overestimates 19x in IOPS also looks 19x over the throughput cap and
        # gets nodes it does not need.
        expected_throughput_by_count[count] = (
            (
                modeled_read_iops * drive.rand_io_size_kib
                + modeled_write_iops * drive.seq_io_size_kib
            )
            * iops_calibration_factor
            / 1024
        )
        return max(
            min_ebs_throughput_mib_per_s,
            expected_throughput_by_count[count] * disk_iops_buffer_ratio,
        )

    cluster = size_stateful_zone(
        Requirement(
            cpu=requirement_estimate.cpu,
            memory=MemoryRequirement(
                gib=int(requirement.mem_gib.mid),
                write_buffer_gib=requirement_estimate.write_buffer_gib,
            ),
            disk=DiskRequirement(gib=max(needed_disk_gib, initial_ebs_disk_gib or 0)),
            network_mbps=requirement.network_mbps.mid,
        ),
        stateful_node_resources(
            instance,
            reserve_memory=lambda x: x - memory_layout(x).page_cache_capacity_gib,
            write_buffer=lambda x: heap_fn(x) * max_write_buffer_percent * 0.25,
            headroom=requirement_estimate.node_headroom,
        ),
        drive,
        # Take into account the reads per read
        # from the per node dataset using leveled compaction
        required_disk_ios=required_disk_ios,
        required_disk_throughput=required_disk_throughput,
        # Critical C* clusters grow by doubling from the current cluster size.
        cluster_size=cluster_size_lambda,
        min_count=min_count,
        max_node_disk_gib=max_node_disk,
        cluster_type=NflxCassandraCapacityModel.cluster_type,
    )
    if isinstance(cluster, DoesNotFit):
        return cluster.excuse(instance.name, drive_name)
    sampled_ebs_volume_gib = None
    if initial_ebs_disk_gib is not None and cluster.attached_drives:
        attached = cluster.attached_drives[0]
        sampled_per_node_gib = max(1, math.ceil(needed_disk_gib / cluster.count))
        sampled_io_gib = cloud_gib_for_io(
            drive,
            attached.provisioned_io_per_s
            or (attached.read_io_per_s or 0) + (attached.write_io_per_s or 0),
            sampled_per_node_gib,
        )
        sampled_ebs_volume_gib = min(
            max_node_disk(drive),
            next_n(max(sampled_per_node_gib, sampled_io_gib), 100),
        )
    if ebs_volume_strategy is not None:
        _apply_ebs_volume_strategy(
            strategy=ebs_volume_strategy,
            cluster=cluster,
            drive=drive,
            initial_zonal_disk_gib=initial_ebs_disk_gib,
            existing_volume_floor_gib=ebs_disk_floor,
            max_volume_gib=max_node_disk(drive),
        )

    # Communicate to the actual provision that if we want reduced RF
    params = {
        "cassandra.keyspace.rf": copies_per_region,
        # In order to handle high write loads we have to shift memory
        # to heap memory, communicate with C* about this
        "cassandra.heap.gib": heap_fn(instance.ram_gib),
        "cassandra.heap.write.percent": max_write_buffer_percent,
        "cassandra.heap.table.percent": max_table_buffer_percent,
        "cassandra.compaction.min_threshold": (
            requirement_estimate.compaction_min_threshold
        ),
        EFFECTIVE_DISK_PER_NODE_GIB: effective_disk_per_node_gib,
        "cassandra.storage_buffer_ratio": round(disk_buffer_ratio, 2),
        "cassandra.compute_buffer_ratio": round(
            getattr(desires.buffers.desired.get("compute"), "ratio", 1.5),
            2,
        ),
        "cassandra.read_io_per_lcs_level": read_io_per_lcs_level,
    }
    if is_ebs:
        assert ebs_volume_strategy is not None
        params["cassandra.ebs_volume_strategy"] = ebs_volume_strategy.value
        params["cassandra.disk_iops_buffer_ratio"] = round(disk_iops_buffer_ratio, 2)
        if initial_ebs_disk_gib is not None:
            assert initial_ebs_physical_state_gib is not None
            params["cassandra.ebs_initial_allocation"] = {
                "physical_data_per_node_gib": round(
                    initial_ebs_physical_state_gib
                    * copies_per_region
                    / zones_per_region
                    / cluster.count,
                    2,
                ),
                "volume_size_gib": cluster.attached_drives[0].size_gib,
                "sampled_requirement_volume_gib": sampled_ebs_volume_gib,
                "target_disk_utilization": max_disk_utilization,
            }
        # The drive carries the selected IOPS and throughput; report the
        # throughput demand behind them, before the buffer and floor, and the
        # cluster's annual drive cost split by what drives it.
        params["cassandra.ebs_performance"] = {
            "expected_throughput_mib_per_s_per_node": round(
                expected_throughput_by_count[cluster.count], 2
            ),
            "annual_drive_cost_by_component": {
                name: round(
                    cluster.count
                    * sum(
                        d.annual_cost_components[name] for d in cluster.attached_drives
                    ),
                    2,
                )
                for name in ("capacity", "iops", "throughput")
            },
        }
    if reported_io_calibration:
        expected_peak_iops = unbuffered_disk_iops_by_count[cluster.count]
        assert len(cluster.attached_drives) == 1
        attached_drive = cluster.attached_drives[0]
        assert attached_drive.provisioned_io_per_s is not None
        provisioned_iops = attached_drive.provisioned_io_per_s
        if not iops_calibration_applied:
            demand_source = "modeled"
        elif current_topology_iops_governor == (
            "candidate_model_observation_at_configured_limit"
        ):
            demand_source = "deployed_peak_lower_bound"
        else:
            demand_source = "calibrated_model"
        params["cassandra.disk_iops_headroom"] = {
            "demand_source": demand_source,
            "modeled_candidate_iops_per_node": round(
                modeled_disk_iops_by_count[cluster.count], 2
            ),
            "expected_peak_iops_per_node": round(expected_peak_iops, 2),
            "target_utilization": CASSANDRA_DISK_IOPS_TARGET_UTILIZATION,
            "required_iops_before_rounding": round(
                expected_peak_iops * disk_iops_buffer_ratio, 2
            ),
            "provisioned_iops_per_node": provisioned_iops,
            "buffer_iops_per_node": round(provisioned_iops - expected_peak_iops, 2),
            "planned_utilization": round(expected_peak_iops / provisioned_iops, 4),
            "candidate_max_iops_per_node": drive.max_io_per_s,
        }
        params["cassandra.ebs_io_calibration"] = reported_io_calibration
    upsert_params(cluster, params)

    # All penalties inflate plan.rank = cost * (1 + sum(penalties)),
    # which controls plan_certain() sort order. Penalties are also stored
    # in cluster_params[RANK_PENALTIES] for the regret() override.
    current_capacity = _get_current_capacity(desires)
    current_family = (
        current_capacity.cluster_instance.family
        if current_capacity and current_capacity.cluster_instance
        else None
    )
    penalties = _compute_penalties(
        instance=instance,
        large_instance_regret=large_instance_regret,
        data_per_node_gib=requirement_estimate.disk_used_gib / cluster.count,
        ephemeral_maintenance_regret=ephemeral_maintenance_regret,
        current_family=current_family,
        different_family_regret=different_family_regret,
    )
    if penalties:
        upsert_params(cluster, {RANK_PENALTIES: penalties})

    # Sometimes we don't want modify cluster topology, so only allow
    # topologies that match the desired zone size
    size_excuse = check_cluster_size_requirement(
        instance,
        drive,
        cluster,
        required_cluster_size,
        {"ebs_io_calibration": reported_io_calibration}
        if reported_io_calibration
        else None,
    )
    if size_excuse is not None:
        deployed_iops_floor = reported_io_calibration.get(
            "deployed_topology_min_count_floor"
        )
        if (
            required_cluster_size is not None
            and isinstance(deployed_iops_floor, int)
            and deployed_iops_floor > required_cluster_size
        ):
            return size_excuse.model_copy(
                update={
                    "reason": (
                        "Deployed EBS IOPS evidence requires at least "
                        f"{deployed_iops_floor} nodes per zone, above required "
                        f"{required_cluster_size}"
                    ),
                    "bottleneck": Bottleneck.disk_iops,
                }
            )
        return size_excuse

    # Cassandra clusters generally should try to stay under some total number
    # of nodes. Orgs do this for all kinds of reasons such as
    #   * Security group limits. Since you must have < 500 rules if you're
    #       ingressing public ips)
    #   * Maintenance. If your restart script does one node at a time you want
    #       smaller clusters so your restarts don't take months.
    #   * Schema propagation. Since C* must gossip out changes to schema the
    #       duration of this can increase a lot with > 500 node clusters.
    max_zonal = max_regional_size // zones_per_region
    if cluster.count > max_zonal:
        excuse_context: Dict[str, Any] = {
            "zonal_count": cluster.count,
            "max_zonal": max_zonal,
            "needed_disk_gib": needed_disk_gib,
            "disk_per_node_gib": effective_disk_per_node_gib,
        }
        if reported_io_calibration:
            excuse_context["ebs_io_calibration"] = reported_io_calibration
        deployed_iops_floor = reported_io_calibration.get(
            "deployed_topology_min_count_floor"
        )
        if isinstance(deployed_iops_floor, int) and deployed_iops_floor > max_zonal:
            return Excuse(
                instance=instance.name,
                drive=drive_name,
                reason=(
                    "Deployed EBS IOPS evidence requires at least "
                    f"{deployed_iops_floor} nodes per zone, above max "
                    f"{max_zonal} per zone"
                ),
                context=excuse_context,
                bottleneck=Bottleneck.disk_iops,
            )
        return Excuse(
            instance=instance.name,
            drive=drive_name,
            reason=(
                f"Cluster too large: {cluster.count} nodes > max {max_zonal} per zone"
            ),
            context=excuse_context,
            bottleneck=Bottleneck.disk_capacity,
        )

    # Calculate service costs (network + backup)
    cap_services = NflxCassandraCapacityModel.service_costs(
        service_type=NflxCassandraCapacityModel.service_name,
        context=context,
        desires=desires,
        extra_model_arguments={
            "copies_per_region": copies_per_region,
            "backup_retention_days": backup_retention_days,
            "keyspace_topology": keyspace_topology,
        },
    )

    zonal_clusters = [cluster] * zones_per_region
    cap_services.extend(
        NflxCassandraCapacityModel.node_service_costs(
            service_type=NflxCassandraCapacityModel.service_name,
            context=context,
            extra_model_arguments={"table_count": table_count},
            zonal_clusters=zonal_clusters,
        )
    )

    # Account for the clusters, backup, and network costs
    cluster_costs = NflxCassandraCapacityModel.cluster_costs(
        service_type=NflxCassandraCapacityModel.service_name,
        zonal_clusters=zonal_clusters,
    )
    # annual_costs combines cluster infra + services for the Clusters object
    annual_costs = {**cluster_costs}
    annual_costs.update({s.service_type: s.annual_cost for s in cap_services})

    clusters = Clusters(
        annual_costs=annual_costs,
        zonal=zonal_clusters,
        regional=[],
        services=cap_services,
    )

    # Apply penalties only to compute (cluster infrastructure) costs, not
    # service costs (network, backup). Service costs are fixed regardless of
    # instance choice, so penalizing them inflates the effective threshold —
    # e.g. a 10% penalty on $700K total when services are $600K acts as a
    # 47% penalty on the $100K compute component.
    total_penalty = sum(penalties.values())
    compute_cost = float(sum(cluster_costs.values()))
    service_cost = float(sum(s.annual_cost for s in cap_services))
    plan_rank = compute_cost * (1 + total_penalty) + service_cost

    return CapacityPlan(
        requirements=Requirements(zonal=[requirement] * zones_per_region),
        candidate_clusters=clusters,
        rank=plan_rank,
    )


# C* LCS has 160 MiB sstables by default and 10 sstables per level
def _cass_io_per_read(
    node_size_gib: float,
    sstable_size_mb: int = 160,
    read_io_per_lcs_level: float = CASSANDRA_READ_IO_PER_LCS_LEVEL,
) -> float:
    gb = node_size_gib * 1024
    sstables = max(1, gb // sstable_size_mb)
    # 10 sstables per level, plus 1 for L0 (avg)
    levels = 1 + int(math.ceil(math.log(sstables, 10)))
    # Index summaries, Bloom filters, and key-cache hits avoid a second disk
    # operation on some level probes. Model that as an average while retaining
    # one data read per level as the lower bound.
    return read_io_per_lcs_level * levels


def _target_rf(desires: CapacityDesires, user_copies: Optional[int]) -> int:
    if user_copies is not None:
        assert user_copies > 0
        return user_copies

    # Due to the relaxed durability and consistency requirements we can
    # run with RF=2
    consistency = desires.query_pattern.access_consistency.same_region
    if (
        desires.data_shape.durability_slo_order.mid < 1000
        and consistency is not None
        and consistency.target_consistency != AccessConsistency.read_your_writes
    ):
        return 2
    return 3


def _adaptive_storage_buffer_ratio(
    zonal_data_gib: float,
    max_ratio: float = 4.0,
    min_ratio: float = 2.0,
    midpoint_gib: float = 10_000,
    steepness: float = 0.8,
) -> float:
    """Logistic decay from max_ratio to min_ratio as data size grows.

    Large clusters have enormous absolute headroom even at lower ratios,
    so a fixed 4x buffer over-provisions them and rejects cheaper instance
    types that physically fit the data.
    """
    if zonal_data_gib <= 0:
        return max_ratio
    x = math.log(zonal_data_gib / midpoint_gib) * steepness
    t = 1.0 / (1.0 + math.exp(-x))
    return max_ratio - t * (max_ratio - min_ratio)


def _estimate_zonal_data_gib(user_desires: CapacityDesires, rf: int) -> float:
    """Estimate compressed on-disk bytes for one zone.

    Prefers actual current_clusters data; falls back to estimated_state_size_gib
    divided by compression ratio (matching the on-disk units of the first path).
    """
    if (
        user_desires.current_clusters is not None
        and user_desires.current_clusters.zonal
    ):
        cc = user_desires.current_clusters.zonal[0]
        if (
            cc.disk_utilization_gib is not None
            and cc.disk_utilization_gib.mid > 0
            and cc.cluster_instance_count is not None
        ):
            return cc.disk_utilization_gib.mid * cc.cluster_instance_count.mid

    if user_desires.data_shape is not None:
        state = user_desires.data_shape.estimated_state_size_gib
        if state.mid > 0:
            # Use state size as-is with the user's compression ratio.
            # estimated_compression_ratio defaults to 1.0 (no compression)
            # when unset, so this path naturally operates in logical GiB.
            # The adaptive buffer midpoint is calibrated for this.
            cr = user_desires.data_shape.estimated_compression_ratio.mid
            return state.mid / max(cr, 1.0) * rf / 3

    return 0.0


def _adaptive_compute_buffer_ratio(
    write_weighted_throughput_mbps: float,
    max_ratio: float = 1.5,
    min_ratio: float = 1.3,
    midpoint_mbps: float = 100.0,
    steepness: float = 0.8,
) -> float:
    """Logistic decay from max_ratio to min_ratio as write-weighted throughput grows.

    At high throughput, sqrt staffing provides natural statistical multiplexing
    headroom. Uses write-weighted throughput (read MB/s + 3x write MB/s) to
    account for both operation size and write CPU overhead (memtable flushes,
    compaction pressure scale with write size, not just write count).
    """
    if write_weighted_throughput_mbps <= 0:
        return max_ratio
    x = math.log(write_weighted_throughput_mbps / midpoint_mbps) * steepness
    t = 1.0 / (1.0 + math.exp(-x))
    return max_ratio - t * (max_ratio - min_ratio)


class NflxCassandraArguments(BaseModel):
    """Configuration arguments for the Netflix Cassandra capacity model.

    This model centralizes all tunable parameters with their defaults.
    Use `from_extra_model_arguments()` to parse a dict into a validated instance.
    """

    copies_per_region: Optional[int] = Field(
        default=None,
        gt=0,
        description="How many copies of the data will exist e.g. RF=3. If unsupplied"
        " this will be deduced from durability and consistency desires",
    )
    keyspace_topology: Optional[CassandraKeyspaceTopology] = Field(
        default=None,
        description="Complete Cassandra fleet topology. When supplied, the largest "
        "regional physical state and fleetwide traffic size every regional plan; "
        "placement membership controls regional network and backup costs.",
    )
    require_local_disks: bool = Field(
        default=False,
        description="If local (ephemeral) drives are required. When false, both "
        "local and attached drives may be considered.",
    )
    require_attached_disks: bool = Field(
        default=False,
        description="If attached (ebs) drives are required",
    )
    required_cluster_size: Optional[int] = Field(
        default=None,
        description="Require zonal clusters to be this size (force vertical scaling)",
    )
    max_rps_to_disk: int = Field(
        default=500,
        description="How many disk IOs should be allowed to hit disk per instance",
    )
    max_regional_size: int = Field(
        default=192,
        description="What is the maximum size of a cluster in this region",
    )
    max_local_data_per_node_gib: int = Field(
        default=1280,
        description="Maximum data per node for local disk instances (GiB)",
    )
    max_attached_data_per_node_gib: int = Field(
        default=CASSANDRA_MAX_ATTACHED_DATA_PER_NODE_GIB,
        description="Maximum data per node for attached disk instances (GiB). "
        "Provisioned volume size still includes the disk-utilization buffer.",
    )
    max_write_buffer_percent: float = Field(
        default=0.25,
        description="The amount of heap memory that can be used to buffer writes. "
        "Note that if there are more than 100k writes this will "
        "automatically adjust to 0.5",
    )
    max_table_buffer_percent: float = Field(
        default=0.11,
        description="How much of heap memory can be used for a single table. "
        "Note that if there are more than 100k writes this will "
        "automatically adjust to 0.2",
    )
    large_instance_regret: float = Field(
        default=0.2,
        description="Graduated cost penalty for instance sizes above 8xlarge. "
        "Adds penalty * max(0, (normalized_size - 8) / 8) * cost to the "
        "effective sort cost. Prevents AWS pricing rounding from favoring "
        "larger instances. Set to 0 to disable.",
    )
    ephemeral_maintenance_regret: float = Field(
        default=0.2,
        ge=0,
        description="Baseline compute-cost penalty for local-disk plans and the "
        "start of its data-per-node growth. Attached storage can grow and be "
        "replaced independently of compute, so local disks must provide meaningful "
        "savings to be preferred. The penalty caps at 1.5 times this value. Set to "
        "0 to disable.",
    )
    different_family_regret: float = Field(
        default=0.10,
        description="Minimum annual savings threshold to justify switching "
        "instance families (e.g. m6id -> c6id). Reservations are "
        "family-specific, so switching means paying on-demand (~2.8x "
        "reserved) until new reservations are procured. Empirical: "
        "10% balances migration friction (on-demand premium for ~1-2 "
        "months) against locking in suboptimal families. Increase to "
        "0.15-0.20 for risk-averse clusters. Only applies when "
        "current_clusters is set. Set to 0 to disable.",
    )
    max_page_cache_gib: float = Field(
        default=DEFAULT_MAX_PAGE_CACHE_GIB,
        description="Soft maximum page cache (GiB) to assume per node after "
        "heap and base reserves. Normal page cache is a per-node layout target, "
        "not an aggregate node-count requirement; explicit memory-preserve can "
        "still make existing page cache hard.",
    )
    table_count: int = Field(
        default=10,
        ge=0,
        description="Application (non-system) tables in the cluster. Every node "
        "reports per-table metrics for each table, so this scales the "
        "atlas.series cost. Supply the real count; the default is a placeholder.",
    )
    backup_retention_days: Optional[float] = Field(
        default=None,
        ge=0,
        description="Effective backup retention in days for write-throughput backup "
        "cost. None uses the 14.0-day default derived from LCS production clusters; "
        "zero disables backup cost; a positive value sets the effective regional "
        "retention. Use a lower positive value for TWCS or aggressive TTL workloads "
        "where SSTables expire before retention matters.",
    )
    min_instance_ram_gib_exclusive: float = Field(
        default=16.0,
        description="Exclusive minimum instance RAM (GiB) for Cassandra candidates. "
        "Candidates with ram_gib <= this value are rejected.",
    )
    adaptive_storage_buffer: bool = Field(
        default=True,
        description="Use a data-size-adaptive storage buffer instead of the fixed 4x. "
        "Large clusters get a lower ratio (down to min_storage_buffer_ratio) "
        "because they already have enormous absolute headroom in GiB.",
    )
    max_storage_buffer_ratio: float = Field(
        default=4.0,
        description="Storage buffer ratio for tiny clusters (adaptive upper bound).",
    )
    min_storage_buffer_ratio: float = Field(
        default=2.0,
        description="Storage buffer ratio for very large clusters (adaptive lower bound).",
    )

    adaptive_compute_buffer: bool = Field(
        default=True,
        description="Use a traffic-adaptive compute buffer instead of fixed 1.5x. "
        "Large clusters get a lower ratio (down to min_compute_buffer_ratio) "
        "because sqrt staffing provides natural headroom at scale.",
    )
    max_compute_buffer_ratio: float = Field(
        default=1.5,
        description="Compute success buffer for tiny clusters (adaptive upper bound).",
    )
    min_compute_buffer_ratio: float = Field(
        default=1.3,
        description="Compute success buffer for very large clusters (adaptive lower bound).",
    )
    cluster_size_mode: Optional[CassandraClusterSizeMode] = Field(
        default=CassandraClusterSizeMode.unrestricted,
        description="Optional override for zonal Cassandra cluster count rounding. "
        "When unset, all tiers are unrestricted. 'doubling' rounds by repeatedly "
        "doubling from the non-power-of-two current size, or by using the next power "
        "of two for new clusters. It does not use required_cluster_size as the "
        "doubling base. 'unrestricted' disables cluster-size rounding for all tiers.",
    )
    allow_ebs_volume_shrink: bool = Field(
        default=False,
        description="Allow existing Cassandra clusters on attached EBS volumes to "
        "recommend a smaller attached volume when requirements shrink. Defaults "
        "false to preserve the current EBS per-node disk floor.",
    )
    max_disk_utilization: float = Field(
        default=CASSANDRA_MAX_DISK_UTILIZATION,
        gt=0,
        le=1.0,
        description="Maximum planned disk utilization for provisioned Cassandra "
        f"clusters. Defaults to {CASSANDRA_MAX_DISK_UTILIZATION:.0%}. "
        "Lower values are more conservative; higher values allow denser current "
        "shape planning.",
    )
    initial_ebs_physical_state_gib: Optional[float] = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Unreplicated compressed regional initial state for a new "
        "EBS provisioning, overriding the estimated_state_size_gib midpoint "
        "divided by the compression midpoint. Requires "
        "provisioning_lifecycle=new. Node count fits the larger of requested "
        "disk demand and initial allocation under the per-node density limit.",
    )
    provisioning_lifecycle: Literal["new", "existing"] = Field(
        default="existing",
        description="Mark a new provisioning. New EBS clusters buy the "
        "compressed regional midpoint volume in both certain and uncertain "
        "planning. Existing is the safe default; current-cluster inventory "
        "always takes precedence, and keyspace_topology plans stay on sampled "
        "demand unless initial_ebs_physical_state_gib is set.",
    )
    read_io_per_lcs_level: float = Field(
        default=CASSANDRA_READ_IO_PER_LCS_LEVEL,
        ge=1.0,
        allow_inf_nan=False,
        description="Average physical read I/Os per LCS level probe. The default "
        "assumes index summaries, Bloom filters, and key-cache hits avoid some "
        "index reads while retaining one data read per level as a lower bound. "
        "At the default 90% IOPS target, 1.8 modeled I/Os still provision two "
        "I/Os per level.",
    )
    min_ebs_iops_per_node: int = Field(
        default=CASSANDRA_MIN_EBS_IOPS_PER_NODE,
        ge=3_000,
        le=CASSANDRA_GP3_MAX_IOPS_PER_VOLUME,
        description="Minimum provisioned gp3 IOPS per Cassandra node.",
    )
    max_ebs_iops_per_node: int = Field(
        default=CASSANDRA_MAX_EBS_IOPS_PER_NODE,
        ge=3_000,
        le=CASSANDRA_GP3_MAX_IOPS_PER_VOLUME,
        description="Maximum provisioned gp3 IOPS considered per Cassandra node.",
    )
    min_ebs_throughput_mib_per_s: int = Field(
        default=CASSANDRA_MIN_EBS_THROUGHPUT_MIB_PER_S,
        ge=125,
        le=2_000,
        description="Minimum provisioned gp3 throughput per node in MiB/s.",
    )
    max_ebs_throughput_mib_per_s: int = Field(
        default=CASSANDRA_MAX_EBS_THROUGHPUT_MIB_PER_S,
        ge=125,
        le=2_000,
        description="Maximum gp3 throughput considered per node in MiB/s.",
    )
    iops_workload_profile: CassandraIopsWorkloadProfile = Field(
        default=CassandraIopsWorkloadProfile.kv,
        description="Workload family used to select the attached-storage IOPS "
        "fallback before deployment telemetry exists. An explicit "
        "read_io_per_lcs_level always wins.",
    )
    ebs_iops_evidence: Optional[CassandraEbsIopsEvidence] = Field(
        default=None,
        description="EBS observation for the current deployment in the planning "
        "region. observed_regional_workload describes current traffic during the "
        "same measurement window as peak_iops_per_node, not the target workload in "
        "query_pattern. Mean request sizes are optional and fall back to the "
        "planning query pattern. The planner derives instance, drive, node count, "
        "region, and topology from current_clusters and planner context.",
    )

    @model_validator(mode="after")
    def _check_storage_buffer_bounds(self) -> "NflxCassandraArguments":
        if self.min_storage_buffer_ratio > self.max_storage_buffer_ratio:
            raise ValueError(
                f"min_storage_buffer_ratio ({self.min_storage_buffer_ratio}) "
                f"must be <= max_storage_buffer_ratio ({self.max_storage_buffer_ratio})"
            )
        return self

    @model_validator(mode="after")
    def _check_initial_ebs_state_is_new(self) -> "NflxCassandraArguments":
        if (
            self.initial_ebs_physical_state_gib is not None
            and self.provisioning_lifecycle != "new"
        ):
            raise ValueError(
                "initial_ebs_physical_state_gib requires provisioning_lifecycle=new"
            )
        return self

    @model_validator(mode="after")
    def _check_ebs_performance_bounds(self) -> "NflxCassandraArguments":
        if self.min_ebs_iops_per_node > self.max_ebs_iops_per_node:
            raise ValueError("min_ebs_iops_per_node must be <= max_ebs_iops_per_node")
        if self.min_ebs_throughput_mib_per_s > self.max_ebs_throughput_mib_per_s:
            raise ValueError(
                "min_ebs_throughput_mib_per_s must be <= max_ebs_throughput_mib_per_s"
            )
        return self

    @model_validator(mode="after")
    def _check_compute_buffer_bounds(self) -> "NflxCassandraArguments":
        if self.min_compute_buffer_ratio > self.max_compute_buffer_ratio:
            raise ValueError(
                f"min_compute_buffer_ratio ({self.min_compute_buffer_ratio}) "
                f"must be <= max_compute_buffer_ratio ({self.max_compute_buffer_ratio})"
            )
        return self

    @classmethod
    def from_extra_model_arguments(
        cls, extra_model_arguments: Dict[str, Any]
    ) -> "NflxCassandraArguments":
        """Parse extra_model_arguments dict into a validated NflxCassandraArguments.

        This centralizes default values - any field not in extra_model_arguments
        will use the default defined in this model.

        Handles legacy field name mappings:
        - max_local_disk_gib -> max_local_data_per_node_gib (if not explicitly set)
        """
        # Handle legacy field name: max_local_disk_gib -> max_local_data_per_node_gib
        args = dict(extra_model_arguments)
        if "max_local_data_per_node_gib" not in args and "max_local_disk_gib" in args:
            args["max_local_data_per_node_gib"] = args["max_local_disk_gib"]

        if (
            "read_io_per_lcs_level" not in args
            and args.get("iops_workload_profile") == CassandraIopsWorkloadProfile.ts
        ):
            args["read_io_per_lcs_level"] = CASSANDRA_TIME_SERIES_READ_IO_PER_LCS_LEVEL

        # Pydantic will use defaults for any missing fields
        return cls.model_validate(args)


class NflxCassandraCapacityModel(CapacityModel, CostAwareModel):
    service_name = "cassandra"
    cluster_type = "cassandra"

    def __init__(self) -> None:
        pass

    @staticmethod
    def allowed_cloud_drives() -> Tuple[Optional[str], ...]:
        return ("gp3",)

    @staticmethod
    def get_required_cluster_size(
        tier: int, extra_model_arguments: Dict[str, Any]
    ) -> Optional[int]:
        required_cluster_size: Optional[int] = (
            math.ceil(extra_model_arguments["required_cluster_size"])
            if "required_cluster_size" in extra_model_arguments
            else None
        )

        if tier not in CRITICAL_TIERS or required_cluster_size is None:
            return required_cluster_size

        # If the upstream explicitly set a cluster size, make sure it is
        # at least CRITICAL_TIER_MIN_CLUSTER_SIZE. We cannot do a max
        # of the two because the horizontal scaling is disabled
        if required_cluster_size < CRITICAL_TIER_MIN_CLUSTER_SIZE:
            raise ValueError(
                f"Required cluster size must be at least "
                f"{CRITICAL_TIER_MIN_CLUSTER_SIZE=} when "
                f"service tier({tier}) is a "
                f"critical tier({CRITICAL_TIERS}). "
                f"If it is an existing cluster, horizontally "
                f"scale the cluster to be >= "
                f"{CRITICAL_TIER_MIN_CLUSTER_SIZE}"
            )

        return required_cluster_size

    @staticmethod
    def service_costs(
        service_type: str,
        context: RegionContext,
        desires: CapacityDesires,
        extra_model_arguments: Dict[str, Any],
    ) -> List[ServiceCapacity]:
        """Estimate Cassandra network and backup costs for one regional plan.

        Cassandra treats the query pattern's write rate as a fleetwide total for
        service costing. Each regional plan returns its additive share of network
        and backup write-throughput costs so summing all regions recovers the
        fleetwide cost. The schema-backed ``backup_retention_days`` argument owns
        backup inclusion and retention; it does not affect network costs.
        """
        args = NflxCassandraArguments.from_extra_model_arguments(extra_model_arguments)
        if args.keyspace_topology is not None:
            topology = args.keyspace_topology
            placements = [
                placement
                for placement in topology.placements
                if topology.planning_region in placement.regions
            ]
            if not placements:
                return [
                    ServiceCapacity(
                        service_type=f"{service_type}.cost.placements",
                        annual_cost=0,
                        service_params={"contract_version": 1, "placement_count": 0},
                    )
                ]

            services_by_type: Dict[str, ServiceCapacity] = {}
            blob = context.services.get("blob.standard")
            charge_backup = (
                args.backup_retention_days != 0
                and desires.data_shape.durability_slo_order.mid >= 1000
                and blob is not None
            )
            backup_daily_write_gib = 0.0
            backup_placements: List[Dict[str, Any]] = []

            for placement in placements:
                placement_params = {
                    **placement.model_dump(mode="json"),
                    "replicated_region_count": placement.replicated_region_count,
                }
                placement_desires = desires.model_copy(deep=True)
                placement_desires.query_pattern.estimated_write_per_second = (
                    certain_float(placement.write_per_second)
                )
                placement_desires.data_shape.estimated_state_size_gib = certain_float(
                    placement.logical_state_size_gib
                )
                placement_context = context.model_copy(
                    update={"num_regions": placement.replicated_region_count}
                )
                placement_arguments = dict(extra_model_arguments)
                placement_arguments.pop("keyspace_topology", None)
                placement_arguments["copies_per_region"] = placement.copies_per_region
                placement_arguments["backup_retention_days"] = 0

                for service in NflxCassandraCapacityModel.service_costs(
                    service_type,
                    placement_context,
                    placement_desires,
                    placement_arguments,
                ):
                    placement_service_params = service.service_params.copy()
                    placement_service_params.pop("num_regions", None)
                    aggregate = services_by_type.setdefault(
                        service.service_type,
                        ServiceCapacity(
                            service_type=service.service_type,
                            annual_cost=0,
                            service_params={
                                "contract_version": 1,
                                "placement_count": len(placements),
                                "placements": [],
                                "write_size_defaulted": service.service_params.get(
                                    "write_size_defaulted", False
                                ),
                            },
                        ),
                    )
                    aggregate.annual_cost += service.annual_cost
                    aggregate.service_params["placements"].append(
                        {
                            **placement_params,
                            "annual_cost": service.annual_cost,
                            **placement_service_params,
                        }
                    )

                if charge_backup:
                    wire_write_size = _cassandra_wire_write_size(
                        placement_desires.query_pattern.estimated_mean_write_size_bytes.mid
                    )
                    daily_write_gib = (
                        placement.write_per_second * wire_write_size * 86400
                    ) / ((1024**3) * placement.replicated_region_count)
                    backup_daily_write_gib += daily_write_gib
                    backup_placements.append(
                        {
                            **placement_params,
                            "daily_write_gib": round(daily_write_gib, 1),
                        }
                    )

            if charge_backup:
                assert blob is not None
                retention_days = (
                    _DEFAULT_BACKUP_RETENTION_DAYS
                    if args.backup_retention_days is None
                    else args.backup_retention_days
                )
                # Sizing desires use the fleet maximum; the topology preserves
                # measured regional skew for snapshot attribution.
                snapshot_gib = max(
                    1,
                    math.ceil(
                        topology.physical_state_size_gib_by_region[
                            topology.planning_region
                        ]
                        / context.zones_in_region
                    ),
                )
                total_gib = snapshot_gib + backup_daily_write_gib * retention_days
                backup_type = f"{service_type}.backup.{blob.name}"
                services_by_type[backup_type] = ServiceCapacity(
                    service_type=backup_type,
                    annual_cost=blob.annual_cost_gib(total_gib),
                    service_params={
                        "contract_version": 1,
                        "placement_count": len(placements),
                        "snapshot_gib": snapshot_gib,
                        "daily_write_gib": round(backup_daily_write_gib, 1),
                        "retention_days": retention_days,
                        "write_size_defaulted": _is_write_size_defaulted(desires),
                        "placements": backup_placements,
                    },
                )

            return list(services_by_type.values())

        copies_per_region = _target_rf(desires, args.copies_per_region)

        # Compute overhead-adjusted wire write size for CRR network cost.
        # Cassandra mutations carry ~900B fixed overhead plus 1.42x proportional
        # overhead vs raw app payload. See module-level constants for derivation.
        current_write_size = desires.query_pattern.estimated_mean_write_size_bytes.mid
        wire_write_size = _cassandra_wire_write_size(current_write_size)
        write_size_defaulted = _is_write_size_defaulted(desires)

        # Adjust desires to use wire write size for network cost calculation.
        # We copy desires rather than modifying the shared function in common.py,
        # since the overhead is Cassandra-specific (other models use
        # network_services() with their own wire formats).
        query_pattern = desires.query_pattern.model_copy(
            update={"estimated_mean_write_size_bytes": certain_int(wire_write_size)}
        )
        adjusted_desires = desires.model_copy(update={"query_pattern": query_pattern})

        services: List[ServiceCapacity] = []

        # TODO(homatthew): Move cost confidence/warning signals to a top-level
        # field on CapacityPlan (e.g., cost_warnings or cost_metadata). This is
        # part of a larger explainability feature for the capacity planner —
        # surfacing which costs are estimated vs measured, which inputs were
        # defaulted, and how confident the model is in each cost component.
        # For now, service_params carries the flag per-service.
        net_services = network_services(
            service_type, context, adjusted_desires, copies_per_region
        )
        for svc in net_services:
            if svc.service_type == f"{service_type}.net.intra.region":
                svc.annual_cost /= max(context.num_regions, 1)
            svc.service_params["write_size_defaulted"] = write_size_defaulted
        services.extend(net_services)

        if (
            args.backup_retention_days != 0
            and desires.data_shape.durability_slo_order.mid >= 1000
        ):
            blob = context.services.get("blob.standard", None)
            if blob:
                # Snapshot component: data-at-rest per zone
                backup_disk_gib = max(
                    1,
                    _get_disk_from_desires(desires, copies_per_region)
                    // context.zones_in_region,
                )

                # Write-throughput component: backup storage is dominated by
                # continuous SSTable uploads, not just the data-at-rest snapshot.
                # Uses overhead-adjusted wire size because SSTables include
                # full serialized mutations (cell metadata, timestamps, bloom
                # filter contributions), not just raw app payload.
                wps = desires.query_pattern.estimated_write_per_second.mid
                write_region_count = max(context.num_regions, 1)
                daily_write_gib = (wps * wire_write_size * 86400) / (
                    (1024**3) * write_region_count
                )
                retention_days = (
                    _DEFAULT_BACKUP_RETENTION_DAYS
                    if args.backup_retention_days is None
                    else args.backup_retention_days
                )

                # Total = state snapshot + retained write volume
                backup_total_gib = backup_disk_gib + daily_write_gib * retention_days

                services.append(
                    ServiceCapacity(
                        service_type=f"{service_type}.backup.{blob.name}",
                        annual_cost=blob.annual_cost_gib(backup_total_gib),
                        service_params={
                            "snapshot_gib": backup_disk_gib,
                            "daily_write_gib": round(daily_write_gib, 1),
                            "retention_days": retention_days,
                            "write_size_defaulted": write_size_defaulted,
                        },
                    )
                )

        return services

    @classmethod
    def node_service_costs(
        cls,
        service_type: str,
        context: RegionContext,
        extra_model_arguments: Dict[str, Any],
        zonal_clusters: Sequence[ClusterCapacity] = (),
        regional_clusters: Sequence[ClusterCapacity] = (),
    ) -> List[ServiceCapacity]:
        """Price this region's Atlas series: nodes x series per node."""
        # Public pricing lists atlas.series at $0 so the shape survives for a
        # runtime price override; an unpriced service adds no cost line.
        atlas = context.services.get("atlas.series")
        if atlas is None or atlas.annual_cost_per_series == 0:
            return []
        args = NflxCassandraArguments.from_extra_model_arguments(extra_model_arguments)
        node_count = sum(
            cluster.count
            for cluster in zonal_clusters
            if cluster.cluster_type == cls.cluster_type
        )
        series_per_node = (
            _ATLAS_SERIES_PER_NODE + args.table_count * _ATLAS_SERIES_PER_TABLE
        )
        return [
            ServiceCapacity(
                service_type=f"{service_type}.atlas.series",
                annual_cost=atlas.annual_cost_per_series * node_count * series_per_node,
                service_params={
                    "node_count": node_count,
                    "table_count": args.table_count,
                    "series_per_node": series_per_node,
                },
            )
        ]

    @staticmethod
    def capacity_plan(
        instance: Instance,
        drive: Drive,
        context: RegionContext,
        desires: CapacityDesires,
        extra_model_arguments: Dict[str, Any],
    ) -> Union[CapacityPlan, Excuse, None]:
        # Parse extra_model_arguments into a validated model with centralized defaults
        args = NflxCassandraArguments.from_extra_model_arguments(extra_model_arguments)
        if (
            args.ebs_iops_evidence is not None
            and _get_current_cluster_size(desires) <= 0
        ):
            raise ValueError(
                "deployed-topology EBS evidence requires a current deployed cluster"
            )

        planning_desires = desires
        if args.keyspace_topology is None:
            copies_per_region = _target_rf(desires, args.copies_per_region)
        else:
            planning_desires, copies_per_region = _desires_with_keyspace_topology(
                desires, args.keyspace_topology
            )

        # Validate required_cluster_size for critical tiers
        required_cluster_size: Optional[int] = (
            NflxCassandraCapacityModel.get_required_cluster_size(
                desires.service_tier, extra_model_arguments
            )
        )

        # Apply caps to buffer percentages
        max_write_buffer_percent = min(0.5, args.max_write_buffer_percent)
        max_table_buffer_percent = min(0.5, args.max_table_buffer_percent)

        # Adjust heap defaults for high write clusters
        if (
            planning_desires.query_pattern.estimated_write_per_second.mid >= 100_000
            and planning_desires.data_shape.estimated_state_size_gib.mid >= 100
        ):
            max_write_buffer_percent = max(0.5, max_write_buffer_percent)
            max_table_buffer_percent = max(0.2, max_table_buffer_percent)

        result = _estimate_cassandra_cluster_zonal(
            instance=instance,
            drive=drive,
            context=context,
            desires=planning_desires,
            zones_per_region=context.zones_in_region,
            copies_per_region=copies_per_region,
            require_local_disks=args.require_local_disks,
            require_attached_disks=args.require_attached_disks,
            required_cluster_size=required_cluster_size,
            max_rps_to_disk=args.max_rps_to_disk,
            max_regional_size=args.max_regional_size,
            max_local_data_per_node_gib=args.max_local_data_per_node_gib,
            max_attached_data_per_node_gib=args.max_attached_data_per_node_gib,
            max_write_buffer_percent=max_write_buffer_percent,
            max_table_buffer_percent=max_table_buffer_percent,
            cluster_size_mode=args.cluster_size_mode
            or CassandraClusterSizeMode.unrestricted,
            allow_ebs_volume_shrink=args.allow_ebs_volume_shrink,
            large_instance_regret=args.large_instance_regret,
            ephemeral_maintenance_regret=args.ephemeral_maintenance_regret,
            different_family_regret=args.different_family_regret,
            max_page_cache_gib=args.max_page_cache_gib,
            backup_retention_days=args.backup_retention_days,
            keyspace_topology=args.keyspace_topology,
            max_disk_utilization=args.max_disk_utilization,
            initial_ebs_physical_state_gib=_initial_ebs_physical_state_gib(
                desires, args
            ),
            min_instance_ram_gib_exclusive=args.min_instance_ram_gib_exclusive,
            ebs_iops_evidence=args.ebs_iops_evidence,
            read_io_per_lcs_level=args.read_io_per_lcs_level,
            min_ebs_iops_per_node=args.min_ebs_iops_per_node,
            max_ebs_iops_per_node=args.max_ebs_iops_per_node,
            min_ebs_throughput_mib_per_s=(args.min_ebs_throughput_mib_per_s),
            max_ebs_throughput_mib_per_s=(args.max_ebs_throughput_mib_per_s),
            table_count=args.table_count,
        )

        return result

    @staticmethod
    def uncertain_sample_arguments(
        desires: CapacityDesires, extra_model_arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        # Pin the purchase to the base midpoint before sampling; samples still
        # determine topology and have their own volume cost for uncertain regret.
        args = NflxCassandraArguments.from_extra_model_arguments(extra_model_arguments)
        initial_gib = _initial_ebs_physical_state_gib(desires, args)
        if initial_gib is None:
            return extra_model_arguments
        return {**extra_model_arguments, "initial_ebs_physical_state_gib": initial_gib}

    @staticmethod
    def plan_for_regret(plan: CapacityPlan) -> CapacityPlan:
        return _with_sampled_ebs_cost_for_regret(plan)

    @staticmethod
    def regret(
        regret_params: CapacityRegretParameters,
        optimal_plan: CapacityPlan,
        proposed_plan: CapacityPlan,
    ) -> Dict[str, float]:
        regrets = CapacityModel.regret(regret_params, optimal_plan, proposed_plan)

        # Large instances and local disks carry operational preferences in
        # uncertain planning as well as deterministic rank. Dense local nodes
        # carry an additional data-movement penalty.
        # Family migration is a fixed switching cost independent of which plan
        # is optimal, so it only biases deterministic candidate selection.
        if proposed_plan.candidate_clusters.zonal:
            params = proposed_plan.candidate_clusters.zonal[0].cluster_params
            penalties = params.get(RANK_PENALTIES, {})
            compute_cost = float(
                sum(c.annual_cost for c in proposed_plan.candidate_clusters.zonal)
            )
            for name in (
                "large_instance",
                "ephemeral_maintenance",
            ):
                if name not in penalties:
                    continue
                # Apply regret only to compute costs (same rationale as rank).
                regrets[name] = penalties[name] * compute_cost

        return regrets

    @staticmethod
    def description() -> str:
        return "Netflix Streaming Cassandra Model"

    @staticmethod
    def extra_model_arguments_schema() -> Dict[str, Any]:
        return NflxCassandraArguments.model_json_schema()

    @staticmethod
    def default_buffers(
        storage_ratio: float = 4.0, compute_ratio: float = 1.5
    ) -> Buffers:
        return Buffers(
            default=Buffer(ratio=1.5),
            desired={
                "compute": Buffer(
                    ratio=compute_ratio, components=[BufferComponent.compute]
                ),
                "storage": Buffer(
                    ratio=storage_ratio, components=[BufferComponent.storage]
                ),
                "disk_iops": Buffer(
                    ratio=1 / CASSANDRA_DISK_IOPS_TARGET_UTILIZATION,
                    components=[BufferComponent.disk_iops],
                    explanation="Reserve EBS IOPS headroom above expected peak demand",
                ),
                # Cassandra reserves headroom in both cpu and network for background
                # work and tasks
                "background": Buffer(
                    ratio=2.0,
                    components=[
                        BufferComponent.cpu,
                        BufferComponent.network,
                        BACKGROUND_BUFFER,
                    ],
                ),
            },
        )

    @staticmethod
    def default_desires(
        user_desires: CapacityDesires, extra_model_arguments: Dict[str, Any]
    ) -> CapacityDesires:
        acceptable_consistency = {
            None,
            AccessConsistency.best_effort,
            AccessConsistency.eventual,
            AccessConsistency.read_your_writes,
            AccessConsistency.never,
        }
        for key, value in user_desires.query_pattern.access_consistency:
            if value.target_consistency not in acceptable_consistency:
                raise ValueError(
                    f"Cassandra can only provide {acceptable_consistency} access."
                    f"User asked for {key}={value}"
                )

        args = NflxCassandraArguments.from_extra_model_arguments(extra_model_arguments)
        buffer_desires = user_desires
        if args.keyspace_topology is None:
            rf = _target_rf(user_desires, args.copies_per_region)
        else:
            buffer_desires, rf = _desires_with_keyspace_topology(
                user_desires, args.keyspace_topology
            )
            buffer_desires.current_clusters = None

        # Lower RF = less write compute
        if rf < 3:
            rf_write_latency = Interval(low=0.2, mid=0.6, high=2, confidence=0.98)
        else:
            rf_write_latency = Interval(low=0.4, mid=1, high=2, confidence=0.98)

        # Compute adaptive storage buffer ratio based on data size
        storage_ratio = args.max_storage_buffer_ratio
        if args.adaptive_storage_buffer:
            storage_ratio = _adaptive_storage_buffer_ratio(
                _estimate_zonal_data_gib(buffer_desires, rf),
                max_ratio=args.max_storage_buffer_ratio,
                min_ratio=args.min_storage_buffer_ratio,
            )

        # Compute adaptive compute buffer ratio based on total RPS
        compute_ratio = args.max_compute_buffer_ratio
        if args.adaptive_compute_buffer:
            # Write-weighted throughput as a proxy for CPU load. Writes are
            # ~3x more expensive per byte than reads (memtable flushes and
            # compaction pressure scale with write size, not just write count).
            qp = user_desires.query_pattern
            write_weighted_throughput_mbps = (
                qp.estimated_read_per_second.mid * qp.estimated_mean_read_size_bytes.mid
                + 3.0
                * qp.estimated_write_per_second.mid
                * qp.estimated_mean_write_size_bytes.mid
            ) / (1024 * 1024)
            compute_ratio = _adaptive_compute_buffer_ratio(
                write_weighted_throughput_mbps,
                max_ratio=args.max_compute_buffer_ratio,
                min_ratio=args.min_compute_buffer_ratio,
            )

        # By supplying these buffers we can deconstruct observed utilization into
        # load versus buffer.
        buffers = NflxCassandraCapacityModel.default_buffers(
            storage_ratio=storage_ratio,
            compute_ratio=compute_ratio,
        )
        if user_desires.query_pattern.access_pattern == AccessPattern.latency:
            return CapacityDesires(
                query_pattern=QueryPattern(
                    access_pattern=AccessPattern.latency,
                    access_consistency=GlobalConsistency(
                        same_region=Consistency(
                            target_consistency=AccessConsistency.read_your_writes,
                        ),
                        cross_region=Consistency(
                            target_consistency=AccessConsistency.eventual,
                        ),
                    ),
                    estimated_mean_read_size_bytes=Interval(
                        low=128, mid=1024, high=65536, confidence=0.95
                    ),
                    estimated_mean_write_size_bytes=Interval(
                        low=64, mid=256, high=1024, confidence=0.95
                    ),
                    # Cassandra point queries usualy take just around 2ms
                    # of on CPU time for reads and 1ms for writes
                    estimated_mean_read_latency_ms=Interval(
                        low=0.4, mid=2, high=5, confidence=0.98
                    ),
                    estimated_mean_write_latency_ms=rf_write_latency,
                    # Assume point queries, "Single digit milliseconds SLO"
                    read_latency_slo_ms=FixedInterval(
                        minimum_value=0.2,
                        maximum_value=10,
                        low=0.4,
                        mid=2,
                        high=5,
                        confidence=0.98,
                    ),
                    write_latency_slo_ms=FixedInterval(
                        minimum_value=0.2,
                        maximum_value=10,
                        low=0.4,
                        mid=1,
                        high=4,
                        confidence=0.98,
                    ),
                ),
                # Most latency sensitive cassandra clusters are in the
                # < 1TiB range
                data_shape=DataShape(
                    estimated_state_size_gib=Interval(
                        low=10, mid=100, high=1000, confidence=0.98
                    ),
                    # Cassandra compresses with LZ4 by default
                    estimated_compression_ratio=Interval(
                        minimum_value=1.1,
                        maximum_value=8,
                        low=2,
                        mid=3,
                        high=5,
                        confidence=0.98,
                    ),
                    # We dynamically allocate the C* JVM memory in the plan
                    # but account for the Priam sidecar here
                    reserved_instance_app_mem_gib=4,
                ),
                buffers=buffers,
            )
        else:
            return CapacityDesires(
                query_pattern=QueryPattern(
                    access_pattern=AccessPattern.throughput,
                    access_consistency=GlobalConsistency(
                        same_region=Consistency(
                            target_consistency=AccessConsistency.read_your_writes,
                        ),
                        cross_region=Consistency(
                            target_consistency=AccessConsistency.eventual,
                        ),
                    ),
                    estimated_mean_read_size_bytes=Interval(
                        low=128, mid=1024, high=65536, confidence=0.95
                    ),
                    estimated_mean_write_size_bytes=Interval(
                        low=128, mid=1024, high=65536, confidence=0.95
                    ),
                    # Cassandra scan queries usually take longer
                    estimated_mean_read_latency_ms=Interval(
                        low=0.2, mid=5, high=20, confidence=0.98
                    ),
                    # Usually throughput clusters are running RF=2
                    # Maybe revise this?
                    estimated_mean_write_latency_ms=Interval(
                        low=0.2, mid=0.6, high=2, confidence=0.98
                    ),
                    # Assume they're scanning -> slow reads
                    read_latency_slo_ms=FixedInterval(
                        minimum_value=1,
                        maximum_value=100,
                        low=2,
                        mid=8,
                        high=90,
                        confidence=0.98,
                    ),
                    # Assume they're doing BATCH writes
                    write_latency_slo_ms=FixedInterval(
                        minimum_value=0.5,
                        maximum_value=20,
                        low=1,
                        mid=2,
                        high=8,
                        confidence=0.98,
                    ),
                ),
                data_shape=DataShape(
                    estimated_state_size_gib=Interval(
                        low=100, mid=1000, high=4000, confidence=0.98
                    ),
                    # Cassandra compresses with LZ4 by default
                    estimated_compression_ratio=Interval(
                        low=2, mid=3, high=5, confidence=0.98
                    ),
                    # We dynamically allocate the C* JVM memory in the plan
                    # but account for the Priam sidecar here
                    reserved_instance_app_mem_gib=4,
                ),
                buffers=buffers,
            )


nflx_cassandra_capacity_model = NflxCassandraCapacityModel()
