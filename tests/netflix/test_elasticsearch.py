import math
from collections import Counter
from collections import defaultdict

import pytest
from pydantic import ValidationError

from service_capacity_modeling.capacity_planner import planner
from service_capacity_modeling.hardware import shapes
from service_capacity_modeling.interface import CapacityDesires
from service_capacity_modeling.interface import CapacityRegretParameters
from service_capacity_modeling.interface import certain_float
from service_capacity_modeling.interface import certain_int
from service_capacity_modeling.interface import CurrentClusters
from service_capacity_modeling.interface import CurrentZoneClusterCapacity
from service_capacity_modeling.interface import DataShape
from service_capacity_modeling.interface import Interval
from service_capacity_modeling.interface import QueryPattern
from service_capacity_modeling.interface import RegionContext
from service_capacity_modeling.models.org.netflix.elasticsearch import (
    NflxElasticsearchArguments,
)
from service_capacity_modeling.models.org.netflix.elasticsearch import (
    NflxElasticsearchDataCapacityModel,
)
from tests.util import assert_similar_compute

# Property test configuration for ElasticSearch model.
# See tests/netflix/PROPERTY_TESTING.md for configuration options and examples.
PROPERTY_TEST_CONFIG = {
    # "org.netflix.elasticsearch": {
    #     "extra_model_arguments": {},
    # },
}


def test_es_increasing_qps_simple():
    qps_values = (100, 100_000)
    zonal_result = defaultdict(list)
    for qps in qps_values:
        simple = CapacityDesires(
            service_tier=1,
            query_pattern=QueryPattern(
                estimated_read_per_second=Interval(
                    low=qps // 10, mid=qps, high=qps * 10, confidence=0.98
                ),
                estimated_write_per_second=Interval(
                    low=qps // 10, mid=qps, high=qps * 10, confidence=0.98
                ),
            ),
            data_shape=DataShape(
                estimated_state_size_gib=Interval(
                    low=20, mid=200, high=2000, confidence=0.98
                ),
            ),
        )

        cap_plan = planner.plan(
            model_name="org.netflix.elasticsearch",
            region="us-east-1",
            desires=simple,
            simulations=16,
            percentiles=(50,),
        )

        # Check the ES cluster
        for zonal in cap_plan.least_regret[0].candidate_clusters.zonal:
            zonal_result[zonal.cluster_type].append(zonal_summary(zonal))

    expected_families = {"r", "m", "c", "i"}
    for cluster_type in list(zonal_result.keys()):
        zonal_by_increasing_qps = zonal_result[cluster_type]

        families = {r[0] for r in zonal_by_increasing_qps}
        for f in families:
            assert f[0] in expected_families

        # Should have more CPU and Disk capacity as requirement increases
        cpu = [r[3] for r in zonal_by_increasing_qps]
        assert cpu[0] <= cpu[-1], f"cpu for {cluster_type} going down as QPS went up?"

        cost = [r[4] for r in zonal_by_increasing_qps]
        assert cost[0] <= cost[-1], (
            f"cost for {cluster_type} going down as QPS went up?"
        )

        disk = [r[5] for r in zonal_by_increasing_qps]
        assert disk[0] <= disk[-1], (
            f"disk for {cluster_type} going down as QPS went up?"
        )


def test_es_data_nodes():
    state_size_per_zone = 32000
    simple = CapacityDesires(
        service_tier=1,
        data_shape=DataShape(estimated_state_size_gib=certain_int(state_size_per_zone)),
    )
    cap_plan = planner.plan_certain(
        model_name="org.netflix.elasticsearch",
        region="us-east-1",
        desires=simple,
    )
    data_nodes = [
        req
        for req in cap_plan[0].candidate_clusters.zonal
        if "elasticsearch-data" in req.cluster_type
    ]
    expected_disk_buffer = 1.33
    max_data_per_node = 8192
    expected_shape = shapes.instance("i3en.xlarge")
    expected_drive_size_gib = (
        expected_shape.drive.size_gib if expected_shape.drive else 0
    )
    expected_nodes = math.ceil(
        state_size_per_zone / expected_drive_size_gib * expected_disk_buffer
    )
    for dn in data_nodes:
        assert_similar_compute(
            expected_shape=expected_shape,
            expected_count=expected_nodes,
            actual_shape=dn.instance,
            actual_count=dn.count,
        )
        actual_drive_size_gib = dn.instance.drive.size_gib if dn.instance.drive else 0
        actual_disk_per_zone = dn.count * actual_drive_size_gib
        assert actual_disk_per_zone >= state_size_per_zone * expected_disk_buffer

        average_state_per_node = actual_drive_size_gib / expected_disk_buffer
        assert average_state_per_node <= max_data_per_node


def test_es_simple_mean_percentiles():
    simple = CapacityDesires(
        service_tier=1,
        query_pattern=QueryPattern(
            estimated_read_per_second=Interval(
                low=100, mid=1000, high=10_000, confidence=0.98
            ),
            estimated_write_per_second=Interval(
                low=100, mid=1000, high=10_000, confidence=0.98
            ),
        ),
        data_shape=DataShape(
            estimated_state_size_gib=Interval(
                low=20, mid=200, high=2000, confidence=0.98
            ),
        ),
    )

    cap_plan = planner.plan(
        model_name="org.netflix.elasticsearch",
        region="us-east-1",
        desires=simple,
        simulations=1,
    )

    assert len(cap_plan.mean) > 0, "mean is empty"
    assert all(mean_plan for mean_plan in cap_plan.mean), (
        "One or more mean plans are empty"
    )

    assert len(cap_plan.percentiles) > 0, "percentiles are empty"
    assert all(percentile_plan for percentile_plan in cap_plan.percentiles.values()), (
        "One or more percentile plans are empty"
    )


def test_es_simple_certain():
    simple = CapacityDesires(
        service_tier=1,
        query_pattern=QueryPattern(
            estimated_read_per_second=Interval(
                low=100, mid=1000, high=10_000, confidence=0.98
            ),
            estimated_write_per_second=Interval(
                low=100, mid=1000, high=10_000, confidence=0.98
            ),
        ),
        data_shape=DataShape(
            estimated_state_size_gib=Interval(
                low=20, mid=200, high=2000, confidence=0.98
            ),
        ),
    )

    cap_plan = planner.plan_certain(
        model_name="org.netflix.elasticsearch",
        region="us-east-1",
        desires=simple,
    )

    assert len(cap_plan) > 0, "Resulting cap_plan is empty"

    for plan in cap_plan:
        assert plan, "One or more plans is empty"
        assert plan.candidate_clusters, "candidate_clusters is empty"
        assert plan.candidate_clusters.zonal, "candidate_clusters.zonal is empty"
        assert len(plan.candidate_clusters.zonal) == 9, (
            "len(candidate_clusters.zonal) != 9"
        )

        cluster_type_counts = Counter(
            zone.cluster_type for zone in plan.candidate_clusters.zonal
        )

        assert len(cluster_type_counts) == 3, "Expecting 3 cluster types"
        assert cluster_type_counts["elasticsearch-search"] == 3, (
            "Expecting exactly 3 search nodes"
        )
        assert cluster_type_counts["elasticsearch-master"] == 3, (
            "Expecting exactly 3 master nodes"
        )
        assert cluster_type_counts["elasticsearch-data"] >= 3, (
            "Expecting at least 3 data nodes"
        )


def test_es_simple_certain_state_size_only():
    estimated_state_size_gib = 10_000
    expected_allocated_disk_size_gib = (
        1.33
        * NflxElasticsearchArguments.model_fields["copies_per_region"].default
        * estimated_state_size_gib
    )

    simple = CapacityDesires(
        data_shape=DataShape(
            estimated_state_size_gib=Interval(
                low=estimated_state_size_gib,
                mid=estimated_state_size_gib,
                high=estimated_state_size_gib,
                confidence=1.0,
            ),
        ),
    )

    cap_plan = planner.plan_certain(
        model_name="org.netflix.elasticsearch",
        region="us-east-1",
        desires=simple,
    )

    assert len(cap_plan) > 0, "Resulting cap_plan is empty"

    for plan in cap_plan:
        assert plan, "One or more plans is empty"
        assert plan.candidate_clusters, "candidate_clusters is empty"
        assert plan.candidate_clusters.zonal, "candidate_clusters.zonal is empty"
        assert len(plan.candidate_clusters.zonal) == 9, (
            "len(candidate_clusters.zonal) != 9"
        )

        cluster_type_counts = Counter(
            zone.cluster_type for zone in plan.candidate_clusters.zonal
        )

        assert len(cluster_type_counts) == 3, "Expecting 3 cluster types"
        assert cluster_type_counts["elasticsearch-search"] == 3, (
            "Expecting exactly 3 search nodes"
        )
        assert cluster_type_counts["elasticsearch-master"] == 3, (
            "Expecting exactly 3 master nodes"
        )
        assert cluster_type_counts["elasticsearch-data"] >= 3, (
            "Expecting at least 3 data nodes"
        )

        # Verify total disk space for elasticsearch-data nodes
        # exceeds expected_allocated_disk_size_gib
        total_allocated_disk_gib = sum(
            zone.count
            * (
                sum(dr.size_gib for dr in zone.attached_drives)
                + (
                    zone.instance.drive.size_gib
                    if zone.instance.drive is not None
                    else 0
                )
            )
            for zone in plan.candidate_clusters.zonal
            if zone.cluster_type == "elasticsearch-data"
        )
        assert total_allocated_disk_gib >= expected_allocated_disk_size_gib, (
            f"Total disk space for elasticsearch-data nodes "
            f"({total_allocated_disk_gib} GiB) must be greater than "
            f"{expected_allocated_disk_size_gib} GiB"
        )


def zonal_summary(zlr):
    zlr_cpu = zlr.count * zlr.instance.cpu
    zlr_cost = zlr.annual_cost
    zlr_family = zlr.instance.family
    zlr_instance_name = zlr.instance.name
    zlr_drive_gib = sum(dr.size_gib for dr in zlr.attached_drives)
    if zlr.instance.drive is not None:
        zlr_drive_gib += zlr.instance.drive.size_gib
    zlr_drive_gib *= zlr.count

    return (
        zlr_family,
        zlr_instance_name,
        zlr.count,
        zlr_cpu,
        zlr_cost,
        zlr_drive_gib,
    )


def test_es_data_nodes_reject_shapes_with_no_ram_left_after_reserves():
    """A big app reserve can swallow a shape that clears the 24 GiB floor.

    r5d.xlarge has 31.7 GiB, so a 16 GiB app reserve plus the 1 GiB system
    reserve plus the 15.85 GiB heap leaves nothing for shards or filesystem
    cache. The shape has to be dropped before sizing a cluster out of it, while
    the larger r5d shapes still have room.
    """
    app_mem_gib = 16
    desires = CapacityDesires(
        service_tier=1,
        query_pattern=QueryPattern(estimated_read_per_second=certain_int(1000)),
        data_shape=DataShape(
            estimated_state_size_gib=certain_int(100),
            reserved_instance_app_mem_gib=app_mem_gib,
        ),
    )
    base_mem = app_mem_gib + desires.data_shape.reserved_instance_system_mem_gib
    usable = {
        name: shapes.instance(name).ram_gib
        - (base_mem + min(32, shapes.instance(name).ram_gib / 2))
        for name in ("r5d.xlarge", "r5d.2xlarge")
    }
    assert usable["r5d.xlarge"] <= 0 < usable["r5d.2xlarge"], (
        f"reserving {app_mem_gib} GiB must overrun only r5d.xlarge here: {usable}"
    )

    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=desires,
        instance_families=["r5d"],
    )
    assert plans, "Expected the larger r5d shapes to still have RAM left"

    for cluster in (
        cluster for plan in plans for cluster in plan.candidate_clusters.zonal
    ):
        ram_gib = cluster.instance.ram_gib
        reserved = base_mem + min(32, ram_gib / 2)
        assert ram_gib > reserved, (
            f"{cluster.instance.name} reserves {reserved} GiB of {ram_gib} GiB"
        )


def test_es_100_gib_plan_can_use_r5d_xlarge_data_nodes():
    desires = CapacityDesires(
        service_tier=1,
        query_pattern=QueryPattern(estimated_read_per_second=certain_int(1000)),
        data_shape=DataShape(estimated_state_size_gib=certain_int(100)),
    )

    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=desires,
        instance_families=["r5d"],
        num_results=1,
    )
    data_clusters = plans[0].candidate_clusters.zonal

    assert {cluster.instance.name for cluster in data_clusters} == {"r5d.xlarge"}
    assert {
        cluster.cluster_params["required_nodes_by_type"]["memory"]
        for cluster in data_clusters
    } == {1}


# A read-heavy cluster that must keep 30% of its data in memory. The heap is
# capped at 32 GiB per node, so larger nodes leave more page cache per dollar.
_MEMORY_BOUND_DESIRES = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=certain_int(50_000),
        estimated_write_per_second=certain_int(1000),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=certain_int(10_000),
        estimated_working_set_percent=certain_float(0.3),
    ),
)


def test_es_memory_bound_data_nodes_avoid_sizes_above_8xlarge():
    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=_MEMORY_BOUND_DESIRES,
        instance_families=["r6id"],
    )

    # r6id.16xlarge costs about 7% less but ranks 20% costlier
    assert {zone.instance.name for zone in plans[0].candidate_clusters.zonal} == {
        "r6id.8xlarge"
    }


@pytest.mark.parametrize(
    "instance_name,penalty", [("r6id.8xlarge", 0), ("r6id.24xlarge", 0.4)]
)
def test_es_data_node_regret_penalizes_sizes_above_8xlarge(instance_name, penalty):
    optimal, proposed = (
        planner.plan_certain(
            model_name="org.netflix.elasticsearch.node",
            region="us-east-1",
            desires=_MEMORY_BOUND_DESIRES,
            instance_families=[name],
        )[0]
        for name in ("r6id.8xlarge", instance_name)
    )

    regret_params = CapacityRegretParameters()
    regrets = NflxElasticsearchDataCapacityModel.regret(
        regret_params, optimal, proposed
    )

    cost_delta = float(
        proposed.candidate_clusters.total_annual_cost
        - optimal.candidate_clusters.total_annual_cost
    )
    spend_weight = (
        regret_params.spend.over_provision_cost
        if cost_delta >= 0
        else regret_params.spend.under_provision_cost
    )
    # Requirements match; regret includes spend and the large-instance penalty.
    assert regrets == pytest.approx(
        {
            "spend": (abs(cost_delta) * spend_weight) ** regret_params.spend.exponent,
            "disk": 0.0,
            "mem": 0.0,
            **(
                {
                    "large_instance": penalty
                    * proposed.candidate_clusters.total_annual_cost
                }
                if penalty
                else {}
            ),
        }
    )


def _current_es_desires(instance_name, count, cpu_percent, disk_gib_per_node):
    """Desires for resizing data nodes that measured the same in every zone."""
    return CapacityDesires(
        service_tier=1,
        data_shape=DataShape(
            estimated_state_size_gib=certain_int(count * disk_gib_per_node),
            estimated_compression_ratio=certain_float(1),
        ),
        current_clusters=CurrentClusters(
            zonal=[
                CurrentZoneClusterCapacity(
                    cluster_type="elasticsearch-data",
                    cluster_instance_name=instance_name,
                    cluster_instance_count=certain_int(count),
                    cpu_utilization=certain_float(cpu_percent),
                    disk_utilization_gib=certain_float(disk_gib_per_node),
                )
            ]
            * 3
        ),
    )


@pytest.mark.parametrize(
    "instance_name,cpu_percent,disk_gib_per_node,limit,expected_count",
    [
        # 10 nodes at 45% busy fit 12 at the 40% cap, with no extra reserve
        # on top of the measured CPU
        ("i4i.4xlarge", 45, 1000, "cpu", 12),
        # 20,000 GiB used fills 70% of 7 nodes' 4657 GiB drives
        ("i3en.2xlarge", 8, 2000, "disk_capacity", 7),
    ],
)
def test_es_current_cluster_sizes_to_cpu_and_disk_limits(
    instance_name, cpu_percent, disk_gib_per_node, limit, expected_count
):
    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=_current_es_desires(instance_name, 10, cpu_percent, disk_gib_per_node),
        instance_families=[instance_name],
    )

    for zone in plans[0].candidate_clusters.zonal:
        assert zone.count == expected_count
        assert zone.cluster_params["required_nodes_by_type"][limit] == expected_count


@pytest.mark.parametrize("cpu_percent,disk_gib_per_node", [(0, 1000), (45, 0)])
def test_es_current_cluster_requires_measured_cpu_and_disk(
    cpu_percent, disk_gib_per_node
):
    # The schema defaults both to 0, which must not read as an idle cluster
    with pytest.raises(ValueError, match="needs a measured cpu_utilization"):
        planner.plan_certain(
            model_name="org.netflix.elasticsearch",
            region="us-east-1",
            desires=_current_es_desires(
                "i4i.4xlarge", 10, cpu_percent, disk_gib_per_node
            ),
        )


@pytest.mark.parametrize("count", [0, -1])
def test_es_current_cluster_requires_positive_node_count(count):
    with pytest.raises(ValueError, match="positive cluster_instance_count"):
        planner.plan_certain(
            model_name="org.netflix.elasticsearch.node",
            region="us-east-1",
            desires=_current_es_desires("i4i.4xlarge", count, 45, 1000),
            instance_families=["i4i.4xlarge"],
        )


@pytest.mark.parametrize(
    "extra_model_arguments",
    [
        {"max_cpu_utilization": 0},
        {"max_cpu_utilization": 1.5},
        {"max_disk_utilization": 0},
        {"large_instance_regret": -0.1},
        {"min_instance_change_savings": 1},
    ],
)
def test_es_rejects_out_of_range_arguments(extra_model_arguments):
    with pytest.raises(ValidationError):
        planner.plan_certain(
            model_name="org.netflix.elasticsearch",
            region="us-east-1",
            desires=_current_es_desires("i4i.4xlarge", 10, 45, 1000),
            extra_model_arguments=extra_model_arguments,
        )


def test_es_current_cluster_reads_untagged_zones_and_skips_other_roles():
    desires = _current_es_desires("i4i.4xlarge", 10, 45, 1000)
    data_zone = desires.current_clusters.zonal[0]
    # Callers may leave cluster_type unset; an unmeasured master zone is skipped
    desires.current_clusters.zonal = [
        data_zone.model_copy(update={"cluster_type": None}),
        CurrentZoneClusterCapacity(
            cluster_type="elasticsearch-master",
            cluster_instance_name="r6a.xlarge",
            cluster_instance_count=certain_int(1),
        ),
    ]

    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=desires,
        instance_families=["i4i.4xlarge"],
    )

    assert {zone.count for zone in plans[0].candidate_clusters.zonal} == {12}


def test_es_current_cluster_ignores_request_rate_estimates():
    desires = _current_es_desires("i4i.4xlarge", 10, 45, 1000)
    # Estimated from these request rates, the working set would need 35 nodes
    # per zone of memory
    desires.query_pattern = QueryPattern(
        estimated_read_per_second=certain_int(50_000),
        estimated_write_per_second=certain_int(10_000),
    )
    desires.data_shape.estimated_working_set_percent = certain_float(0.3)

    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=desires,
        instance_families=["i4i.4xlarge"],
    )

    # Only the measured CPU and disk size it
    zone = plans[0].candidate_clusters.zonal[0]
    assert zone.count == zone.cluster_params["required_nodes_by_type"]["cpu"] == 12


@pytest.mark.parametrize(
    "instance_name,expected_rank_per_cost",
    [
        ("r6id.8xlarge", 1),
        # Another type has to be 10% cheaper to replace the current one
        ("r5d.8xlarge", 1 + 1 / 9),
        # The switching threshold applies to the size-adjusted cost
        ("r6id.24xlarge", (1 + 0.4) / 0.9),
    ],
)
def test_es_current_cluster_rank_prefers_current_type_and_smaller_nodes(
    instance_name, expected_rank_per_cost
):
    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=_current_es_desires("r6id.8xlarge", 20, 5, 300),
        instance_families=[instance_name],
    )

    assert plans[0].rank == pytest.approx(
        plans[0].candidate_clusters.total_annual_cost * expected_rank_per_cost
    )


@pytest.mark.parametrize("savings,should_migrate", [(0.09, False), (0.11, True)])
def test_es_large_nodes_preserve_instance_change_savings(savings, should_migrate):
    hardware = planner.hardware_shapes.region("us-east-1")
    current = hardware.instances["r6id.24xlarge"]
    alternative = hardware.instances["m6id.24xlarge"].model_copy(
        update={"annual_cost": current.annual_cost * (1 - savings)}
    )
    desires = _current_es_desires(current.name, 4, 10, 300)
    current_plan, alternative_plan = (
        NflxElasticsearchDataCapacityModel.capacity_plan(
            instance=instance,
            drive=hardware.drives["gp3"],
            context=RegionContext(zones_in_region=hardware.zones_in_region),
            desires=desires,
            extra_model_arguments={"required_cluster_size": 4},
        )
        for instance in (current, alternative)
    )

    assert (alternative_plan.rank < current_plan.rank) == should_migrate
