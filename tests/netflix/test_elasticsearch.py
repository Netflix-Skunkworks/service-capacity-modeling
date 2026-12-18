import math
from collections import Counter
from collections import defaultdict

import pytest

from service_capacity_modeling.capacity_planner import planner
from service_capacity_modeling.hardware import shapes
from service_capacity_modeling.interface import CapacityDesires
from service_capacity_modeling.interface import CapacityRegretParameters
from service_capacity_modeling.interface import certain_float
from service_capacity_modeling.interface import certain_int
from service_capacity_modeling.interface import DataShape
from service_capacity_modeling.interface import Interval
from service_capacity_modeling.interface import QueryPattern
from service_capacity_modeling.models.common import normalize_cores_float
from service_capacity_modeling.models.common import sqrt_staffed_cores
from service_capacity_modeling.models.org.netflix.elasticsearch import (
    NflxElasticsearchArguments,
)
from service_capacity_modeling.models.org.netflix.elasticsearch import (
    NflxElasticsearchDataCapacityModel,
)
from service_capacity_modeling.models.placement import ceil_ignoring_float_error
from tests.util import assert_similar_compute

# Property test configuration for ElasticSearch model.
# See tests/netflix/PROPERTY_TESTING.md for configuration options and examples.
PROPERTY_TEST_CONFIG = {
    # "org.netflix.elasticsearch": {
    #     "extra_model_arguments": {},
    # },
}


def test_es_increasing_qps_simple():
    qps_values = (100, 1000, 10_000, 100_000)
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
        cpu = [r[2] for r in zonal_by_increasing_qps]
        assert cpu[0] <= cpu[-1], f"cpu for {cluster_type} going down as QPS went up?"

        cost = [r[3] for r in zonal_by_increasing_qps]
        assert (
            cost[0] <= cost[-1]
        ), f"cost for {cluster_type} going down as QPS went up?"

        disk = [r[4] for r in zonal_by_increasing_qps]
        assert (
            disk[0] <= disk[-1]
        ), f"disk for {cluster_type} going down as QPS went up?"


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
    )

    assert len(cap_plan.mean) > 0, "mean is empty"
    assert all(
        mean_plan for mean_plan in cap_plan.mean
    ), "One or more mean plans are empty"

    assert len(cap_plan.percentiles) > 0, "percentiles are empty"
    assert all(
        percentile_plan for percentile_plan in cap_plan.percentiles.values()
    ), "One or more percentile plans are empty"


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
        assert (
            len(plan.candidate_clusters.zonal) == 9
        ), "len(candidate_clusters.zonal) != 9"

        cluster_type_counts = Counter(
            zone.cluster_type for zone in plan.candidate_clusters.zonal
        )

        assert len(cluster_type_counts) == 3, "Expecting 3 cluster types"
        assert (
            cluster_type_counts["elasticsearch-search"] == 3
        ), "Expecting exactly 3 search nodes"
        assert (
            cluster_type_counts["elasticsearch-master"] == 3
        ), "Expecting exactly 3 master nodes"
        assert (
            cluster_type_counts["elasticsearch-data"] >= 3
        ), "Expecting at least 3 data nodes"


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
        assert (
            len(plan.candidate_clusters.zonal) == 9
        ), "len(candidate_clusters.zonal) != 9"

        cluster_type_counts = Counter(
            zone.cluster_type for zone in plan.candidate_clusters.zonal
        )

        assert len(cluster_type_counts) == 3, "Expecting 3 cluster types"
        assert (
            cluster_type_counts["elasticsearch-search"] == 3
        ), "Expecting exactly 3 search nodes"
        assert (
            cluster_type_counts["elasticsearch-master"] == 3
        ), "Expecting exactly 3 master nodes"
        assert (
            cluster_type_counts["elasticsearch-data"] >= 3
        ), "Expecting at least 3 data nodes"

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
    assert (
        usable["r5d.xlarge"] <= 0 < usable["r5d.2xlarge"]
    ), f"reserving {app_mem_gib} GiB must overrun only r5d.xlarge here: {usable}"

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
        assert (
            ram_gib > reserved
        ), f"{cluster.instance.name} reserves {reserved} GiB of {ram_gib} GiB"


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


def test_es_memory_bound_data_nodes_pick_cheapest_size():
    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=_MEMORY_BOUND_DESIRES,
        instance_families=["r6id"],
    )

    # Plans rank on cost alone, so the largest size that is cheapest wins
    assert plans[0].rank == 0
    assert {zone.instance.name for zone in plans[0].candidate_clusters.zonal} == {
        "r6id.16xlarge"
    }


@pytest.mark.parametrize("instance_name", ["r6id.8xlarge", "r6id.24xlarge"])
def test_es_data_node_regret_ignores_size(instance_name):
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
    # These plans meet the same disk and memory requirements; only spend differs.
    assert regrets == pytest.approx(
        {
            "spend": (abs(cost_delta) * spend_weight) ** regret_params.spend.exponent,
            "disk": 0.0,
            "mem": 0.0,
        }
    )


def test_cpu_bound_data_nodes_match_the_core_based_count():
    """A CPU-bound data zone needs as many nodes of every shape as main's
    core math gave: sqrt-staffed cores, half again for merging, per zone, in
    the candidate's vCPUs."""
    desires = CapacityDesires(
        service_tier=1,
        query_pattern=QueryPattern(
            estimated_read_per_second=certain_int(200_000),
            estimated_write_per_second=certain_int(20_000),
        ),
        data_shape=DataShape(estimated_state_size_gib=certain_int(50)),
    )
    plans = planner.plan_certain(
        model_name="org.netflix.elasticsearch.node",
        region="us-east-1",
        desires=desires,
        num_results=20,
        max_results_per_family=5,
    )
    merged = desires.merge_with(
        NflxElasticsearchDataCapacityModel.default_desires(desires, {})
    )
    zone_cores = math.ceil(sqrt_staffed_cores(merged) * 1.5) / 3

    assert len(plans) >= 10
    for plan in plans:
        zone = plan.candidate_clusters.zonal[0]
        instance = zone.instance
        assert zone.count == ceil_ignoring_float_error(
            normalize_cores_float(zone_cores, instance, merged.reference_shape)
            / instance.cpu
        ), instance.name
