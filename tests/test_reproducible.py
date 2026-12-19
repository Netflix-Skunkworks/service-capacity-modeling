import pytest

from service_capacity_modeling.capacity_planner import planner
from service_capacity_modeling.explainability import (
    merge_regret_candidates_positional,
)
from service_capacity_modeling.explainability import RegretCandidate
from service_capacity_modeling.interface import CapacityDesires
from service_capacity_modeling.interface import DataShape
from service_capacity_modeling.interface import Interval
from service_capacity_modeling.interface import QueryPattern


uncertain_mid = CapacityDesires(
    service_tier=1,
    query_pattern=QueryPattern(
        estimated_read_per_second=Interval(
            low=1000, mid=10000, high=100000, confidence=0.98
        ),
        estimated_write_per_second=Interval(
            low=1000, mid=10000, high=100000, confidence=0.98
        ),
    ),
    data_shape=DataShape(
        estimated_state_size_gib=Interval(low=100, mid=500, high=1000, confidence=0.98),
    ),
)


def test_repeated_plans():
    results = []
    # Two identical uncertain plans are sufficient to prove reproducibility.
    # Keep both storage classes eligible so this covers the full Cassandra path.
    for _ in range(2):
        results.append(
            planner.plan(
                model_name="org.netflix.cassandra",
                region="us-east-1",
                desires=uncertain_mid,
                simulations=4,
            ).model_dump_json()
        )

    a = [hash(x) for x in results]
    # We should end up with consistent results
    assert all(i == a[0] for i in a)


def test_compositional():
    """Test that key-value composition produces identical Cassandra plans.

    The key-value model composes with Cassandra via `lambda x: x` (identity),
    meaning the Cassandra sub-model must receive identical inputs and produce
    byte-for-byte identical outputs. This is the strictest possible test of
    compositional correctness.

    Note: The final least_regret results may differ due to reduce_by_family()
    filtering across both regional and zonal dimensions, but that is a
    presentation concern - the underlying Cassandra planning must be identical.
    """
    direct_result = planner.plan(
        model_name="org.netflix.cassandra",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=4,
        simulations=4,
    )
    composed_result = planner.plan(
        model_name="org.netflix.key-value",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=4,
        simulations=4,
    )

    # Strictest test: Cassandra regret clusters must be EXACTLY identical
    # (same plans, same regrets, same order) since key-value uses `lambda x: x`
    direct_cass = direct_result.explanation.regret_clusters_by_model[
        "org.netflix.cassandra"
    ]
    composed_cass = composed_result.explanation.regret_clusters_by_model[
        "org.netflix.cassandra"
    ]
    assert len(direct_cass) == len(composed_cass)
    for i, ((d_plan, _, d_regret), (c_plan, _, c_regret)) in enumerate(
        zip(direct_cass, composed_cass)
    ):
        assert d_plan == c_plan, f"Plan {i} differs"
        assert d_regret == c_regret, f"Regret {i} differs: {d_regret} vs {c_regret}"

    # Verify the composed results have the expected structure
    for lr in composed_result.least_regret:
        # Zonal cluster should be Cassandra
        assert lr.candidate_clusters.zonal[0].cluster_type == "cassandra"
        # Regional cluster should be the key-value Java app
        assert lr.candidate_clusters.regional[0].cluster_type == "dgwkv"


def test_composed_explanation_reports_child_desires_used_for_planning():
    result = planner.plan(
        model_name="org.netflix.key-value",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=1,
        simulations=2,
        extra_model_arguments={
            "kv_force_evcache": True,
            "estimated_kv_cache_hit_rate": 0.8,
        },
    )

    desires_by_model = result.explanation.desires_by_model
    cassandra_rps = desires_by_model[
        "org.netflix.cassandra"
    ].query_pattern.estimated_read_per_second.mid
    evcache_rps = desires_by_model[
        "org.netflix.evcache"
    ].query_pattern.estimated_read_per_second.mid

    assert cassandra_rps == pytest.approx(2_000)
    assert evcache_rps == pytest.approx(10_000)


def test_multiple_options_diversify_with_more_simulations():
    """
    This test appears strange at first. The goal is to show that with less
    simulations we would see a smaller subset of the diverse sample of outputs
    than with more simulations
    """

    # These values happen to work today but may not work in the future with
    # changes to the CP inputs (instances, costs, performance).
    # Feel free to change the numbers as long as it fits the below assertion
    num_results = 12
    small_simulation_count = 12
    large_simulation_count = 64
    assert small_simulation_count < large_simulation_count

    # This test protects sampling diversity across instance families. Fixing the
    # storage class avoids multiplying that contract by unrelated EBS candidates.
    model_arguments = {"require_local_disks": True}

    less_simulations_result = planner.plan(
        model_name="org.netflix.cassandra",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=num_results,
        simulations=small_simulation_count,
        extra_model_arguments=model_arguments,
    )
    more_simulations_result = planner.plan(
        model_name="org.netflix.cassandra",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=num_results,
        simulations=large_simulation_count,
        extra_model_arguments=model_arguments,
    )

    # Potentially brittle assertion. This is the part likely to break
    # The idea is that we should see more options with more simulations.
    less_simulations_families = {
        lr.candidate_clusters.zonal[0].instance.family
        for lr in less_simulations_result.least_regret
    }
    more_simulations_families = {
        lr.candidate_clusters.zonal[0].instance.family
        for lr in more_simulations_result.least_regret
    }
    assert len(less_simulations_families) < len(more_simulations_families)

    expected_family_types = {"i", "r", "c", "m"}
    for f in less_simulations_families:
        assert f[0] in expected_family_types
    for f in more_simulations_families:
        assert f[0] in expected_family_types


def test_composed_explained_excuses_by_model():
    explained = planner.plan_explained(
        model_name="org.netflix.key-value",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=4,
        simulations=12,
    )

    expected_model_names = set(explained.plan.explanation.regret_clusters_by_model)
    assert expected_model_names
    assert set(explained.excuses_by_model).issubset(expected_model_names)
    assert explained.excuses_by_model == explained.plan.explanation.excuses_by_model


def test_plan_explained_preserves_plan_output():
    plain = planner.plan(
        model_name="org.netflix.key-value",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=4,
        simulations=12,
    )
    explained = planner.plan_explained(
        model_name="org.netflix.key-value",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=4,
        simulations=12,
    )

    assert explained.plan.least_regret == plain.least_regret
    assert explained.plan.requirements == plain.requirements
    assert explained.plan.mean == plain.mean
    assert explained.plan.percentiles == plain.percentiles


def test_composed_certain_explained_keeps_excuses_by_model():
    explained = planner.plan_certain_explained(
        model_name="org.netflix.key-value",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=4,
    )

    assert explained.excuses_by_model
    assert set(explained.excuses_by_model).issubset(
        {"org.netflix.key-value", "org.netflix.cassandra"}
    )
    for model, excuses in explained.excuses_by_model.items():
        assert model
        assert excuses


def test_composed_regret_merge_rejects_empty_model_counts():
    plan = planner.plan(
        model_name="org.netflix.cassandra",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=1,
        simulations=2,
    ).least_regret[0]
    candidate = RegretCandidate(
        plan=plan,
        desires=uncertain_mid,
        total_regret=1.0,
    )

    with pytest.raises(RuntimeError, match="invalid candidate counts"):
        merge_regret_candidates_positional(
            regret_details_by_model={"a": [candidate], "b": []},
            zonal_requirements={},
            regional_requirements={},
        )


def test_composed_regret_merge_truncates_unequal_nonzero_model_counts():
    plan = planner.plan(
        model_name="org.netflix.cassandra",
        region="us-east-1",
        desires=uncertain_mid,
        num_results=1,
        simulations=2,
    ).least_regret[0]
    first = RegretCandidate(
        plan=plan,
        desires=uncertain_mid,
        total_regret=1.0,
    )
    second = RegretCandidate(
        plan=plan,
        desires=uncertain_mid,
        total_regret=2.0,
    )
    extra = RegretCandidate(
        plan=plan,
        desires=uncertain_mid,
        total_regret=3.0,
    )

    merged = merge_regret_candidates_positional(
        regret_details_by_model={"a": [first], "b": [second, extra]},
        zonal_requirements={},
        regional_requirements={},
    )

    assert len(merged) == 1
    assert merged[0].total_regret == 3.0
