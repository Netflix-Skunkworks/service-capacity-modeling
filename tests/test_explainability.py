"""Tests for core explainability types.

These tests verify library-level contracts with no model-specific logic.
Model integration tests live in tests/netflix/test_<model>_explainability.py.
"""

import pytest

from service_capacity_modeling.explainability import deduplicate_excuses
from service_capacity_modeling.interface import (
    Bottleneck,
    Excuse,
    ExcuseTag,
)
from service_capacity_modeling.models.utils import compute_excuse_tags


class TestExcuseModel:
    """Test the Excuse data model."""

    def test_excuse_basic_fields(self):
        excuse = Excuse(
            instance="r6a.2xlarge",
            drive="gp3",
            reason="Cluster too large: 128 nodes > max 64",
            bottleneck=Bottleneck.disk_capacity,
        )
        assert excuse.instance == "r6a.2xlarge"
        assert excuse.drive == "gp3"
        assert excuse.bottleneck == Bottleneck.disk_capacity
        assert not excuse.tags
        assert not excuse.context

    def test_excuse_with_context(self):
        excuse = Excuse(
            instance="i4i.2xlarge",
            drive="gp3",
            reason="Requires attached disks but i4i has local drives",
            context={"instance_drive": "local_nvme", "require_attached_disks": True},
            bottleneck=Bottleneck.drive_type,
            tags=["different_family"],
        )
        assert excuse.context["require_attached_disks"] is True
        assert "different_family" in excuse.tags

    def test_excuse_serialization_excludes_unset(self):
        excuse = Excuse(
            instance="r6a.xlarge",
            drive="gp3",
            reason="Instance too small",
        )
        data = excuse.model_dump()
        assert "bottleneck" not in data
        assert data["instance"] == "r6a.xlarge"

    def test_deduplicate_preserves_distinct_bottlenecks_and_tags(self):
        excuses = [
            Excuse(
                instance="r6a.xlarge",
                drive="gp3",
                reason="too small",
                bottleneck=Bottleneck.cpu,
                tags=[ExcuseTag.same_family],
            ),
            Excuse(
                instance="r6a.xlarge",
                drive="gp3",
                reason="too small",
                bottleneck=Bottleneck.memory,
                tags=[ExcuseTag.same_family],
            ),
            Excuse(
                instance="r6a.xlarge",
                drive="gp3",
                reason="too small",
                bottleneck=Bottleneck.cpu,
                tags=[ExcuseTag.size_up],
            ),
        ]
        deduped = deduplicate_excuses(excuses)
        assert len(deduped) == 3


@pytest.mark.parametrize(
    "excuse_inst, current_inst, expected_tags",
    [
        ("r6a.2xlarge", "r6a.2xlarge", [ExcuseTag.current_shape]),
        ("r6a.4xlarge", "r6a.2xlarge", [ExcuseTag.same_family, ExcuseTag.size_up]),
        ("r6a.xlarge", "r6a.2xlarge", [ExcuseTag.same_family, ExcuseTag.size_down]),
        ("i4i.2xlarge", "r6a.2xlarge", [ExcuseTag.different_family]),
        ("r6a.2xlarge", None, []),
    ],
)
def test_compute_excuse_tags(excuse_inst, current_inst, expected_tags):
    assert compute_excuse_tags(excuse_inst, current_inst) == expected_tags
