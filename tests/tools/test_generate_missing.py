from pathlib import Path

import pytest

from service_capacity_modeling.tools.generate_missing import build_command
from service_capacity_modeling.tools.instance_families import INSTANCE_TYPES


@pytest.mark.parametrize(
    "family,clock_ghz",
    [
        (f"{prefix}{generation}g", clock)
        for prefix in ("c", "m", "r")
        for generation, clock in ((8, 2.8), (9, 3.0))
    ],
)
def test_graviton_generation_uses_curated_clock(
    family: str, clock_ghz: float, tmp_path: Path
) -> None:
    params = INSTANCE_TYPES[family]
    assert params["cpu_turbo_all_ghz"] == clock_ghz
    command = build_command(family, params, tmp_path)
    assert command[command.index("--cpu-freq-from") + 1] == "nflx"


def test_other_families_keep_aws_clock_default(tmp_path: Path) -> None:
    assert "--cpu-freq-from" not in build_command(
        "m7a", INSTANCE_TYPES["m7a"], tmp_path
    )
