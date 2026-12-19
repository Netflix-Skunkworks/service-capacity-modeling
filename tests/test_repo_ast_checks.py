"""Unit tests for scripts/check_repo_ast.py guardrail rules."""

from __future__ import annotations

import importlib.util
import pathlib
from types import ModuleType

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_repo_ast.py"


def _load_checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_repo_ast", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CHECKER = _load_checker()


def _check_source(
    tmp_path: pathlib.Path,
    rel_path: str,
    source: str,
    ratchet: dict[str, dict[str, int]] | None = None,
) -> list[str]:
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source, encoding="utf-8")
    return CHECKER.check_file(
        target, rel_path, ratchet={} if ratchet is None else ratchet
    )


def test_no_default_plan_sims_flags_missing_or_large(tmp_path: pathlib.Path) -> None:
    rel = "tests/test_sample.py"
    bad = (
        "def test_it(planner):\n"
        "    planner.plan(model_name='x')\n"
        "    planner.plan(model_name='x', simulations=32)\n"
        "    CapacityPlanner().plan(model_name='x')\n"
    )
    violations = _check_source(tmp_path, rel, bad)
    assert len(violations) == 3
    assert all("[no-default-plan-sims]" in v for v in violations)

    good = (
        "def test_it(planner):\n"
        "    planner.plan(model_name='x', simulations=8)\n"
        "    planner.plan(model_name='x', simulations=24)\n"
    )
    assert _check_source(tmp_path, rel, good) == []

    # Explicit allowlist bypasses rule.
    assert _check_source(tmp_path, "tests/test_reproducible.py", bad) == []
    assert (
        _check_source(tmp_path, "tests/netflix/test_uncertain_regression.py", bad) == []
    )

    # Ratchet allows up to exact count and fails above it.
    assert _check_source(tmp_path, rel, bad, {"no-default-plan-sims": {rel: 3}}) == []
    assert (
        len(_check_source(tmp_path, rel, bad, {"no-default-plan-sims": {rel: 2}})) == 3
    )


def test_no_unannotated_deep_copy(tmp_path: pathlib.Path) -> None:
    rel = "service_capacity_modeling/models/sample.py"
    bad = "def f(d):\n    return d.model_copy(deep=True)\n"
    violations = _check_source(tmp_path, rel, bad)
    assert len(violations) == 1
    assert "[no-unannotated-deep-copy]" in violations[0]

    good = (
        "def f(d):\n"
        "    a = d.model_copy(deep=True)  # deep-copy: mutates nested dict\n"
        "    b = d.model_copy(update={'x': 1})\n"
        "    return a, b\n"
    )
    assert _check_source(tmp_path, rel, good) == []
    assert (
        _check_source(tmp_path, rel, bad, {"no-unannotated-deep-copy": {rel: 1}}) == []
    )


def test_no_silent_except_return_none(tmp_path: pathlib.Path) -> None:
    rel = "tests/test_exc.py"
    bad = (
        "def a():\n"
        "    try:\n"
        "        return 1\n"
        "    except Exception:\n"
        "        return None\n"
        "def b():\n"
        "    try:\n"
        "        return 1\n"
        "    except:\n"
        "        return\n"
    )
    violations = _check_source(tmp_path, rel, bad)
    assert len(violations) == 2
    assert all("[no-silent-except-return-none]" in v for v in violations)

    good = (
        "def a():\n"
        "    try:\n"
        "        return 1\n"
        "    except ValueError:\n"
        "        return None\n"
        "def b():\n"
        "    try:\n"
        "        return 1\n"
        "    except Exception:\n"
        "        raise\n"
    )
    assert _check_source(tmp_path, rel, good) == []
    assert (
        _check_source(tmp_path, rel, bad, {"no-silent-except-return-none": {rel: 2}})
        == []
    )


def test_no_inner_args_validate(tmp_path: pathlib.Path) -> None:
    rel = "service_capacity_modeling/models/sample.py"
    bad = (
        "def _inner(extra):\n"
        "    a = Args.model_validate(extra)\n"
        "    b = Args.from_extra_model_arguments(extra)\n"
        "    return a, b\n"
        "RESULT = _inner({})\n"
    )
    violations = _check_source(tmp_path, rel, bad)
    assert len(violations) == 2
    assert all("[no-inner-args-validate]" in v for v in violations)

    good = (
        "class M:\n"
        "    def __init__(self, extra):\n"
        "        self.args = Args.model_validate(extra)\n"
        "    def plan(self, extra):\n"
        "        return Args.from_extra_model_arguments(extra)\n"
    )
    assert _check_source(tmp_path, rel, good) == []
    assert _check_source(tmp_path, rel, bad, {"no-inner-args-validate": {rel: 2}}) == []


def test_no_ignored_drive_without_allowed_cloud_drives(tmp_path: pathlib.Path) -> None:
    rel = "service_capacity_modeling/models/sample.py"
    bad = (
        "class M(CapacityModel):\n"
        "    @staticmethod\n"
        "    def capacity_plan(instance, drive, context, desires, extra):\n"
        "        _ = drive\n"
        "        return instance\n"
    )
    violations = _check_source(tmp_path, rel, bad)
    assert len(violations) == 1
    assert "[no-ignored-drive-without-allowed-cloud-drives]" in violations[0]

    good_override = (
        "class M(CapacityModel):\n"
        "    @staticmethod\n"
        "    def capacity_plan(instance, drive, context, desires, extra):\n"
        "        _ = drive\n"
        "        return instance\n"
        "    @staticmethod\n"
        "    def allowed_cloud_drives():\n"
        "        return (None,)\n"
    )
    good_uses_drive = (
        "class M(CapacityModel):\n"
        "    @staticmethod\n"
        "    def capacity_plan(instance, drive, context, desires, extra):\n"
        "        return drive.name\n"
    )
    good_managed = (
        "class M(CapacityModel):\n"
        "    @staticmethod\n"
        "    def run_hardware_simulation():\n"
        "        return False\n"
        "    @staticmethod\n"
        "    def capacity_plan(instance, drive, context, desires, extra):\n"
        "        return instance\n"
    )
    good_composite = (
        "class M(CapacityModel):\n"
        "    @staticmethod\n"
        "    def capacity_plan(instance, drive, context, desires, extra):\n"
        "        return None\n"
    )
    for src in (good_override, good_uses_drive, good_managed, good_composite):
        assert _check_source(tmp_path, rel, src) == []
    assert (
        _check_source(
            tmp_path,
            rel,
            bad,
            {"no-ignored-drive-without-allowed-cloud-drives": {rel: 1}},
        )
        == []
    )


def test_no_dead_private_helper(tmp_path: pathlib.Path) -> None:
    rel = "service_capacity_modeling/sample.py"
    bad = "def _unused():\n    return 1\n"
    violations = _check_source(tmp_path, rel, bad)
    assert len(violations) == 1
    assert "[no-dead-private-helper]" in violations[0]

    good = "def _used():\n    return 1\ndef public():\n    return _used()\n"
    assert _check_source(tmp_path, rel, good) == []
    assert _check_source(tmp_path, rel, bad, {"no-dead-private-helper": {rel: 1}}) == []


def test_cli_main_exit_codes(tmp_path: pathlib.Path, capsys) -> None:
    bad_file = tmp_path / "tests" / "test_cli_bad.py"
    bad_file.parent.mkdir(parents=True)
    bad_file.write_text("planner.plan(model_name='x')\n", encoding="utf-8")

    assert CHECKER.main(["tests/test_cli_bad.py"], root=tmp_path) == 1
    out = capsys.readouterr().out
    assert "tests/test_cli_bad.py:1: [no-default-plan-sims]" in out

    good_file = tmp_path / "tests" / "test_cli_good.py"
    good_file.write_text(
        "planner.plan(model_name='x', simulations=4)\n", encoding="utf-8"
    )
    assert CHECKER.main(["tests/test_cli_good.py"], root=tmp_path) == 0
