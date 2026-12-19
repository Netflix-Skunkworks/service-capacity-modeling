#!/usr/bin/env python3
"""Stdlib-only AST & comment guardrail checker with per-file ratchets."""

from __future__ import annotations

import ast
import pathlib
import re
import sys
from collections.abc import Iterable

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_SCAN_DIRS = ("service_capacity_modeling", "tests")

MAX_TEST_SIMULATIONS = 24
PLAN_SIMS_EXPLICIT_ALLOWLIST = frozenset(
    {
        "tests/test_reproducible.py",
        "tests/netflix/test_uncertain_regression.py",
    }
)

SPRAWL_DISABLE_CODES = frozenset(
    {
        "too-many-lines",
        "too-many-locals",
        "too-many-branches",
        "too-many-statements",
        "too-many-arguments",
    }
)

PYLINT_DISABLE_RE = re.compile(r"#\s*pylint:\s*disable(?:-[a-z]+)?=([^\n#]+)")
DEEP_COPY_COMMENT_RE = re.compile(r"#\s*deep-copy:\s*\S")
BROAD_EXCEPT_RE = re.compile(r"\bexcept\s*(?::|Exception\b)")

# Per-rule ratchet allowlists (maximum permitted count per repo-relative path).
# Lower counts are always allowed; new files or higher counts fail the check.
RATCHET: dict[str, dict[str, int]] = {
    "no-default-plan-sims": {
        "tests/netflix/test_cassandra_large_instance_regret.py": 1,
        "tests/netflix/test_elasticsearch.py": 2,
        "tests/netflix/test_evcache.py": 1,
        "tests/netflix/test_java_app.py": 5,
        "tests/netflix/test_kafka.py": 6,
        "tests/netflix/test_key_value.py": 1,
        "tests/netflix/test_time_series_cassandra_ebs.py": 1,
    },
    "no-unannotated-deep-copy": {
        "service_capacity_modeling/models/org/netflix/cassandra.py": 5,
        "service_capacity_modeling/models/org/netflix/control.py": 2,
        "service_capacity_modeling/models/org/netflix/counter.py": 1,
        "service_capacity_modeling/models/org/netflix/entity.py": 2,
        "service_capacity_modeling/models/org/netflix/evcache.py": 1,
        "service_capacity_modeling/models/org/netflix/graphkv.py": 1,
        "service_capacity_modeling/models/org/netflix/kafka.py": 3,
        "service_capacity_modeling/models/org/netflix/key_value.py": 2,
        "service_capacity_modeling/models/org/netflix/search.py": 1,
        "service_capacity_modeling/models/org/netflix/time_series.py": 2,
    },
    "no-silent-except-return-none": {
        "tests/netflix/property_test_utils.py": 1,
    },
    "no-new-sprawl-disable": {
        "service_capacity_modeling/capacity_planner.py": 4,
        "service_capacity_modeling/interface.py": 1,
        "service_capacity_modeling/models/common.py": 3,
        "service_capacity_modeling/models/org/netflix/cassandra.py": 5,
        "service_capacity_modeling/models/org/netflix/elasticsearch.py": 1,
        "service_capacity_modeling/models/org/netflix/evcache.py": 3,
        "service_capacity_modeling/models/org/netflix/kafka.py": 1,
        "service_capacity_modeling/tools/auto_shape.py": 3,
        "service_capacity_modeling/tools/capture_baseline_costs.py": 1,
    },
    "no-inner-args-validate": {
        "service_capacity_modeling/models/org/netflix/graphkv.py": 1,
    },
}


def _is_planner_receiver(node: ast.expr) -> bool:
    if isinstance(node, ast.Name):
        return "planner" in node.id.lower()
    if isinstance(node, ast.Attribute):
        return "planner" in node.attr.lower()
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name):
            return func.id == "CapacityPlanner"
        if isinstance(func, ast.Attribute):
            return func.attr == "CapacityPlanner"
    return False


def _has_bounded_simulations(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "simulations" and isinstance(kw.value, ast.Constant):
            val = kw.value.value
            return (
                isinstance(val, int)
                and not isinstance(val, bool)
                and val <= MAX_TEST_SIMULATIONS
            )
    return False


def _check_plan_sims(tree: ast.AST, rel_path: str) -> list[tuple[int, str]]:
    if rel_path in PLAN_SIMS_EXPLICIT_ALLOWLIST:
        return []
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "plan"
            and _is_planner_receiver(node.func.value)
            and not _has_bounded_simulations(node)
        ):
            msg = (
                "planner.plan() must pass explicit "
                f"simulations<= {MAX_TEST_SIMULATIONS}"
            )
            hits.append((node.lineno, msg))
    return hits


def _check_deep_copy(tree: ast.AST, lines: list[str]) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "model_copy"
            and any(
                kw.arg == "deep"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in node.keywords
            )
        ):
            end_line = node.end_lineno or node.lineno
            span = lines[node.lineno - 1 : end_line]
            if not any(DEEP_COPY_COMMENT_RE.search(line) for line in span):
                msg = (
                    ".model_copy(deep=True) requires an inline "
                    "'# deep-copy: <reason>' comment"
                )
                hits.append((node.lineno, msg))
    return hits


def _check_silent_except(tree: ast.AST) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        is_broad = node.type is None or (
            isinstance(node.type, ast.Name) and node.type.id == "Exception"
        )
        if not is_broad or len(node.body) != 1:
            continue
        stmt = node.body[0]
        if isinstance(stmt, ast.Return) and (
            stmt.value is None
            or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
        ):
            hits.append(
                (
                    node.lineno,
                    "broad except handler must not silently return None",
                )
            )
    return hits


def _check_sprawl_disable(lines: list[str]) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for lineno, line in enumerate(lines, 1):
        if "pylint:" not in line:
            continue
        for match in PYLINT_DISABLE_RE.finditer(line):
            for raw_code in match.group(1).split(","):
                code = raw_code.strip()
                if code in SPRAWL_DISABLE_CODES:
                    hits.append(
                        (
                            lineno,
                            f"pylint sprawl disable '{code}' is ratcheted",
                        )
                    )
    return hits


def _check_inner_args_validate(tree: ast.AST) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []

    def visit(node: ast.AST, private_fn: str | None) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_dunder = node.name.startswith("__") and node.name.endswith("__")
            next_fn = (
                node.name
                if (node.name.startswith("_") and not is_dunder)
                else private_fn
            )
            for child in ast.iter_child_nodes(node):
                visit(child, next_fn)
            return
        if (
            private_fn is not None
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("model_validate", "from_extra_model_arguments")
        ):
            msg = (
                f"private helper '{private_fn}' calls '.{node.func.attr}()'; "
                "pass pre-parsed args instead"
            )
            hits.append((node.lineno, msg))
        for child in ast.iter_child_nodes(node):
            visit(child, private_fn)

    visit(tree, None)
    return hits


def _apply_ratchet(
    rel_path: str,
    rule_id: str,
    hits: list[tuple[int, str]],
    ratchet: dict[str, dict[str, int]],
) -> list[str]:
    allowed = ratchet.get(rule_id, {}).get(rel_path, 0)
    if len(hits) <= allowed:
        return []
    suffix = f" (count {len(hits)} exceeds ratchet {allowed})" if allowed else ""
    return [
        f"{rel_path}:{lineno}: [{rule_id}] {msg}{suffix}"
        for lineno, msg in sorted(hits)
    ]


def _check_test_ast(
    source: str, rel_path: str, ratchet: dict[str, dict[str, int]]
) -> list[str]:
    check_plan = rel_path not in PLAN_SIMS_EXPLICIT_ALLOWLIST and ".plan" in source
    check_except = "return" in source and bool(BROAD_EXCEPT_RE.search(source))
    if not (check_plan or check_except):
        return []
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    if check_plan:
        violations.extend(
            _apply_ratchet(
                rel_path,
                "no-default-plan-sims",
                _check_plan_sims(tree, rel_path),
                ratchet,
            )
        )
    if check_except:
        violations.extend(
            _apply_ratchet(
                rel_path,
                "no-silent-except-return-none",
                _check_silent_except(tree),
                ratchet,
            )
        )
    return violations


def _check_model_ast(
    source: str, rel_path: str, ratchet: dict[str, dict[str, int]]
) -> list[str]:
    check_copy = "model_copy" in source and "deep" in source
    check_val = "model_validate" in source or "from_extra_model_arguments" in source
    if not (check_copy or check_val):
        return []
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []
    if check_copy:
        violations.extend(
            _apply_ratchet(
                rel_path,
                "no-unannotated-deep-copy",
                _check_deep_copy(tree, source.splitlines()),
                ratchet,
            )
        )
    if check_val:
        violations.extend(
            _apply_ratchet(
                rel_path,
                "no-inner-args-validate",
                _check_inner_args_validate(tree),
                ratchet,
            )
        )
    return violations


def check_file(
    path: pathlib.Path,
    rel_path: str,
    ratchet: dict[str, dict[str, int]] | None = None,
) -> list[str]:
    active_ratchet = RATCHET if ratchet is None else ratchet
    in_tests = rel_path.startswith("tests/")
    in_pkg = rel_path.startswith("service_capacity_modeling/")
    in_models = rel_path.startswith("service_capacity_modeling/models/")
    if not (in_tests or in_pkg):
        return []

    source = path.read_text(encoding="utf-8")
    violations: list[str] = []
    if in_pkg and "pylint:" in source:
        violations.extend(
            _apply_ratchet(
                rel_path,
                "no-new-sprawl-disable",
                _check_sprawl_disable(source.splitlines()),
                active_ratchet,
            )
        )
    if in_tests:
        violations.extend(_check_test_ast(source, rel_path, active_ratchet))
    if in_models:
        violations.extend(_check_model_ast(source, rel_path, active_ratchet))
    return violations


def _iter_targets(
    args: list[str], root: pathlib.Path
) -> Iterable[tuple[pathlib.Path, str]]:
    if args:
        for raw in args:
            candidate = pathlib.Path(raw)
            resolved = (
                candidate.resolve()
                if candidate.is_absolute()
                else (root / candidate).resolve()
            )
            if not resolved.is_file() or resolved.suffix != ".py":
                continue
            try:
                rel = resolved.relative_to(root.resolve()).as_posix()
            except ValueError:
                rel = candidate.as_posix()
            yield resolved, rel
        return

    resolved_root = root.resolve()
    for scan_dir in DEFAULT_SCAN_DIRS:
        base = resolved_root / scan_dir
        if not base.exists():
            continue
        for py_file in sorted(base.rglob("*.py")):
            yield py_file, py_file.relative_to(resolved_root).as_posix()


def main(argv: list[str] | None = None, root: pathlib.Path = REPO_ROOT) -> int:
    args = sys.argv[1:] if argv is None else argv
    violations: list[str] = []
    for path, rel_path in _iter_targets(args, root):
        violations.extend(check_file(path, rel_path))
    for line in violations:
        print(line)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
