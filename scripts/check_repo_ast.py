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
    "no-inner-args-validate": {
        "service_capacity_modeling/models/org/netflix/graphkv.py": 1,
    },
    "no-ignored-drive-without-allowed-cloud-drives": {
        "service_capacity_modeling/models/org/netflix/valkey.py": 1,
        "service_capacity_modeling/models/org/netflix/zookeeper.py": 1,
    },
    "no-dead-private-helper": {
        "service_capacity_modeling/models/org/netflix/iso_date_math.py": 2,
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


def _is_discard_assign(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Assign):
        return False
    return all(
        (isinstance(t, ast.Name) and t.id == "_")
        or (
            isinstance(t, ast.Tuple)
            and all(isinstance(e, ast.Name) and e.id == "_" for e in t.elts)
        )
        for t in stmt.targets
    )


def _body_without_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        return body[1:]
    return body


def _returns_constant(func: ast.FunctionDef, expected: object) -> bool:
    stmts = _body_without_docstring(func.body)
    return (
        len(stmts) == 1
        and isinstance(stmts[0], ast.Return)
        and isinstance(stmts[0].value, ast.Constant)
        and stmts[0].value.value is expected
    )


def _check_ignored_drive(tree: ast.Module) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name == "CapacityModel":
            continue
        methods = {n.name: n for n in node.body if isinstance(n, ast.FunctionDef)}
        cap = methods.get("capacity_plan")
        if cap is None or "allowed_cloud_drives" in methods:
            continue
        rhs = methods.get("run_hardware_simulation")
        if rhs is not None and _returns_constant(rhs, False):
            continue
        if _returns_constant(cap, None):
            continue
        arg_names = {a.arg for a in cap.args.args + cap.args.kwonlyargs}
        if "drive" not in arg_names:
            continue
        used = any(
            isinstance(sub, ast.Name)
            and sub.id == "drive"
            and isinstance(sub.ctx, ast.Load)
            for stmt in _body_without_docstring(cap.body)
            if not _is_discard_assign(stmt)
            for sub in ast.walk(stmt)
        )
        if not used:
            hits.append(
                (
                    node.lineno,
                    f"{node.name}.capacity_plan() ignores 'drive'; "
                    "override allowed_cloud_drives() to return (None,)",
                )
            )
    return hits


def _check_dead_private_helper(tree: ast.Module) -> list[tuple[int, str]]:
    referenced: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            referenced.add(node.id)
        elif isinstance(node, ast.Attribute):
            referenced.add(node.attr)
    hits: list[tuple[int, str]] = []
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name.startswith("_")
            and not node.name.startswith("__")
            and node.name not in referenced
        ):
            hits.append(
                (
                    node.lineno,
                    f"private helper '{node.name}' has no references in this module",
                )
            )
    return hits


def _check_model_ast(
    source: str, rel_path: str, ratchet: dict[str, dict[str, int]]
) -> list[str]:
    check_copy = "model_copy" in source and "deep" in source
    check_val = "model_validate" in source or "from_extra_model_arguments" in source
    check_drive = "def capacity_plan" in source
    if not (check_copy or check_val or check_drive):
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
    if check_drive:
        violations.extend(
            _apply_ratchet(
                rel_path,
                "no-ignored-drive-without-allowed-cloud-drives",
                _check_ignored_drive(tree),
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
    if in_tests:
        violations.extend(_check_test_ast(source, rel_path, active_ratchet))
    if in_models:
        violations.extend(_check_model_ast(source, rel_path, active_ratchet))
    if in_pkg and "\ndef _" in f"\n{source}":
        tree = ast.parse(source, filename=rel_path)
        violations.extend(
            _apply_ratchet(
                rel_path,
                "no-dead-private-helper",
                _check_dead_private_helper(tree),
                active_ratchet,
            )
        )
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
