import ast
import io
import tokenize
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .measures import Report
from .storage import digest, read_report
from .volumes import safe_child


@dataclass(frozen=True)
class Source:
    tree: ast.Module
    comments: int
    active: int
    substantive: int

    @classmethod
    def parse(cls, path: Path) -> "Source":
        text = path.read_text(encoding="utf-8")
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        comments = sum(token.type == tokenize.COMMENT for token in tokens)
        lines = text.splitlines()
        active = sum(bool(line.strip()) for line in lines)
        substantive = sum(any(c.isalnum() for c in line) for line in lines)
        return cls(ast.parse(text), comments, active, substantive)

    def imports(self) -> set[str]:
        result = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                result.add(node.module.split(".")[0])
        return result

    def declarations(self) -> dict[str, tuple[int, int]]:
        declarations = {}
        for node in self.tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                declarations[node.name] = (node.lineno, node.end_lineno or node.lineno)
        return declarations

    def functions(self) -> list[ast.FunctionDef]:
        return [node for node in ast.walk(self.tree) if isinstance(node, ast.FunctionDef)]


def module_closure(sources: dict[str, Source]) -> set[str]:
    pending = ["__main__", "__init__"]
    reached = set()
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            pending.extend(sources[name].imports() - reached)
    return reached


def structural_checks(package: Path) -> Report:
    units = {path.stem: Source.parse(path) for path in package.glob("*.py")}
    roots = module_closure(units)
    duplicate: dict[str, list[str]] = {}
    empty = []
    for name, unit in units.items():
        for func in unit.functions():
            key = f"{name}.{func.name}"
            if len(func.body) == 1:
                instruction = func.body[0]
                if isinstance(instruction, ast.Pass):
                    empty.append(key)
                if isinstance(instruction, ast.Expr) and isinstance(
                    instruction.value, ast.Constant
                ):
                    empty.append(key)
            if len(func.body) >= 2:
                body = ast.dump(
                    ast.Module(body=func.body, type_ignores=[]), include_attributes=False
                )
                duplicate.setdefault(body, []).append(key)
    return {
        "modules": len(units),
        "unreachable": sorted(set(units) - roots),
        "empty": empty,
        "repeated_bodies": [items for items in duplicate.values() if len(items) > 1],
        "comments": sum(unit.comments for unit in units.values()),
        "active": sum(unit.active for unit in units.values()),
        "substantive": sum(unit.substantive for unit in units.values()),
    }


def compare_files(root: Path, manifest: Report) -> list[str]:
    problems = []
    files = manifest["files"]
    for relative, metadata in files.items():
        path = safe_child(root, relative)
        if not path.is_file():
            problems.append("missing " + relative)
        elif path.stat().st_size != metadata["bytes"] or digest(path) != metadata["sha256"]:
            problems.append("changed " + relative)
    return problems


def review_mapping(root: Path, mapping: Report) -> list[str]:
    cache: dict[str, dict[str, tuple[int, int]]] = {}
    errors = []
    ids = Counter(item["id"] for item in mapping["claims"])
    for key, count in ids.items():
        if count > 1:
            errors.append("duplicate claim " + key)
    for claim in mapping["claims"]:
        if not claim["location"] or not claim["statement"]:
            errors.append("missing evidence " + claim["id"])
        for target in claim["targets"]:
            relative = target["file"]
            if relative not in cache:
                source = Source.parse(safe_child(root, relative))
                cache[relative] = source.declarations()
            reference = cache[relative].get(target["symbol"])
            if reference != (target["first"], target["last"]):
                errors.append("source mismatch " + claim["id"] + " " + target["symbol"])
    return errors


def verify_package(root: Path) -> Report:
    manifest = read_report(root / "integrity_manifest.json")
    mapping = read_report(root / "claim_to_code.json")
    report = read_report(root / "verification_report.json")
    issues = compare_files(root, manifest)
    issues.extend(review_mapping(root, mapping))
    checks = structural_checks(root / "code" / "wall_attention")
    for key in ("unreachable", "empty", "repeated_bodies", "comments"):
        if checks[key]:
            issues.append("source check " + key)
    if manifest["source"] != checks:
        issues.append("source inventory differs")
    states = {"PASS", "FAIL", "BLOCKED", "NOT_RUN"}
    for item in report["checks"]:
        if item["status"] not in states:
            issues.append("unknown check state " + item["check"])
    if report["status"] != manifest["status"]:
        issues.append("evidence status mismatch")
    return {
        "integrity": "FAIL" if issues else "PASS",
        "problems": issues,
        "verified_files": len(manifest["files"]),
        "claims": len(mapping["claims"]),
        "study_status": report["status"],
    }
