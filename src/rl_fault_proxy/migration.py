"""Static migration snapshot and comparison; never imports target source."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import re
import subprocess
from typing import Any


ROLES = {"runtime", "trainer", "rollout", "weights"}
MAX_SOURCE_BYTES = 1024 * 1024
LAYERS = ("environment_api", "model_token_forward", "loss_weights_rollout_objective")
MODEL_FIELDS = ("id", "revision", "abi_fingerprint", "config_sha256", "tokenizer_sha256", "recipe_sha256")


class MigrationError(ValueError):
    """Invalid declaration or snapshot."""


def _object(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise MigrationError(f"{where} must be an object")
    return value


def _string(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MigrationError(f"{where} must be a nonempty string")
    return value


def _run_git(checkout: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), *args], capture_output=True, text=True,
            timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _git_ref(checkout: Path, ref: str) -> str | None:
    if not (ref.startswith("refs/") and re.fullmatch(r"refs/[A-Za-z0-9_./-]+", ref)
            and ".." not in ref and "//" not in ref and not ref.endswith("/")):
        raise MigrationError("git_ref must be a full safe refs/... name")
    return _run_git(checkout, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict:
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    parameters = []

    def add(arg: ast.arg, kind: str, default: ast.expr | None = None) -> None:
        parameters.append({
            "name": arg.arg, "kind": kind,
            "default": ast.unparse(default) if default is not None else None,
            "annotation": ast.unparse(arg.annotation) if arg.annotation is not None else None,
        })

    for index, arg in enumerate(positional):
        add(arg, "positional_only" if index < len(args.posonlyargs) else "positional_or_keyword", defaults[index])
    if args.vararg:
        add(args.vararg, "var_positional")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        add(arg, "keyword_only", default)
    if args.kwarg:
        add(args.kwarg, "var_keyword")
    return {"async": isinstance(node, ast.AsyncFunctionDef), "parameters": parameters,
            "returns": ast.unparse(node.returns) if node.returns is not None else None}


def _find_symbol(tree: ast.Module, dotted: str) -> dict:
    parts = dotted.split(".")
    if not parts or any(not part.isidentifier() for part in parts):
        raise MigrationError(f"invalid AST symbol: {dotted!r}")
    body = tree.body
    node = None
    for part in parts:
        declarations = [item for item in body if isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                        and item.name == part]
        aliases = [item for item in body if
                   isinstance(item, (ast.Import, ast.ImportFrom)) and
                   any(alias.asname == part or (alias.asname is None and alias.name.split(".")[0] == part)
                       for alias in item.names)]
        aliases += [item for item in body if isinstance(item, ast.Assign) and
                    any(isinstance(target, ast.Name) and target.id == part for target in item.targets)]
        aliases += [item for item in body if isinstance(item, ast.AnnAssign) and
                    isinstance(item.target, ast.Name) and item.target.id == part]
        if len(declarations) + len(aliases) > 1 or aliases:
            return {"name": dotted, "status": "ambiguous", "signature": None}
        node = declarations[0] if declarations else None
        if node is None:
            return {"name": dotted, "status": "missing", "signature": None}
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                (isinstance(dec, ast.Name) and dec.id == "overload") or
                (isinstance(dec, ast.Attribute) and dec.attr == "overload") for dec in node.decorator_list):
            return {"name": dotted, "status": "ambiguous", "signature": None}
        body = node.body
    if isinstance(node, ast.ClassDef):
        # A class's callable interface is its declared constructor, if present.
        constructor = next((item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                            and item.name == "__init__"), None)
        signature = _signature(constructor) if constructor is not None else None
        kind = "class"
    else:
        signature = _signature(node)
        kind = "function"
    semantic = ast.dump(node, annotate_fields=True, include_attributes=False)
    return {"name": dotted, "status": "present", "kind": kind, "signature": signature,
            "ast_sha256": hashlib.sha256(semantic.encode()).hexdigest()}


def _source_entry(checkout: Path, declaration: dict, revision: str | None = None) -> dict:
    relative = _string(declaration.get("path"), "source.path")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
        raise MigrationError(f"source.path must be a relative Python path inside checkout: {relative}")
    target = checkout / path
    if revision is None:
        target = target.resolve()
        if not target.is_relative_to(checkout.resolve()):
            raise MigrationError(f"source.path escapes checkout: {relative}")
    names = declaration.get("symbols", [])
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise MigrationError("source.symbols must be a list of strings")
    if len(names) != len(set(names)):
        raise MigrationError("source.symbols contains duplicates")
    result = {"path": relative, "origin": revision or "working_tree", "status": "missing", "sha256": None, "symbols": []}
    if revision is None:
        try:
            if target.stat().st_size > MAX_SOURCE_BYTES:
                result["status"] = "too_large"
                return result
            content = target.read_bytes()
        except (OSError, ValueError):
            return result
    else:
        object_name = f"{revision}:{path.as_posix()}"
        size = _run_git(checkout, "cat-file", "-s", object_name)
        if size is None:
            return result
        if not size.isdecimal() or int(size) > MAX_SOURCE_BYTES:
            result["status"] = "too_large"
            return result
        try:
            completed = subprocess.run(["git", "-C", str(checkout), "show", object_name],
                                       capture_output=True, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            result["status"] = "unavailable"
            return result
        if completed.returncode != 0 or len(completed.stdout) > MAX_SOURCE_BYTES:
            result["status"] = "unavailable"
            return result
        content = completed.stdout
    result["sha256"] = hashlib.sha256(content).hexdigest()
    try:
        tree = ast.parse(content, filename=str(target))
    except (SyntaxError, UnicodeError, ValueError):
        result["status"] = "unparseable"
        return result
    result["status"] = "present"
    result["symbols"] = [_find_symbol(tree, _string(name, "source.symbol")) for name in names]
    return result


def _dependency_entry(checkout: Path, relative: str, revision: str | None) -> dict:
    relative = _string(relative, "component.dependency_files entry")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.suffix not in (".txt", ".in"):
        raise MigrationError(f"dependency file must be a relative .txt/.in path inside checkout: {relative}")
    target = checkout / path
    if revision is None:
        target = target.resolve()
        if not target.is_relative_to(checkout.resolve()):
            raise MigrationError(f"dependency file escapes checkout: {relative}")
    result = {"path": relative, "origin": revision or "working_tree", "status": "missing",
              "sha256": None, "pins": [], "unparsed": []}
    if revision is None:
        try:
            if target.stat().st_size > MAX_SOURCE_BYTES:
                result["status"] = "too_large"
                return result
            content = target.read_bytes()
        except (OSError, ValueError):
            return result
    else:
        object_name = f"{revision}:{path.as_posix()}"
        size = _run_git(checkout, "cat-file", "-s", object_name)
        if size is None:
            return result
        if not size.isdecimal() or int(size) > MAX_SOURCE_BYTES:
            result["status"] = "too_large"
            return result
        try:
            completed = subprocess.run(["git", "-C", str(checkout), "show", object_name],
                                       capture_output=True, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired):
            result["status"] = "unavailable"
            return result
        if completed.returncode != 0 or len(completed.stdout) > MAX_SOURCE_BYTES:
            result["status"] = "unavailable"
            return result
        content = completed.stdout
    result["sha256"] = hashlib.sha256(content).hexdigest()
    try:
        lines = content.decode("utf-8").splitlines()
    except UnicodeError:
        result["status"] = "unparseable"
        return result
    result["status"] = "present"
    seen = {}
    duplicates = set()
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9_.-]*)(?:\[[A-Za-z0-9_,.-]+\])?\s*(===|==)\s*([^\s;#]+)\s*(?:;\s*([^#]+?))?\s*(?:#.*)?", stripped)
        if match is None or any(char in match.group(3) for char in "*,<>=!~"):
            result["unparsed"].append({"line": number, "text": line})
            continue
        normalized = re.sub(r"[-_.]+", "-", match.group(1)).lower()
        pin = {"name": normalized, "raw_name": match.group(1), "operator": match.group(2),
               "value": match.group(3), "marker": (match.group(4) or "").strip(), "line": number,
               "raw_line": line}
        if normalized in duplicates:
            result["unparsed"].append({"line": number, "text": line, "reason": "duplicate normalized package"})
        elif normalized in seen:
            result["unparsed"].append({"line": number, "text": line, "reason": "duplicate normalized package"})
            result["unparsed"].append({"line": seen[normalized]["line"], "text": seen[normalized]["raw_line"],
                                       "reason": "duplicate normalized package"})
            seen.pop(normalized)
            duplicates.add(normalized)
        else:
            seen[normalized] = pin
    result["pins"] = sorted(seen.values(), key=lambda pin: pin["name"])
    return result


def capture(spec: dict) -> dict:
    spec = _object(spec, "spec")
    model_input = _object(spec.get("model"), "model")
    model = {field: model_input.get(field) for field in MODEL_FIELDS}
    for field in ("id", "revision"):
        model[field] = _string(model[field], f"model.{field}")
    for field in MODEL_FIELDS[2:]:
        if model[field] is not None:
            model[field] = _string(model[field], f"model.{field}")
    declarations = spec.get("components")
    if not isinstance(declarations, list):
        raise MigrationError("components must be a list")
    components = []
    missing = []
    seen = set()
    for raw in declarations:
        item = _object(raw, "component")
        name = _string(item.get("name"), "component.name")
        role = _string(item.get("role"), "component.role")
        if role not in ROLES:
            raise MigrationError(f"unsupported component.role: {role}")
        key = (name, role)
        if key in seen:
            raise MigrationError(f"duplicate component: {key}")
        seen.add(key)
        distribution = item.get("distribution")
        if distribution is not None:
            distribution = _string(distribution, "component.distribution")
            try:
                version = importlib.metadata.version(distribution)
                package = {"name": distribution, "version": version, "status": "present", "scope": "capture_interpreter"}
            except importlib.metadata.PackageNotFoundError:
                package = {"name": distribution, "version": None, "status": "missing", "scope": "capture_interpreter"}
                missing.append(f"{role}/{name}: distribution {distribution} not installed in current interpreter")
        else:
            package = {"name": None, "version": None, "status": "undeclared", "scope": "capture_interpreter"}
            missing.append(f"{role}/{name}: distribution undeclared")
        checkout_value = item.get("git_checkout")
        requested_ref = item.get("git_ref")
        source_declarations = item.get("source", [])
        if not isinstance(source_declarations, list):
            raise MigrationError("component.source must be a list")
        dependency_declarations = item.get("dependency_files", [])
        if not isinstance(dependency_declarations, list) or any(not isinstance(path, str) for path in dependency_declarations):
            raise MigrationError("component.dependency_files must be a list of paths")
        if len(dependency_declarations) != len(set(dependency_declarations)):
            raise MigrationError("component.dependency_files contains duplicates")
        if checkout_value is None:
            if source_declarations or dependency_declarations or requested_ref is not None:
                raise MigrationError("component.git_checkout is required for selected files and git_ref")
            git = {"checkout": None, "head": None, "ref": None, "revision": None,
                   "dirty_tracked": None, "status": "undeclared"}
            sources = []
            dependencies = []
            missing.append(f"{role}/{name}: git checkout undeclared")
        else:
            checkout = Path(_string(checkout_value, "component.git_checkout")).resolve()
            head = _run_git(checkout, "rev-parse", "HEAD")
            root = _run_git(checkout, "rev-parse", "--show-toplevel")
            if head is None or root is None or Path(root).resolve() != checkout:
                git = {"checkout": str(checkout), "head": None, "ref": requested_ref,
                       "revision": None, "dirty_tracked": None, "status": "missing"}
                missing.append(f"{role}/{name}: git HEAD unavailable or checkout is not repository root")
            else:
                if requested_ref is not None:
                    revision = _git_ref(checkout, _string(requested_ref, "component.git_ref"))
                    git = {"checkout": str(checkout), "head": head, "ref": requested_ref,
                           "revision": revision, "dirty_tracked": None,
                           "status": "present" if revision is not None else "missing_ref"}
                    if revision is None:
                        missing.append(f"{role}/{name}: git ref {requested_ref} unavailable")
                else:
                    porcelain = _run_git(checkout, "status", "--porcelain", "--untracked-files=no")
                    git = {"checkout": str(checkout), "head": head, "ref": None,
                           "revision": head, "dirty_tracked": bool(porcelain) if porcelain is not None else None,
                           "status": "present" if porcelain is not None else "partial"}
                    if porcelain is None:
                        missing.append(f"{role}/{name}: tracked dirty status unavailable")
            revision = git["revision"] if requested_ref is not None else None
            sources = ([_source_entry(checkout, _object(entry, "source entry"), revision) for entry in source_declarations]
                       if requested_ref is None or revision is not None else [])
            dependencies = ([_dependency_entry(checkout, path, revision) for path in dependency_declarations]
                            if requested_ref is None or revision is not None else [
                                {"path": path, "origin": requested_ref, "status": "unavailable", "sha256": None,
                                 "pins": [], "unparsed": []} for path in dependency_declarations])
            for entry in dependencies:
                if entry["status"] != "present":
                    missing.append(f"{role}/{name}: dependency file {entry['path']} {entry['status']}")
                if entry["unparsed"]:
                    missing.append(f"{role}/{name}: dependency file {entry['path']} has unparsed lines")
            for source in sources:
                if source["status"] != "present":
                    missing.append(f"{role}/{name}: source {source['path']} {source['status']}")
                if not source["symbols"]:
                    missing.append(f"{role}/{name}: source {source['path']} has no observed API symbols")
                for symbol in source["symbols"]:
                    if symbol["status"] != "present":
                        missing.append(f"{role}/{name}: symbol {source['path']}:{symbol['name']} {symbol['status']}")
        if not sources:
            missing.append(f"{role}/{name}: no selected source or API symbols")
        components.append({"name": name, "role": role, "distribution": package, "git": git,
                           "source": sources, "dependency_files": dependencies})
    for field in MODEL_FIELDS[2:]:
        if model[field] is None:
            missing.append(f"model.{field} undeclared")
    if not components:
        missing.append("no components declared")
    return {"schema_version": 1, "kind": "capture", "model": model,
            "components": components, "missing_evidence": missing}


def _source_map(component: dict) -> dict:
    return {entry["path"]: entry for entry in component.get("source", [])}


def _dependency_map(component: dict) -> dict:
    return {entry["path"]: entry for entry in component.get("dependency_files", [])}


def _symbol_map(source: dict) -> dict:
    return {entry["name"]: entry for entry in source.get("symbols", [])}


def _signature_change(before: dict | None, after: dict | None, method: bool = False) -> str:
    if before is None or after is None:
        return "signature_changed"
    if before.get("async") != after.get("async"):
        return "incompatible_signature"
    def signature(spec):
        return inspect.Signature([
            inspect.Parameter(arg["name"], getattr(inspect.Parameter, arg["kind"].upper()),
                              default=inspect.Parameter.empty if arg["default"] is None else object())
            for arg in spec["parameters"]
        ])

    old, new = signature(before), signature(after)
    param = inspect.Parameter
    params = list(old.parameters.values())
    positional = [p for p in params if p.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)]
    variadic = any(p.kind == param.VAR_POSITIONAL for p in params)
    accepts_keywords = any(p.kind == param.VAR_KEYWORD for p in params)
    extra = "_extra_argument"
    while extra in old.parameters or extra in new.parameters:
        extra += "_"
    # Only issue the strong verdict if an old legal call actually fails to bind.
    # A bounded sample cannot establish equivalence for wrappers, defaults or runtime semantics.
    for count in range(1 if method and positional else 0, len(positional) + 1 + int(variadic)):
        args = [None] * count
        remaining = [p for p in params if p not in positional[:count]
                     and p.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)]
        for include_optional in (False, True):
            kwargs = {p.name: None for p in remaining if include_optional or p.default is param.empty}
            if include_optional and accepts_keywords:
                kwargs[extra] = None
            try:
                old.bind(*args, **kwargs)
            except TypeError:
                continue
            try:
                new.bind(*args, **kwargs)
            except TypeError:
                return "incompatible_signature"
    return "signature_review"


def diff(before: dict, after: dict) -> dict:
    for snapshot, label in ((before, "before"), (after, "after")):
        _object(snapshot, label)
        if snapshot.get("schema_version") != 1 or snapshot.get("kind") != "capture":
            raise MigrationError(f"{label} is not a v1 capture")
        _object(snapshot.get("model"), f"{label}.model")
        if not isinstance(snapshot.get("components"), list):
            raise MigrationError(f"{label}.components must be a list")
    model_changes = {field: {"before": before["model"].get(field), "after": after["model"].get(field)}
                     for field in MODEL_FIELDS if before["model"].get(field) != after["model"].get(field)}
    old = {(c["name"], c["role"]): c for c in before["components"]}
    new = {(c["name"], c["role"]): c for c in after["components"]}
    component_changes = []
    environment_changed = False
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key), new.get(key)
        if a is None or b is None:
            component_changes.append({"name": key[0], "role": key[1], "status": "added" if a is None else "removed",
                                      "package": None, "git": None, "source": [], "interfaces": [],
                                      "dependencies": []})
            environment_changed = True
            continue
        package = {"before": a.get("distribution"), "after": b.get("distribution")} if a.get("distribution") != b.get("distribution") else None
        # Checkout location and ref spelling are provenance, not code identity.
        git_identity = lambda c: (c.get("revision"), c.get("dirty_tracked"), c.get("status"))
        git = ({"before": a.get("git"), "after": b.get("git")}
               if git_identity(a.get("git") or {}) != git_identity(b.get("git") or {}) else None)
        source_changes = []
        interfaces = []
        dependency_changes = []
        dependencies_a, dependencies_b = _dependency_map(a), _dependency_map(b)
        for path in sorted(dependencies_a.keys() | dependencies_b.keys()):
            da, db = dependencies_a.get(path), dependencies_b.get(path)
            if da is None or db is None:
                dependency_changes.append({"path": path, "status": "selection_changed", "pins": []})
                continue
            if da.get("status") != "present" or db.get("status") != "present":
                dependency_changes.append({"path": path, "status": "unobserved", "pins": [],
                                           "before_status": da.get("status"), "after_status": db.get("status")})
                continue
            pins_a = {pin["name"]: pin for pin in da.get("pins", [])}
            pins_b = {pin["name"]: pin for pin in db.get("pins", [])}
            incomplete = bool(da.get("unparsed") or db.get("unparsed"))
            pin_changes = []
            for package_name in sorted(pins_a.keys() | pins_b.keys()):
                pa, pb = pins_a.get(package_name), pins_b.get(package_name)
                if pa is None or pb is None:
                    state = "presence_unknown" if incomplete else "added" if pa is None else "removed"
                elif (pa.get("operator"), pa.get("value"), pa.get("marker")) != (pb.get("operator"), pb.get("value"), pb.get("marker")):
                    state = "changed"
                else:
                    continue
                pin_changes.append({"name": package_name, "status": state, "before": pa, "after": pb})
            if pin_changes or da.get("sha256") != db.get("sha256") or incomplete:
                dependency_changes.append({"path": path, "status": "incomplete" if incomplete else "changed" if pin_changes
                                           else "text_changed_pins_same", "before_sha256": da.get("sha256"),
                                           "after_sha256": db.get("sha256"), "pins": pin_changes,
                                           "before_unparsed": da.get("unparsed", []), "after_unparsed": db.get("unparsed", [])})
        sources_a, sources_b = _source_map(a), _source_map(b)
        for path in sorted(sources_a.keys() | sources_b.keys()):
            sa, sb = sources_a.get(path), sources_b.get(path)
            if sa is None or sb is None:
                source_changes.append({"path": path, "status": "selection_changed"})
                continue
            source_changed = sa.get("sha256") != sb.get("sha256") or sa.get("status") != sb.get("status")
            symbols_a, symbols_b = _symbol_map(sa), _symbol_map(sb)
            for symbol in sorted(symbols_a.keys() | symbols_b.keys()):
                left, right = symbols_a.get(symbol), symbols_b.get(symbol)
                left_status = left.get("status") if left else "unselected"
                right_status = right.get("status") if right else "unselected"
                if left is None or right is None:
                    state = "selection_changed"
                elif sa.get("status") != "present" or sb.get("status") != "present":
                    state = "unobserved"
                elif left_status != right_status:
                    state = ("added" if left_status == "missing" and right_status == "present"
                             else "removed" if left_status == "present" and right_status == "missing"
                             else "evidence_changed")
                elif left_status == "present" and left.get("signature") != right.get("signature"):
                    state = _signature_change(left.get("signature"), right.get("signature"), method="." in symbol)
                elif left_status == "present" and left.get("ast_sha256") != right.get("ast_sha256"):
                    state = "same_signature_implementation_changed"
                else:
                    continue
                interfaces.append({"path": path, "symbol": symbol, "status": state,
                                   "before_signature": left.get("signature") if left else None,
                                   "after_signature": right.get("signature") if right else None})
            if source_changed:
                if sa.get("status") != "present" or sb.get("status") != "present":
                    source_status = "evidence_changed"
                elif not any(item["path"] == path and item["status"] not in ("selection_changed", "unobserved")
                             for item in interfaces):
                    source_status = "changed_outside_selected_symbols"
                else:
                    source_status = "changed"
                source_changes.append({"path": path, "status": source_status,
                                       "before_sha256": sa.get("sha256"), "after_sha256": sb.get("sha256"),
                                       "before_status": sa.get("status"), "after_status": sb.get("status")})
        if package or git or source_changes or interfaces or dependency_changes:
            environment_changed = True
            component_changes.append({"name": key[0], "role": key[1], "status": "changed", "package": package,
                                      "git": git, "source": source_changes, "interfaces": interfaces,
                                      "dependencies": dependency_changes})
    missing = [f"before: {item}" for item in before.get("missing_evidence", [])]
    missing += [f"after: {item}" for item in after.get("missing_evidence", [])]
    model_changed = bool(model_changes)
    earliest = "environment_api" if environment_changed else "model_token_forward" if model_changed else None
    required = "environment_api" if missing or environment_changed else "model_token_forward" if model_changed else "loss_weights_rollout_objective"
    probes = []
    if required == "environment_api":
        probes.append("Resolve missing package/build, commit, source and API evidence first; inspect selected API calls and import/instantiate on the target stack.")
    if required in ("environment_api", "model_token_forward"):
        probes.append("With the declared model revision, check tokenizer/config hashes, token IDs and one forward pass on fixed input.")
        probes.append("Run fixed-input loss, weight synchronization, rollout and objective checks before quality evaluation.")
    else:
        probes.append("No static change observed; still run fixed-input loss, weight synchronization, rollout, objective and quality checks.")
    if environment_changed and model_changed:
        advice = "Both stack and model changed: bridge old model on new stack, then new model on that stack; compare fixed inputs at each step."
    elif environment_changed:
        advice = "Same-model cross-stack bridge: pin model revision and hashes; compare old and new stacks on fixed inputs."
    elif model_changed:
        advice = "Model bridge: pin stack build and compare old and new model tokenization, forward, loss and rollout on fixed inputs."
    else:
        advice = "Static declarations match; verify build identity, runtime behavior and quality before release."
    if missing:
        advice = "Complete missing environment and model identity evidence before executing the bridge. " + advice
    return {"schema_version": 1, "kind": "diff", "changes": {"model": model_changes, "components": component_changes},
            "missing_evidence": missing, "earliest_affected_layer": earliest,
            "earliest_required_probe": required, "minimum_probes": probes,
            "bridge_advice": advice,
            "release_gate": {"status": "blocked_pending_behavioral_validation",
                             "reason": "Static identity and API evidence cannot establish runtime compatibility, quality or release readiness."}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("capture").add_argument("spec", type=Path)
    compare = sub.add_parser("diff")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            result = capture(json.loads(args.spec.read_text()))
        else:
            result = diff(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
    except (MigrationError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
