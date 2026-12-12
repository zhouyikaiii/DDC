#!/usr/bin/env python3
"""Offline verification of the pinned polygon_w20 training source package.

This checks the handoff commit identity and complete Git tree, then hashes the
vendored release files and their declared packaging changes. It never imports
the training framework or starts it.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys

SOURCE_COMMIT = "3c7c182f71780498528d4826d5fccf2580fdb1d5"
SOURCE_TREE = "33d1f06dd98b053a80d749501551a00298cc1358"
MANIFEST_SHA256 = "f9c65dd388c702b7b2f9bebe529975c874e75ab181e84e3c8955dc2b4c906f95"
MANIFEST_PATH = "training/baseline_source_manifest.json"
VENDOR_ROOT = "training/holosoma_baseline"


def _git_oid(kind: str, data: bytes) -> str:
    return hashlib.sha1(kind.encode() + b" " + str(len(data)).encode() + b"\0" + data).hexdigest()


def _relative_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or "\0" in value:
        raise ValueError("Invalid source path")
    p = PurePosixPath(value)
    if p.is_absolute() or any(x in ("", ".", "..") for x in value.split("/")):
        raise ValueError(f"Source path must be a canonical relative path: {value}")
    return p


def _tree_oid(rows: list[dict]) -> str:
    """Reconstruct a Git tree using all tracked paths, including omitted files."""
    tree: dict = {}
    seen = set()
    for row in rows:
        path = _relative_path(row["path"])
        if str(path) in seen:
            raise ValueError(f"Duplicate manifest path: {path}")
        seen.add(str(path))
        if row["git_mode"] not in ("100644", "100755"):
            raise ValueError(f"Unsupported Git mode: {path}")
        try:
            oid = bytes.fromhex(row["git_blob_sha1"])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid Git object ID: {path}") from exc
        if len(oid) != 20:
            raise ValueError(f"Invalid Git object ID: {path}")
        node = tree
        for part in path.parts[:-1]:
            if part in node and not isinstance(node[part], dict):
                raise ValueError(f"File/directory collision: {path}")
            node = node.setdefault(part, {})
        if path.name in node:
            raise ValueError(f"File/directory collision: {path}")
        node[path.name] = (row["git_mode"], oid)

    def digest(node: dict) -> str:
        records = []
        for name, value in node.items():
            key = name.encode("utf-8")
            if isinstance(value, dict):
                records.append((key + b"/", b"40000 " + key + b"\0" + bytes.fromhex(digest(value))))
            else:
                mode, oid = value
                records.append((key, mode.encode() + b" " + key + b"\0" + oid))
        return _git_oid("tree", b"".join(x[1] for x in sorted(records)))

    return digest(tree)


def _check_commit(encoded: str, expected_commit: str, expected_tree: str) -> None:
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid stored Git commit object") from exc
    if _git_oid("commit", data) != expected_commit:
        raise ValueError("Git commit object does not match the pinned commit")
    if data.split(b"\n", 1)[0] != b"tree " + expected_tree.encode():
        raise ValueError("Pinned commit does not reference the expected tree")


def _check_file(root: Path, row: dict) -> None:
    rel = _relative_path(row["path"])
    p = root.joinpath(*rel.parts)
    # A symlink at any level could silently substitute content outside the source.
    current = root
    if current.is_symlink():
        raise ValueError("Vendor root must not be a symlink")
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink in vendored source: {rel}")
    if not p.is_file():
        raise ValueError(f"Missing vendored source file: {rel}")
    data = p.read_bytes()
    if len(data) != row["release_size"] or hashlib.sha256(data).hexdigest() != row["release_sha256"]:
        raise ValueError(f"SHA256/size mismatch: {rel}")
    if not row.get("release_transformations"):
        if row["source_sha256"] != row["release_sha256"] or row["source_size"] != row["release_size"]:
            raise ValueError(f"Undeclared release transformation: {rel}")
        if _git_oid("blob", data) != row["git_blob_sha1"]:
            raise ValueError(f"Git blob mismatch: {rel}")
    executable = bool(p.stat().st_mode & 0o111)
    if executable != (row["git_mode"] == "100755"):
        raise ValueError(f"Executable mode mismatch: {rel}")


def _generated_directory(rel: PurePosixPath) -> bool:
    # Only runtime/build locations are ignored; extra source files fail closed.
    if rel.name in ("__pycache__", ".pytest_cache"):
        return True
    if len(rel.parts) == 1 and rel.name in ("logs", "logs_eval", "wandb", "outputs", "runs"):
        return True
    if rel.parent == PurePosixPath("src/holosoma") and rel.name.endswith(".egg-info"):
        return True
    return (rel.parent == PurePosixPath("src/holosoma/holosoma/data/robots")
            and (rel.name == "converted" or rel.name.startswith("converted_rank")))


def _check_extra_files(root: Path, expected: set[str]) -> int:
    ignored = 0
    for current, dirs, files in os.walk(root, followlinks=False):
        base = Path(current)
        for name in list(dirs):
            p = base / name
            rel = PurePosixPath(p.relative_to(root).as_posix())
            if _generated_directory(rel):
                dirs.remove(name)
                ignored += 1
            elif p.is_symlink():
                raise ValueError(f"Unexpected directory symlink: {rel}")
        for name in files:
            p = base / name
            rel = p.relative_to(root).as_posix()
            if rel not in expected:
                raise ValueError(f"Unexpected vendored file: {rel}")
    return ignored


def verify_source(repo_root: Path) -> dict:
    """Return a PASS record, or raise ValueError/OSError; no network or imports."""
    repo_root = Path(repo_root).resolve()
    manifest_path = repo_root / MANIFEST_PATH
    data = manifest_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Training source manifest differs from the pinned release manifest")
    manifest = json.loads(data)
    if (manifest["schema_version"] != 2 or manifest["source_commit"] != SOURCE_COMMIT
            or manifest["source_tree"] != SOURCE_TREE or manifest["vendor_root"] != VENDOR_ROOT):
        raise ValueError("Unexpected training source identity")
    _check_commit(manifest["source_commit_object_base64"], SOURCE_COMMIT, SOURCE_TREE)
    _check_commit(manifest["verified_source_commit_object_base64"],
                  manifest["verified_source_commit"], manifest["verified_source_tree"])
    rows = manifest["files"]
    if _tree_oid(rows) != SOURCE_TREE:
        raise ValueError("Tracked path/object list does not reconstruct the pinned source tree")
    original = [r for r in rows if r["path"] != "baseline_handoff.json"]
    if len(original) != len(rows) - 1 or _tree_oid(original) != manifest["verified_source_tree"]:
        raise ValueError("Handoff source is not the verified tree plus baseline_handoff.json")
    included = [row for row in rows if row["included"]]
    counts = {"all_tracked_files": len(rows), "included_files": len(included),
              "excluded_files": len(rows) - len(included),
              "included_source_bytes": sum(r["source_size"] for r in included),
              "included_bytes": sum(r["release_size"] for r in included),
              "modified_for_release_files": sum(bool(r.get("release_transformations")) for r in included)}
    if counts != manifest["counts"]:
        raise ValueError("Manifest file counts differ")
    vendor = repo_root / VENDOR_ROOT
    for row in included:
        _check_file(vendor, row)
    ignored = _check_extra_files(vendor, {row["path"] for row in included})
    handoff_data = (vendor / "baseline_handoff.json").read_bytes()
    if hashlib.sha256(handoff_data).hexdigest() != manifest["release_handoff_sha256"]:
        raise ValueError("Baseline handoff SHA256 differs")
    handoff = json.loads(handoff_data)
    if (handoff["verified_source_commit"] != manifest["verified_source_commit"]
            or handoff["verified_source_tree"] != manifest["verified_source_tree"]):
        raise ValueError("Handoff source identity differs")
    return {"status": "pass", "source_commit": SOURCE_COMMIT, "source_tree": SOURCE_TREE,
            "manifest_sha256": MANIFEST_SHA256, "handoff_sha256": manifest["release_handoff_sha256"],
            **counts, "ignored_generated_directories": ignored,
            "verification_scope": "Pinned commit/tree and every vendored file; excluded payloads are not required locally",
            "training_started": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--json", action="store_true", help="Print the verification record as JSON")
    args = parser.parse_args()
    try:
        result = verify_source(args.repo_root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        if args.json:
            print(json.dumps({"status": "fail", "error": str(exc)}))
        else:
            print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"PASS: {result['included_files']} files, {result['included_bytes']} bytes; "
              f"source {SOURCE_COMMIT}; no training started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
