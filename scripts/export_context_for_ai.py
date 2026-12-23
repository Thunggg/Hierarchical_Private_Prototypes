#!/usr/bin/env python
"""Export a single structured .txt context bundle for AI web readers.

Includes:
1. Full directory tree of ``implementation/`` (excluding caches/venvs) so the AI
   knows every existing file.
2. Manifest of remaining (non-embedded) files with file sizes.
3. Full contents of the core source code, audits, configs, EC2 scripts, and
   LaTeX manuscript sections.

Usage:
    python scripts/export_context_for_ai.py
    python scripts/export_context_for_ai.py --out context_for_ai.txt --include-tests
"""
from __future__ import annotations

import argparse
from pathlib import Path

IGNORE_DIRS = {
    ".venv",
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "_backup",
}

IGNORE_SUFFIXES = {".pyc", ".pyo", ".egg-info"}

# Curated core files (relative to implementation/) embedded in full by default.
CORE_PATTERNS = [
    "README.md",
    "TODO_IMPLEMENTATION.md",
    "pyproject.toml",
    "requirements.txt",
    "requirements-gpu.txt",
    "audits/math_to_code_audit.md",
    "audits/implementation_gaps.md",
    "audits/paper_implementation_spec.md",
    "docs/implementation_notes.md",
    "docs/paper_figure_mapping.md",
    "docs/data_format.md",
    "docs/ec2_experiment_guide.md",
    "configs/default.yaml",
    "configs/rq1.yaml",
    "configs/rq2.yaml",
    "configs/rq3.yaml",
    "configs/sensitivity/dinov2_rq1.yaml",
    "configs/sensitivity/swag_rq1.yaml",
    "configs/sensitivity/clip_laion2b_rq1.yaml",
    "configs/sensitivity/fgvc_aircraft_rq1.yaml",
    "scripts/run_one_shot_ec2.sh",
    "scripts/run_all_ec2.sh",
    "scripts/setup_ec2.sh",
    "scripts/download_inat2018.sh",
    "scripts/verify_local_archive.py",
    "src/hierarchical_private_prototype/__init__.py",
    "src/hierarchical_private_prototype/cli.py",
    "src/hierarchical_private_prototype/threat_model.py",
    "src/hierarchical_private_prototype/data/*.py",
    "src/hierarchical_private_prototype/methods/*.py",
    "src/hierarchical_private_prototype/baselines/*.py",
    "src/hierarchical_private_prototype/attacks/*.py",
    "src/hierarchical_private_prototype/metrics/*.py",
    "src/hierarchical_private_prototype/theory/*.py",
    "src/hierarchical_private_prototype/experiments/runner.py",
    "src/hierarchical_private_prototype/experiments/run_experiment.py",
    "src/hierarchical_private_prototype/experiments/export_paper_data.py",
    "src/hierarchical_private_prototype/experiments/integrity.py",
    "src/hierarchical_private_prototype/experiments/verify_theory.py",
    "paper/main.tex",
    "paper/sections/*.tex",
    "paper/appendix/*.tex",
]

TEST_PATTERNS = ["tests/*.py"]
UTIL_PATTERNS = ["src/hierarchical_private_prototype/utils/*.py"]


def _should_skip(rel: Path) -> bool:
    return any(
        part in IGNORE_DIRS or part.endswith(".egg-info") for part in rel.parts
    ) or rel.suffix in IGNORE_SUFFIXES


def _collect_files(root: Path, out_file: Path) -> list[Path]:
    files: list[Path] = []
    out_resolved = out_file.resolve()
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.resolve() == out_resolved:
            continue
        rel = p.relative_to(root)
        if _should_skip(rel):
            continue
        files.append(rel)
    return files


def _expand_patterns(root: Path, patterns: list[str]) -> set[Path]:
    selected: set[Path] = set()
    for pat in patterns:
        for match in sorted(root.glob(pat)):
            if match.is_file():
                rel = match.relative_to(root)
                if not _should_skip(rel):
                    selected.add(rel)
    return selected


def _build_tree(root: Path, files: list[Path], embedded: set[Path]) -> list[str]:
    tree: dict = {}
    for rel in files:
        node = tree
        for part in rel.parts[:-1]:
            node = node.setdefault(part, {})
        node[rel.parts[-1]] = rel

    lines = [f"{root.name}/"]

    def walk(node: dict, prefix: str) -> None:
        items = sorted(node.items(), key=lambda kv: (not isinstance(kv[1], dict), kv[0]))
        for idx, (name, val) in enumerate(items):
            last = idx == len(items) - 1
            branch = "`-- " if last else "|-- "
            ext = "    " if last else "|   "
            if isinstance(val, dict):
                lines.append(f"{prefix}{branch}{name}/")
                walk(val, prefix + ext)
            else:
                size = (root / val).stat().st_size
                tag = " [INCLUDED]" if val in embedded else ""
                lines.append(f"{prefix}{branch}{name} ({size} B){tag}")

    walk(tree, "")
    return lines


def export_context(
    root: Path,
    out_path: Path,
    include_tests: bool = False,
    include_utils: bool = False,
    no_paper: bool = False,
) -> tuple[int, int, int]:
    all_files = _collect_files(root, out_path)
    patterns = list(CORE_PATTERNS)
    if no_paper:
        patterns = [p for p in patterns if not p.startswith("paper/")]
    if include_tests:
        patterns.extend(TEST_PATTERNS)
    if include_utils:
        patterns.extend(UTIL_PATTERNS)

    embedded = _expand_patterns(root, patterns)
    embedded_list = [f for f in all_files if f in embedded]
    summary_only = [f for f in all_files if f not in embedded]

    out_lines: list[str] = []
    out_lines.append("=" * 80)
    out_lines.append("HIERARCHICAL PRIVATE PROTOTYPES (ICML 2027 TOPIC M3) — AI CONTEXT BUNDLE")
    out_lines.append("=" * 80)
    out_lines.append(
        f"Total files in repository (excluding .venv/caches): {len(all_files)} | "
        f"Full contents embedded: {len(embedded_list)} | Listed by name only: {len(summary_only)}"
    )
    out_lines.append("")

    out_lines.append("## 1. FULL REPOSITORY TREE ([INCLUDED] = full content below)")
    out_lines.append("-" * 80)
    out_lines.extend(_build_tree(root, all_files, embedded))
    out_lines.append("")

    out_lines.append("## 2. REMAINING FILES (EXISTENCE MANIFEST ONLY, NOT EMBEDDED)")
    out_lines.append("-" * 80)
    for rel in summary_only:
        size = (root / rel).stat().st_size
        out_lines.append(f"- {rel.as_posix()} ({size} bytes)")
    out_lines.append("")

    out_lines.append("## 3. FULL CONTENTS OF IMPORTANT FILES")
    out_lines.append("-" * 80)
    for rel in embedded_list:
        fpath = root / rel
        content = fpath.read_text(encoding="utf-8", errors="replace").rstrip("\n")
        out_lines.append("")
        out_lines.append(f"<<< FILE: {rel.as_posix()} ({fpath.stat().st_size} bytes) >>>")
        out_lines.append(content)
        out_lines.append(f"<<< END FILE: {rel.as_posix()} >>>")

    text = "\n".join(out_lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return len(embedded_list), len(summary_only), len(text.encode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root, help="Repository root (default: implementation/)")
    parser.add_argument("--out", type=Path, default=default_root / "context_for_ai.txt", help="Output .txt path")
    parser.add_argument("--include-tests", action="store_true", help="Also embed tests/*.py in full")
    parser.add_argument("--include-utils", action="store_true", help="Also embed utils/*.py in full")
    parser.add_argument("--no-paper", action="store_true", help="Skip embedding paper/*.tex (list in tree only)")
    args = parser.parse_args(argv)

    n_emb, n_sum, total_bytes = export_context(
        args.root.resolve(),
        args.out.resolve(),
        include_tests=args.include_tests,
        include_utils=args.include_utils,
        no_paper=args.no_paper,
    )
    approx_tokens = total_bytes // 4
    print(
        f"Exported {args.out} | embedded={n_emb} files | listed_only={n_sum} files | "
        f"size={total_bytes / 1024:.1f} KB (~{approx_tokens:,} tokens)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
