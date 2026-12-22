"""Publish the SignPy HF Space via the Hub API (user-run, network).

Assembles the Space repository from the working tree (entry point, Space
card, pinned requirements, the signpy package) and uploads it with
huggingface_hub. Binary files (fonts, vignettes) go through Xet
automatically — no git involved, so no git credentials popup and no
force-push needed. Remote files absent from the assembly are deleted
(exact mirror), except HF-owned repo metadata.

Usage: just space-publish <hf-user>/<space-name>
Requires one-time auth: uv run --locked hf auth login
"""

import argparse
import ast
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
SPACE_FILES = ("app.py", "requirements.txt", "README.md")
KEEP_REMOTE = {".gitattributes"}  # HF-owned repo metadata, never deleted


def assemble(work: Path) -> None:
    """Copy the Space file set into ``work`` (pure, offline)."""
    for name in SPACE_FILES:
        shutil.copy2(ROOT / "space" / name, work / name)
    shutil.copytree(
        ROOT / "signpy",
        work / "signpy",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def local_files(work: Path) -> set[str]:
    """Return the assembled files as posix paths relative to ``work``."""
    return {path.relative_to(work).as_posix() for path in work.rglob("*") if path.is_file()}


def check_python_310_compatible(work: Path) -> None:
    """Refuse to upload files that do not parse with the Python 3.10 grammar.

    The Space's ZeroGPU image is fixed at Python 3.10 while ruff formats the
    repo for py314 and can emit 3.14-only syntax (e.g. PEP 758 unparenthesized
    multi-except); local tests run on 3.14 and cannot catch that. Raises
    SyntaxError with the offending file and line.
    """
    for path in sorted(work.rglob("*.py")):
        ast.parse(
            path.read_text(encoding="utf-8"),
            filename=str(path),
            feature_version=(3, 10),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("space_id", help="HF Space id, e.g. vlemeur/signpy")
    parser.add_argument(
        "--dry-run", action="store_true", help="assemble and list files, no network"
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        assemble(work)
        try:
            check_python_310_compatible(work)
        except SyntaxError as error:
            raise SystemExit(
                f"Publish aborted: {error.filename}:{error.lineno} is not valid Python 3.10 "
                f"({error.msg}). The Space image is fixed at Python 3.10 — rephrase the code."
            ) from error
        files = local_files(work)
        if args.dry_run:
            print(f"Would upload {len(files)} files to {args.space_id}:")
            for name in sorted(files):
                print(f"  {name}")
            return
        api = HfApi()
        remote = set(api.list_repo_files(args.space_id, repo_type="space"))
        stale = sorted(remote - files - KEEP_REMOTE)
        if stale:
            print(f"Deleting {len(stale)} stale remote files")
            api.delete_files(
                args.space_id,
                stale,
                repo_type="space",
                commit_message="Remove stale Space files",
            )
        api.upload_folder(
            repo_id=args.space_id,
            folder_path=str(work),
            repo_type="space",
            commit_message="Deploy SignPy Space",
        )
    print(f"Published to https://huggingface.co/spaces/{args.space_id}")
    print("Watch the build in the Space's Logs tab.")


if __name__ == "__main__":
    main()
