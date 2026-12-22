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
