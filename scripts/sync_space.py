"""Publish the in-browser demo to its Hugging Face Space.

The Space is a static site made of the web UI, the exported classifier head and
the Space's own README (its config lives in the YAML front matter):

    space/README.md        → README.md
    app/static/index.html  → index.html
    app/static/model/*     → model/*

    python scripts/sync_space.py --dry-run        # list what would be uploaded
    HF_TOKEN=... python scripts/sync_space.py     # upload (CI does this on merge to main)

Only files that differ from the live Space are uploaded, and nothing is committed
(so the Space doesn't restart) when nothing changed. Files in the Space that are no
longer part of the demo are deleted.
"""

from __future__ import annotations

import argparse
import os
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPACE_ID = "johnsonnguyen78/album-genre-classifier"
FILES = {
    "README.md": ROOT / "space" / "README.md",
    "index.html": ROOT / "app" / "static" / "index.html",
    "model/head.bin": ROOT / "app" / "static" / "model" / "head.bin",
    "model/meta.json": ROOT / "app" / "static" / "model" / "meta.json",
}
# Paths in the Space that the sync owns; anything else there (e.g. .gitattributes) is left alone.
MANAGED = ["*.md", "*.html", "*.js", "*.css", "model/*"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default=SPACE_ID)
    ap.add_argument("--message", default="Sync from GitHub")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    missing = [str(src) for src in FILES.values() if not src.is_file()]
    if missing:
        raise SystemExit(f"missing files: {missing}")

    for dest, src in FILES.items():
        print(f"  {dest:18} {src.stat().st_size / 1e3:9.1f} kB")
    if args.dry_run:
        return

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

    token = os.environ.get("HF_TOKEN")  # falls back to a local `hf auth login` if unset
    api = HfApi(token=token)
    remote = api.list_repo_files(args.space, repo_type="space")

    ops = []
    for dest, src in FILES.items():
        if dest in remote:
            live = hf_hub_download(args.space, dest, repo_type="space", token=token)
            if Path(live).read_bytes() == src.read_bytes():
                continue
        ops.append(CommitOperationAdd(path_in_repo=dest, path_or_fileobj=str(src)))
    stale = [f for f in remote if f not in FILES and any(fnmatch(f, pat) for pat in MANAGED)]
    ops += [CommitOperationDelete(path_in_repo=f) for f in stale]

    if not ops:
        print(f"{args.space} is already up to date; nothing to commit")
        return
    for op in ops:
        print(f"  {'delete' if isinstance(op, CommitOperationDelete) else 'update'} {op.path_in_repo}")
    info = api.create_commit(
        repo_id=args.space, repo_type="space", operations=ops, commit_message=args.message
    )
    print(f"synced {args.space}: {info.commit_url}")


if __name__ == "__main__":
    main()
