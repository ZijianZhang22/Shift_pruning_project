"""Reuse the original Fresh400 recovery implementation with only two arms."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_recovery as original


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    original.EXTRA["repo_group_matched"] = ["fisher"]
    sys.argv = [
        str(ROOT / "run_recovery.py"), "--inputs", a.inputs, "--out", a.out,
        "--masks", "repo_group_matched", "--stage", "all", "--steps", "400",
        "--test-limit", "600",
    ] + (["--dry-run"] if a.dry_run else [])
    original.main()


if __name__ == "__main__":
    main()
