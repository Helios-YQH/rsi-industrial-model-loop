"""Local entry point for the official Harness SDK."""
import os
import sys

from contest_harness.cli import main


if __name__ == "__main__":
    os.environ.setdefault("CONTEST_SUBMISSION", "app.contest_submission")
    raise SystemExit(main(sys.argv))
