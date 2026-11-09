#!/usr/bin/env python3
"""Start the allowlisted paper-study worker in an isolated haiqin snapshot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys


PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from scripts.remote_workflow.paper_study_runtime import PaperStudyWorker


def worker_class(study):
    from scripts.remote_workflow.paper_study_aca import AcaStudyWorker
    from scripts.remote_workflow.paper_study_niu import NiuStudyWorker
    from scripts.remote_workflow.paper_study_transfer import LdStudyWorker, MtclStudyWorker

    from scripts.remote_workflow.paper_study_q_data import NativeQLdSourceWorker, NativeQPrepareWorker
    from scripts.remote_workflow.paper_study_q_target import NativeQTargetWorker

    classes = {
        "ld2022": LdStudyWorker, "aca2025": AcaStudyWorker, "mtcl2026": MtclStudyWorker,
        "nativeq-prepare": NativeQPrepareWorker, "nativeq-ld-source": NativeQLdSourceWorker,
        "nativeq-target": NativeQTargetWorker, "niu2019": NiuStudyWorker,
    }
    return classes.get(study, PaperStudyWorker)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    def interrupted(signum, _frame):
        raise SystemExit(f"Paper-study worker received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    request = json.loads((args.run_dir / "request.json").read_bytes())
    plan = request.get("study_plan") if isinstance(request, dict) else None
    study = plan.get("study") if isinstance(plan, dict) else None
    return worker_class(study if isinstance(study, str) else None)(args.run_dir).execute()


if __name__ == "__main__":
    raise SystemExit(main())
