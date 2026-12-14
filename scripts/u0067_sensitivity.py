"""Run, or check, the one sensitivity analysis of Phase 1a without the anchor U0067.

``run`` performs preflight checks 0-8, reserves the one run, computes the three tables and
writes the run record. It ends with code 0 (completed), 3 (stopped, no run consumed) or 4
(failed after the reservation: the run is consumed).

``accept`` is the acceptance check: it prints its failures and
notices and ends with code 0 only if the run is accepted. Both follow the U0067 amendment
r10 §2.4 and the Phase 1 preregistration r13 §7; the logic is in ``lgi.u0067``.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from lgi import u0067
from lgi.paths import DERIVED_DIR, PROJECT_ROOT


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run the chosen command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "accept"))
    parser.add_argument("--pins", required=True, type=Path, help="the pins file")
    parser.add_argument("--pins-sha256", required=True, help="the approved digest of the pins file")
    parser.add_argument(
        "--prior-record",
        action="append",
        default=[],
        help="name of an earlier record of this script that a dated decision lists",
    )
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            path = u0067.run(
                DERIVED_DIR,
                args.pins,
                args.pins_sha256,
                project_root=PROJECT_ROOT,
                prior_records=args.prior_record,
            )
        except u0067.PreflightStop as stop:
            if stop.__cause__ is not None:
                traceback.print_exception(stop.__cause__)
            print(f"STOPPED, no run consumed: {stop}", file=sys.stderr)
            return 3
        except BaseException:
            traceback.print_exc()
            print(
                "FAILED after the reservation: the one run is consumed. Look under "
                "data/derived/runs/ for a new *_u0067_sensitivity.json record, beside any "
                "earlier one that a dated decision lists; if there is no new one, the attempt "
                "has no record. Move nothing and run nothing again without a dated decision "
                "of the author.",
                file=sys.stderr,
            )
            return 4
        print(f"completed: {path}")
        print("The tables and the record are written. The run is accepted only by `accept`.")
        return 0
    failures, notices = u0067.accept_run(
        DERIVED_DIR,
        args.pins,
        args.pins_sha256,
        project_root=PROJECT_ROOT,
        prior_records=args.prior_record,
    )
    for notice in notices:
        print(f"notice: {notice}")
    for failure in failures:
        print(f"FAILURE: {failure}")
    if failures and all(failure.startswith("acceptance: ") for failure in failures):
        print(
            "These failures are about how this check was started or about its own code, "
            "not about the run: correct that and issue the acceptance check again."
        )
    print("ACCEPTED" if not failures else "NOT ACCEPTED")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
