"""Run all vertical benchmarks and write JSON artifacts consumed by the web demo.

Every metric written to disk is computed from real model predictions on
point-in-time temporal holdouts. Nothing is fabricated or hardcoded.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

from workbench.config import ARTIFACT_DIR, VERTICALS, WEB_DATA_DIR
from workbench.verticals.runner import run_vertical, save_artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force-synthetic",
        action="store_true",
        help="Skip public downloads and use seeded generators for all verticals.",
    )
    parser.add_argument(
        "--verticals",
        nargs="*",
        default=list(VERTICALS),
        choices=list(VERTICALS),
        help="Subset of verticals to run.",
    )
    args = parser.parse_args(argv)

    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    index: dict = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "command": "python -m benchmarks.run_all",
        "verticals": {},
        "integrity": {
            "rule": (
                "Every number in these artifacts comes from running this script on "
                "real predictions with strict temporal splits. No fabricated metrics."
            )
        },
    }

    for vertical in args.verticals:
        print(f"==> Running vertical: {vertical}", flush=True)
        artifact = run_vertical(vertical, force_synthetic=args.force_synthetic)
        path = save_artifact(artifact, vertical)  # type: ignore[arg-type]
        index["verticals"][vertical] = {
            "path": f"/data/{vertical}.json",
            "data_source": artifact["provenance"]["data_source"],
            "task": artifact["task"],
            "n_rows": artifact["provenance"]["n_rows"],
            "final_metrics": artifact["final_metrics"],
        }
        print(f"    wrote {path}", flush=True)

    index_path = WEB_DATA_DIR / "index.json"
    index_path.write_text(json.dumps(index, indent=2, default=str))
    (ARTIFACT_DIR / "index.json").write_text(index_path.read_text())
    print(f"==> Index: {index_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
