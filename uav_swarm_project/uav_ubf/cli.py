from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .arbiter import Arbiter
from .behaviors import default_behaviors
from .controller import Controller
from .data_adapter import CSVDroneEventAdapter
from .metrics import attach_weights, summarize


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run UBF UAV swarm discrete-event simulation.")
    parser.add_argument("--csv", required=True, help="Path to synthetic_drone_swarm_dataset.csv")
    parser.add_argument("--out", default="outputs/run_log.json", help="JSON output log path")
    parser.add_argument("--summary", default="outputs/summary.json", help="JSON summary path")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional CSV row limit for quick runs")
    parser.add_argument("--disable-learning", action="store_true", help="Run fixed-rule UBF without parameter updates")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    csv_path = Path(args.csv)
    out_path = Path(args.out)
    summary_path = Path(args.summary)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    adapter = CSVDroneEventAdapter(csv_path, max_rows=args.max_rows)
    controller = Controller(
        behaviors=default_behaviors(),
        arbiter=Arbiter(),
        learning_enabled=not args.disable_learning,
    )

    records: list[dict[str, Any]] = []
    for snapshot, events in adapter.events():
        controller.ingest_snapshot(snapshot)
        for event in events:
            record = controller.handle_event(event)
            attach_weights(records + [record], controller.arbiter.params.weights)
            records.append(record)

    summary = summarize(records, controller.state)
    summary["final_weights"] = {k: round(v, 5) for k, v in controller.arbiter.params.weights.items()}
    summary["q_table_size"] = len(controller.arbiter.params.q_table)
    summary["learning_enabled"] = not args.disable_learning
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
