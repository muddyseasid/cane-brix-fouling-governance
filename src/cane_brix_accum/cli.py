from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from .brix_invariant_bench import BrixInvariantBench
from .http_api import create_http_server
from .orchestrator import EvaporatorOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cane-brix-accum",
        description="Multi-effect sugar evaporator Brix fouling micro-batch gradient alignment CLI",
    )
    parser.add_argument(
        "--db",
        default=":memory:",
        help="SQLite database path (default: :memory:)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run synthetic evaporator micro-batch alignment demo")
    p_demo.add_argument("--items", type=int, default=80, help="Number of synthetic readings")

    p_bench = sub.add_parser("bench", help="Benchmark throughput, P95 latency, and tracemalloc memory")
    p_bench.add_argument("--items", type=int, default=400, help="Upper item count for scaling point")
    p_bench.add_argument("--batch-size", type=int, default=25, help="Micro-batch size per step")

    p_replay = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify split/order/shard/offset parity plus retraction and version rollback",
    )
    p_replay.add_argument("--items", type=int, default=75, help="Sample stream length")

    p_govern = sub.add_parser(
        "govern",
        help="Adjudicate calandria tube-bundle suppression profiles and verify governance alignment",
    )
    p_govern.add_argument("--items", type=int, default=150, help="Calibration stream length")

    p_serve = sub.add_parser("serve", help="Start pure-stdlib HTTP alignment API server")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")

    return parser


def run_cli_command(argv: Sequence[str] | None = None) -> tuple[int, dict[str, Any]]:
    """Execute a CLI subcommand and return (exit_code, structured_payload)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    orch = EvaporatorOrchestrator(db_path=args.db)

    try:
        if args.command == "demo":
            result = orch.run_demo(sample_count=max(10, args.items))
            return 0, result

        if args.command == "bench":
            upper = max(40, args.items)
            lower = max(20, upper // 3)
            bench = BrixInvariantBench(orch.store.get_active_version())
            metrics = bench.run_streaming_bench(
                item_counts=(lower, upper),
                batch_size=max(1, args.batch_size),
            )
            return 0, metrics.to_dict()

        if args.command in ("fault-replay", "fuzz"):
            result = orch.run_fault_replay(sample_count=max(20, args.items))
            code = 0 if result["all_checks_passed"] else 1
            return code, result

        if args.command == "govern":
            adjudication = orch.run_governance_adjudication(sample_count=max(150, args.items))
            reconcile = orch.run_governance_reconcile()
            ok = adjudication["all_criteria_met"] and reconcile["all_consistent"]
            return (0 if ok else 1), {"adjudication": adjudication, "reconcile": reconcile}

        if args.command == "serve":
            server = create_http_server(orch, host=args.host, port=args.port)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
            return 0, {"status": "stopped", "host": args.host, "port": args.port}

        return 2, {"error": f"unknown_command: {args.command}"}
    finally:
        orch.close()


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli_command(argv)
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
