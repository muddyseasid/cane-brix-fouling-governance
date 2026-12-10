from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from cane_brix_accum.brix_invariant_bench import generate_synthetic_stream
from cane_brix_accum.cli import run_cli_command
from cane_brix_accum.http_api import EvaporatorRouter, create_http_server
from cane_brix_accum.orchestrator import EvaporatorOrchestrator


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_returns_structured_alignment_summary(self) -> None:
        code, payload = run_cli_command(["demo", "--items", "40"])
        self.assertEqual(code, 0)
        self.assertEqual(payload["project"], "cane_brix_accum")
        self.assertTrue(payload["parity_all_passed"])
        self.assertLessEqual(payload["parity_max_delta"], 1e-12)
        self.assertTrue(payload["checkpoint_digest"])

    def test_cli_bench_reports_bounded_scaling_metrics(self) -> None:
        code, payload = run_cli_command(["bench", "--items", "90", "--batch-size", "20"])
        self.assertEqual(code, 0)
        self.assertTrue(payload["linear_bounded"])
        self.assertEqual(len(payload["points"]), 2)

    def test_cli_fault_replay_passes_all_invariants_and_rollback(self) -> None:
        code, payload = run_cli_command(["fault-replay", "--items", "45"])
        self.assertEqual(code, 0)
        self.assertTrue(payload["all_checks_passed"])
        self.assertTrue(payload["base_parity"]["all_passed"])
        self.assertTrue(payload["high_offset_parity"]["all_passed"])
        self.assertEqual(payload["rollback"]["active_version"], "evap-r1")

    def test_http_router_healthz_routes_and_not_found(self) -> None:
        orch = EvaporatorOrchestrator(":memory:")
        try:
            router = EvaporatorRouter(orch)
            s_h, body_h = router.dispatch("GET", "/healthz")
            self.assertEqual(s_h, 200)
            self.assertEqual(body_h["status"], "ok")

            s_r, body_r = router.dispatch("GET", "/routes")
            self.assertEqual(s_r, 200)
            paths = {item["path"] for item in body_r["routes"]}
            self.assertIn("/api/v1/evaporator/batches", paths)
            self.assertIn("/api/v1/evaporator/rollback", paths)

            s_404, body_404 = router.dispatch("GET", "/api/v1/evaporator/nonexistent")
            self.assertEqual(s_404, 404)
            self.assertEqual(body_404["error"], "route_not_found")
        finally:
            orch.close()

    def test_http_router_batch_status_reconcile_and_retract(self) -> None:
        orch = EvaporatorOrchestrator(":memory:")
        try:
            router = EvaporatorRouter(orch)
            rows = [r.to_dict() for r in generate_synthetic_stream(count=20, seed=9904, include_faults=True)]
            body = json.dumps({"batch_key": "http-b1", "readings": rows}).encode("utf-8")
            s_post, p_post = router.dispatch("POST", "/api/v1/evaporator/batches", body)
            self.assertEqual(s_post, 200)
            self.assertFalse(p_post["is_duplicate"])

            s_dup, p_dup = router.dispatch("POST", "/api/v1/evaporator/batches", body)
            self.assertEqual(s_dup, 200)
            self.assertTrue(p_dup["is_duplicate"])

            s_st, p_st = router.dispatch("GET", "/api/v1/evaporator/status")
            self.assertEqual(s_st, 200)
            self.assertEqual(p_st["committed_batches"], 1)

            s_rec, p_rec = router.dispatch("GET", "/api/v1/evaporator/reconcile?count=30&seed=9904")
            self.assertEqual(s_rec, 200)
            self.assertTrue(p_rec["all_passed"])

            s_ret, p_ret = router.dispatch(
                "POST",
                "/api/v1/evaporator/retract",
                json.dumps({"batch_key": "http-b1"}).encode("utf-8"),
            )
            self.assertEqual(s_ret, 200)
            self.assertFalse(p_ret["already_retracted"])
        finally:
            orch.close()

    def test_http_router_version_switch_and_rollback_propagates_state(self) -> None:
        orch = EvaporatorOrchestrator(":memory:")
        try:
            router = EvaporatorRouter(orch)
            rows = [r.to_dict() for r in generate_synthetic_stream(count=15, seed=99, include_faults=False)]
            router.dispatch(
                "POST",
                "/api/v1/evaporator/batches",
                json.dumps({"batch_key": "r1-batch", "readings": rows}).encode("utf-8"),
            )
            s_v2, p_v2 = router.dispatch(
                "POST",
                "/api/v1/evaporator/versions",
                json.dumps({"version_id": "evap-r2", "fouling_lr": 0.12}).encode("utf-8"),
            )
            self.assertEqual(s_v2, 201)
            self.assertEqual(p_v2["version_id"], "evap-r2")

            s_rb, p_rb = router.dispatch(
                "POST",
                "/api/v1/evaporator/rollback",
                json.dumps({"target_version_id": "evap-r1"}).encode("utf-8"),
            )
            self.assertEqual(s_rb, 200)
            self.assertEqual(p_rb["active_version"], "evap-r1")
            self.assertEqual(p_rb["previous_version"], "evap-r2")
        finally:
            orch.close()

    def test_ephemeral_localhost_server_smoke(self) -> None:
        orch = EvaporatorOrchestrator(":memory:")
        server = create_http_server(orch, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
            orch.close()


if __name__ == "__main__":
    unittest.main()
