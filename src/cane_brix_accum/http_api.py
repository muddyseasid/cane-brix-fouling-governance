from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .evap_version_db import (
    BatchNotFoundError,
    OptimisticLockError,
    RuleVersion,
    VersionNotFoundError,
)
from .orchestrator import EvaporatorOrchestrator
from .pan_stream_loader import StreamLoadError

ROUTE_TABLE = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active rule version check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/evaporator/batches", "summary": "Submit evaporator Brix batch for alignment"},
    {"method": "GET", "path": "/api/v1/evaporator/status", "summary": "Query active accumulators, watermark, and theta"},
    {"method": "GET", "path": "/api/v1/evaporator/reconcile", "summary": "Run cross-split numeric parity reconciliation"},
    {"method": "POST", "path": "/api/v1/evaporator/rollback", "summary": "Roll back active rule version and isolate stale state"},
    {"method": "POST", "path": "/api/v1/evaporator/retract", "summary": "Retract a committed late-shard batch cleanly"},
    {"method": "POST", "path": "/api/v1/evaporator/versions", "summary": "Register and activate a new evaporator rule version"},
    {"method": "GET", "path": "/api/v1/evaporator/governance", "summary": "Query tube-bundle governance state and adjudication evidence"},
    {"method": "POST", "path": "/api/v1/evaporator/governance/adjudicate", "summary": "Adjudicate suppression profiles and persist the evidence record"},
]


class EvaporatorRouter:
    """Stateless HTTP route dispatcher backed by EvaporatorOrchestrator."""

    def __init__(self, orchestrator: EvaporatorOrchestrator) -> None:
        self._orch = orchestrator

    def _decode_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        try:
            decoded = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded

    def dispatch(self, method: str, raw_path: str, body: bytes = b"") -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                active = self._orch.store.get_active_version()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "cane_brix_accum",
                    "active_rule_version": active.version_id,
                    "lock_rev": active.lock_rev,
                }

            if upper_method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": ROUTE_TABLE}

            if upper_method == "GET" and path == "/api/v1/evaporator/status":
                return HTTPStatus.OK, self._orch.get_status()

            if upper_method == "GET" and path == "/api/v1/evaporator/reconcile":
                count = int(query.get("count", ["60"])[0])
                seed = int(query.get("seed", ["9904"])[0])
                count = max(10, min(500, count))
                return HTTPStatus.OK, self._orch.run_reconcile(sample_count=count, seed=seed)

            if upper_method == "GET" and path == "/api/v1/evaporator/governance":
                return HTTPStatus.OK, self._orch.get_governance_status()

            if upper_method == "POST" and path == "/api/v1/evaporator/governance/adjudicate":
                payload = self._decode_json(body)
                count = int(payload.get("sample_count", 150))
                count = max(150, min(600, count))
                return HTTPStatus.OK, self._orch.run_governance_adjudication(sample_count=count)

            if upper_method == "POST" and path == "/api/v1/evaporator/batches":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                readings = payload.get("readings")
                if not batch_key or not isinstance(readings, list):
                    return HTTPStatus.BAD_REQUEST, {"error": "batch_key and readings list are required"}
                wm = payload.get("watermark_ts")
                exp_rev = payload.get("expected_lock_rev")
                receipt = self._orch.submit_batch(
                    batch_key=batch_key,
                    raw_readings=readings,
                    watermark_ts=float(wm) if wm is not None else None,
                    expected_lock_rev=int(exp_rev) if exp_rev is not None else None,
                )
                return HTTPStatus.OK, receipt.to_dict()

            if upper_method == "POST" and path == "/api/v1/evaporator/rollback":
                payload = self._decode_json(body)
                target = str(payload.get("target_version_id", "")).strip()
                if not target:
                    return HTTPStatus.BAD_REQUEST, {"error": "target_version_id is required"}
                exp_rev = payload.get("expected_lock_rev")
                result = self._orch.rollback_version(
                    target_version_id=target,
                    expected_lock_rev=int(exp_rev) if exp_rev is not None else None,
                )
                return HTTPStatus.OK, result

            if upper_method == "POST" and path == "/api/v1/evaporator/retract":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return HTTPStatus.BAD_REQUEST, {"error": "batch_key is required"}
                exp_rev = payload.get("expected_lock_rev")
                result = self._orch.retract_batch(
                    batch_key=batch_key,
                    expected_lock_rev=int(exp_rev) if exp_rev is not None else None,
                )
                return HTTPStatus.OK, result

            if upper_method == "POST" and path == "/api/v1/evaporator/versions":
                payload = self._decode_json(body)
                vid = str(payload.get("version_id", "")).strip()
                if not vid:
                    return HTTPStatus.BAD_REQUEST, {"error": "version_id is required"}
                rule = RuleVersion(
                    version_id=vid,
                    brix_anchor=float(payload.get("brix_anchor", 65.0)),
                    htc_anchor=float(payload.get("htc_anchor", 2400.0)),
                    fouling_lr=float(payload.get("fouling_lr", 0.08)),
                    decay_factor=float(payload.get("decay_factor", 0.02)),
                    clip_norm=float(payload.get("clip_norm", 4.5)),
                    brix_weight=float(payload.get("brix_weight", 0.62)),
                    htc_weight=float(payload.get("htc_weight", 0.38)),
                    invert_spike_limit=float(payload.get("invert_spike_limit", 3.2)),
                )
                exp_rev = payload.get("expected_lock_rev")
                activated = self._orch.register_and_activate_rule(
                    rule,
                    expected_lock_rev=int(exp_rev) if exp_rev is not None else None,
                )
                return HTTPStatus.CREATED, activated.to_dict()

            return HTTPStatus.NOT_FOUND, {"error": "route_not_found", "path": path, "method": upper_method}

        except OptimisticLockError as exc:
            return HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)}
        except (VersionNotFoundError, BatchNotFoundError) as exc:
            return HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)}
        except (StreamLoadError, ValueError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "invalid_request", "detail": str(exc)}


def create_http_server(
    orchestrator: EvaporatorOrchestrator,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create a multi-threaded stdlib HTTP server wired to EvaporatorRouter."""
    router = EvaporatorRouter(orchestrator)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:
            status, payload = router.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw_body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)
