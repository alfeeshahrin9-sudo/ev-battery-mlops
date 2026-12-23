"""Zero-dependency web dashboard for EV Battery MLOps metrics, evaluations & live inference."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pandas as pd

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
MLFLOW_URL = os.getenv("MLFLOW_URL", "http://localhost:5000")
PORT = int(os.getenv("PORT", "8501"))
HTML_PATH = Path(__file__).resolve().parent / "index.html"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _http_json(url: str, payload: dict[str, Any] | None = None) -> tuple[int, Any, float]:
    t0 = time.perf_counter()
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, json.loads(resp.read().decode("utf-8")), ms
    except urllib.error.HTTPError as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        return exc.code, {"detail": exc.read().decode("utf-8", errors="replace")}, ms
    except Exception as exc:
        ms = (time.perf_counter() - t0) * 1000.0
        return 0, {"detail": str(exc)}, ms


def _trajectories() -> tuple[str, list[dict[str, Any]]]:
    for label, sub in (("real (processed)", "processed"), ("synthetic", "synthetic")):
        p = DATA_DIR / sub / "features.parquet"
        if p.exists():
            df = pd.read_parquet(p, columns=["cell_id", "regime_group", "discharge_index", "soh"])
            cells: list[dict[str, Any]] = []
            for cid, grp in df.groupby("cell_id", sort=True):
                g = grp.sort_values("discharge_index")
                cells.append(
                    {
                        "cell_id": str(cid),
                        "regime_group": str(g["regime_group"].iloc[0]),
                        "cycles": [int(v) for v in g["discharge_index"]],
                        "soh": [round(float(v), 5) for v in g["soh"]],
                    }
                )
            return label, cells
    return "none", []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            body = HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return

        if path == "/api/data":
            code, health_body, health_ms = _http_json(f"{API_URL}/health")
            data_source, trajectories = _trajectories()
            self._send_json(
                HTTPStatus.OK,
                {
                    "baseline": _load_json(ARTIFACTS_DIR / "baseline_metrics.json"),
                    "seq": _load_json(ARTIFACTS_DIR / "seq_metrics.json"),
                    "meta": _load_json(ARTIFACTS_DIR / "model_meta.json"),
                    "bench": _load_json(ARTIFACTS_DIR / "benchmark.json"),
                    "api_health": {
                        "status": code,
                        "latency_ms": round(health_ms, 2),
                        "body": health_body,
                    },
                    "data_source": data_source,
                    "mlflow_url": MLFLOW_URL,
                    "trajectories": trajectories,
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/api/predict":
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"detail": "invalid json"})
            return
        code, body, ms = _http_json(f"{API_URL}/predict", payload)
        self._send_json(HTTPStatus.OK, {"status": code, "latency_ms": round(ms, 2), "body": body})


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"EV Battery MLOps Dashboard listening on http://0.0.0.0:{PORT}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
