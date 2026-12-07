"""Start the four local Windows services, reusing healthy instances."""

import json
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]

MODELS = ("gru", "lstm", "ensemble")
LOCAL = build_opener(ProxyHandler({}))


def read(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with LOCAL.open(request, timeout=8) as response:
        return response.read()


def listening(port):
    with socket.socket() as conn:
        conn.settimeout(0.5)
        return conn.connect_ex(("127.0.0.1", port)) == 0


def start_services(ports, dashboard_port):
    logs = ROOT / "tmp/startup-logs"
    logs.mkdir(parents=True, exist_ok=True)
    targets = {}
    for name, port in [*zip(MODELS, ports, strict=True), ("dashboard", dashboard_port)]:
        url = f"http://127.0.0.1:{port}"
        process = None
        log = logs / f"{name}-{port}.log"
        if not listening(port):
            env = os.environ.copy()
            if name == "dashboard":
                env.update(
                    PYTHONPATH=str(ROOT / "src"), SEWS_ROSTER_DIR=str(ROOT / "artifacts/monitoring")
                )
                for variable, api_port in zip(
                    ("SEWS_API_URL", "SEWS_LSTM_API_URL", "SEWS_ENSEMBLE_API_URL"),
                    ports,
                    strict=True,
                ):
                    env[variable] = f"http://127.0.0.1:{api_port}"
                args = [
                    "streamlit",
                    "run",
                    "src/icu_sews/dashboard/app.py",
                    "--server.address",
                    "127.0.0.1",
                    "--server.port",
                    str(port),
                    "--server.headless",
                    "true",
                ]
            else:
                folder = "gru_v2_platt_final" if name == "gru" else "ens_v1"
                env.update(
                    PYTHONPATH=str(ROOT / "src"),
                    SEWS_MODEL_TYPE=name,
                    SEWS_MODEL_DIR=str(ROOT / "deploy/models" / folder),
                    SEWS_USE_MOCK_MODEL="false",
                    SEWS_PREPROCESS_DIR=str(ROOT / "deploy/preprocess"),
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                )
                args = [
                    "uvicorn",
                    "--app-dir",
                    "scripts",
                    "serve_monitoring_gru:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ]
            with log.open("ab") as output:
                process = subprocess.Popen(
                    [sys.executable, "-m", *args],
                    cwd=ROOT,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        targets[name] = (url, process, log)
    for name, (url, process, log) in targets.items():
        deadline = time.monotonic() + 120
        while True:
            try:
                if process and process.poll() is not None:
                    raise RuntimeError(f"{name} stopped. See {log}")
                if name == "dashboard":
                    if read(url + "/_stcore/health").strip() != b"ok":
                        raise ValueError("Unexpected dashboard response")
                else:
                    health = json.loads(read(url + "/health"))
                    if (
                        health.get("model_loaded") is not True
                        or health.get("mock_mode") is not False
                    ):
                        raise ValueError("Model is unavailable or in mock mode")
                    paths = json.loads(read(url + "/openapi.json"))["paths"]
                    if not {"/explain", "/predict_batch"} <= paths.keys():
                        raise ValueError("Missing SHAP or batch endpoint; restart the model server")
                    result = json.loads(
                        read(
                            url + "/predict",
                            {
                                "patient_id": "startup-check",
                                "observations": [{"ICULOS": 1, "HR": 80}],
                            },
                        )
                    )
                    prefix = "gru-" if name == "gru" else f"ens-v1-{name}-"
                    if not result["model_version"].startswith(prefix) or result["is_mock"]:
                        raise ValueError("Unexpected model")
                break
            except (ValueError, KeyError) as error:
                raise RuntimeError(f"{name} at {url}: {error}. See {log}") from error
            except (OSError, URLError) as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"{name} at {url}: {error}. See {log}") from error
                time.sleep(1)
        print(f"{name} ready: {url}", flush=True)
    return targets["dashboard"][0]


if __name__ == "__main__":
    try:
        print("Starting ICU SEWS...", flush=True)
        webbrowser.open(start_services((8000, 8001, 8002), 8501))
    except Exception as error:
        print(f"Startup failed: {error}", file=sys.stderr)
        sys.exit(1)
