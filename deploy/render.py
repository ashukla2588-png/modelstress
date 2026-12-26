"""Supervise the read-only dashboard and its loopback API in one container."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def gateway_config(template, port):
    if not port.isascii() or not port.isdecimal() or not 1024 <= int(port) <= 65535:
        raise ValueError("PORT must be an unprivileged TCP port.")
    api_port = 8001 if int(port) == 8000 else 8000
    config = template.replace("listen 8080;", f"listen 0.0.0.0:{int(port)};")
    config = config.replace("http://backend:8000/", f"http://127.0.0.1:{api_port}/")
    config = config.replace("include mime.types;", "include /etc/nginx/mime.types;")
    if f"listen 0.0.0.0:{int(port)};" not in config or f"127.0.0.1:{api_port}/" not in config:
        raise ValueError("Unexpected gateway template.")
    return config, api_port


def stop(process, sig, timeout):
    if process.poll() is None:
        process.send_signal(sig)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def main():
    stopping = False

    def shutdown(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    template = Path("/etc/nginx/nginx.conf").read_text()
    config, api_port = gateway_config(template, os.getenv("PORT", "10000"))
    path = Path("/tmp/modelstress-nginx.conf")
    path.write_text(config)
    if not Path("data/backend/index.analytics.json").is_file():
        raise RuntimeError("Missing public analytics snapshot.")
    os.environ["MODELSTRESS_PUBLIC"] = "1"
    api = subprocess.Popen([
        sys.executable, "-m", "uvicorn", "modelstress.backend:app",
        "--host", "127.0.0.1", "--port", str(api_port), "--workers", "1",
        "--no-proxy-headers", "--no-server-header", "--timeout-graceful-shutdown", "8",
    ])
    try:
        gateway = subprocess.Popen(["nginx", "-e", "stderr", "-c", str(path), "-g", "daemon off;"])
        try:
            while not stopping and api.poll() is None and gateway.poll() is None:
                time.sleep(0.2)
            return 0 if stopping else 1
        finally:
            stop(gateway, signal.SIGQUIT, 12)
    finally:
        stop(api, signal.SIGTERM, 10)


if __name__ == "__main__":
    sys.exit(main())
