"""Check the staging gateway and optionally load it for measurement."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base, path, method="GET"):
    try:
        response = urlopen(Request(base + path, method=method), timeout=8)
    except HTTPError as error:
        response = error
    with response:
        return response.status, response.headers, response.read()


def check(base):
    status, headers, html = request(base, "/")
    assert status == 200 and b"ModelStress" in html
    for name in ("Content-Security-Policy", "X-Content-Type-Options", "X-Frame-Options",
                 "Referrer-Policy", "Permissions-Policy"):
        assert headers.get(name), f"Missing security header: {name}"
    assert "connect-src 'self'" in headers["Content-Security-Policy"]

    status, _, body = request(base, "/api/healthz")
    assert status == 200 and json.loads(body) == {"status": "ok"}
    status, _, body = request(base, "/api/dataset/coverage")
    assert status == 200 and json.loads(body) == {
        "total": 4200, "development": 1050, "research_test_locked": 3150,
    }
    status, _, body = request(base, "/api/dataset?transformation=clean&limit=1")
    assert status == 200
    item = json.loads(body)["items"][0]
    assert "file" not in item
    image = "/api/dataset/" + item["id"]
    status, headers, body = request(base, image + "/image")
    assert status == 200 and headers["Content-Type"] == "image/png" and body.startswith(b"\x89PNG")
    status, _, body = request(base, image + "/features")
    assert status == 200 and len(json.loads(body)) == 32
    assert request(base, "/api/dataset?split=test")[0] == 422
    locked_key = ("test", ("object_counting", "test_object_counting_001", "clean", 0))
    locked_id = hashlib.sha256(repr(locked_key).encode()).hexdigest()[:24]
    for suffix in ("image", "features", "outcomes"):
        assert request(base, f"/api/dataset/{locked_id}/{suffix}")[0] == 404
    for path in ("/api/docs", "/api/openapi.json", "/api/infer", "/api/.env"):
        assert request(base, path)[0] == 404
    assert request(base, "/api/experiments/blur-phase6-results", "PATCH")[0] in (403, 405)
    assert request(base, "/api/infer", "POST")[0] in (403, 405)
    status, _, body = request(base, "/api/experiments/blur-phase6-results")
    assert status == 200 and json.loads(body)["progress"]["planned"] == 100
    status, _, body = request(base, "/api/analysis/training-readiness")
    assert status == 200 and json.loads(body)["research_test_locked"] is True
    for path in ("analysis/token-budgets", "analysis/token-budgets/paired",
                 "experiments/blur-phase6-results/accuracy?category=object_counting",
                 "analysis/features/laplacian_variance?transformation=blur&severity=4"):
        status, _, body = request(base, "/api/" + path)
        assert status == 200 and json.loads(body)
    print("Staging checks passed.", flush=True)


def load(base, seconds):
    start = time.monotonic()
    paths = ("/", "/api/experiments/blur-phase6-results/accuracy",
             "/api/dataset?limit=12", "/api/analysis/training-readiness")

    def worker(index):
        count = byte_count = 0
        while time.monotonic() < start + seconds:
            status, _, body = request(base, paths[index])
            assert status == 200
            count += 1
            byte_count += len(body)
        return count, byte_count

    with ThreadPoolExecutor(max_workers=len(paths)) as pool:
        totals = list(pool.map(worker, range(len(paths))))
    elapsed = time.monotonic() - start
    requests = sum(count for count, _ in totals)
    print(json.dumps({"requests": requests, "seconds": round(elapsed, 2),
                      "requests_per_second": round(requests / elapsed, 1),
                      "response_body_bytes": sum(size for _, size in totals)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--load-seconds", type=int, choices=range(1, 121))
    options = parser.parse_args()
    check(options.url)
    if options.load_seconds:
        load(options.url, options.load_seconds)
