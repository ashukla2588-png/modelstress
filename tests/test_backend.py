import csv
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sqlalchemy")

from fastapi.testclient import TestClient

from modelstress.backend import create_app, database, import_snapshot
from modelstress.features import FEATURE_COLUMNS


@pytest.fixture
def snapshot(tmp_path):
    cases = []
    for split in ("dev", "test"):
        folder = tmp_path / "data/generated" / split / "object_counting"
        folder.mkdir(parents=True)
        records = []
        for index in range(3):
            original_id = f"{split}_{index}"
            image = f"{original_id}.png"
            (folder / image).write_bytes(b"synthetic image fixture")
            records.append({"id": original_id, "image": image, "question": "How many circles?"})
            cases.append({
                "case_id": original_id, "original_id": original_id, "split": split,
                "category": "object_counting", "severity": 0, "transformation": "clean",
            })
        (folder / "annotations.json").write_text(json.dumps(records))
    folder = tmp_path / "data/evaluation"
    folder.mkdir()
    (folder / "pilot.json").write_text(json.dumps(cases))
    source = folder / "openrouter-nemotron-nano-omni.csv"
    rows = [{**case, "status": status, "reasoning_tokens": "7" if status == "correct" else "",
             "error": "do-not-publish-credential"}
            for case, status in zip([cases[0], cases[1], cases[3]],
                                    ["correct", "rate_limited", "correct"])]
    with source.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    original = source.read_bytes()
    feature_root = tmp_path / "data/features"
    feature_root.mkdir()
    (feature_root / "metadata.csv").write_text(
        "image_id,split,category,original_id,transformation,severity\n"
        "fixture,dev,object_counting,dev_0,clean,0\n"
    )
    (feature_root / "features.csv").write_text(
        "image_id," + ",".join(FEATURE_COLUMNS) + "\nfixture," +
        ",".join("1" for _ in FEATURE_COLUMNS) + "\n"
    )
    path = tmp_path / "index.sqlite"
    engine = database(path)
    assert import_snapshot(engine, tmp_path) == import_snapshot(engine, tmp_path)
    engine.dispose()
    assert source.read_bytes() == original
    with TestClient(create_app(tmp_path, path)) as client:
        yield client, tmp_path


def test_browse_images_and_validate_filters(snapshot):
    client, _ = snapshot
    payload = client.get("/dataset?category=object_counting&limit=1&offset=1").json()
    assert payload["total"] == 3
    item, = payload["items"]
    assert item["original_id"] == "dev_1"
    image = client.get(f'/dataset/{item["id"]}/image')
    assert image.headers["content-type"] == "image/png"
    assert "file" not in item
    first = client.get("/dataset?limit=1").json()["items"][0]
    assert set(client.get(f'/dataset/{first["id"]}/features').json()) == set(FEATURE_COLUMNS)
    assert client.get("/dataset?split=test").status_code == 422
    assert client.get("/dataset?limit=101").status_code == 422
    assert client.get("/dataset?severity=-1").status_code == 422
    assert client.get("/docs").status_code == 200
    assert "/analysis/token-budgets" in client.get("/openapi.json").json()["paths"]


def test_progress_analysis_and_credentials(snapshot):
    client, _ = snapshot
    base = "/experiments/openrouter-nemotron-nano-omni"
    progress = client.get(base).json()["progress"]
    assert (progress["completed"], progress["rate_limited"], progress["pending"]) == (1, 1, 1)
    result = client.get(f"{base}/results?status=rate_limited")
    assert result.json()["total"] == 1
    assert "do-not-publish" not in result.text
    summary = client.get(f"{base}/accuracy").json()
    assert summary[0]["accuracy"] == 1
    assert summary[4]["accuracy"] is None
    assert client.get(f"{base}/usage").json()["reasoning_tokens"] == {"count": 1, "mean": 7}
    assert client.get("/analysis/token-budgets").json()[0]["max_output_tokens"] == 512
    assert client.get("/analysis/training-readiness").json()["labeled_observations"] == 1


def test_image_rejects_symlink_to_locked_or_private_file(snapshot):
    client, root = snapshot
    item = client.get("/dataset").json()["items"][0]
    file = root / "data/generated/dev/object_counting/dev_0.png"
    file.unlink()
    for target in (root / "data/generated/test/object_counting/test_0.png", root / ".env"):
        target.touch()
        file.symlink_to(target)
        assert client.get(f'/dataset/{item["id"]}/image').status_code == 404
        file.unlink()
    assert client.get("/dataset/unknown/image").status_code == 404


def test_index_counts_locked_images_without_exposing_them(snapshot):
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from modelstress.backend import LockedImage

    client, root = snapshot
    assert client.get("/dataset/coverage").json() == {
        "total": 6, "development": 3, "research_test_locked": 3,
    }
    engine = database(root / "index.sqlite")
    with Session(engine) as db:
        locked_id = db.scalar(select(LockedImage.id))
    engine.dispose()
    assert client.get(f"/dataset/{locked_id}/image").status_code == 404
    assert client.get(f"/dataset/{locked_id}/features").status_code == 404


def test_checkpoint_supersedes_export_without_modifying_it(snapshot):
    import sqlite3
    from contextlib import closing

    client, root = snapshot
    folder = root / "data/evaluation"
    source = folder / "openrouter-nemotron-nano-omni.csv"
    before = source.read_bytes()
    with closing(sqlite3.connect(folder / "openrouter-nemotron-nano-omni.sqlite")) as db, db:
        db.execute("CREATE TABLE results (experiment TEXT, position INTEGER, row TEXT)")
        case = json.loads((folder / "pilot.json").read_text())[1]
        db.execute("INSERT INTO results VALUES (?, ?, ?)",
                   (str(source), 1, json.dumps({**case, "status": "correct", "cached": False})))
    engine = database(root / "index.sqlite")
    import_snapshot(engine, root)
    engine.dispose()
    progress = client.get("/experiments/openrouter-nemotron-nano-omni").json()["progress"]
    assert (progress["completed"], progress["pending"], progress["rate_limited"]) == (2, 1, 0)
    assert source.read_bytes() == before


def test_paired_budget_statistics_use_matched_sources(snapshot):
    client, root = snapshot
    folder = root / "data/evaluation"
    source = folder / "openrouter-nemotron-nano-omni.csv"
    high = folder / "openrouter-nemotron-nano-omni-2048.csv"
    high.write_text(source.read_text().replace(",correct,", ",incorrect,"))
    engine = database(root / "index.sqlite")
    import_snapshot(engine, root)
    engine.dispose()
    response = client.get("/analysis/token-budgets/paired")
    assert response.status_code == 200
    result, = response.json()
    assert (result["pairs"], result["losses"], result["effect_pp"]) == (1, 1, -100)
    assert result["ci_low_pp"] is None


def test_dashboard_fields_and_filters(snapshot):
    from modelstress.backend import safe_answer

    client, _ = snapshot
    assert safe_answer("Bearer hidden-credential") == "[redacted]"
    assert safe_answer("See /Users/example/.env") == "[redacted]"
    assert safe_answer(r"See C:\Users\example\.env") == "[redacted]"
    assert safe_answer("The answer is 5.") == "The answer is 5."
    images = client.get("/dataset?original_id=dev_0").json()
    record, = images["items"]
    outcomes = client.get(f'/dataset/{record["id"]}/outcomes').json()
    assert outcomes["total"] == 1
    assert outcomes["items"][0]["status"] == "correct"
    assert client.get("/experiments?budget=512").json()["total"] == 1
    assert client.get("/experiments?budget=0").status_code == 422
    usage = client.get("/analysis/features/laplacian_variance?transformation=clean").json()
    assert usage["count"] == sum(usage["counts"]) == 1
    assert client.get("/analysis/features/unknown").status_code == 404
    assert client.get("/analysis/training-readiness").json()["source_partitions"]["research_test_locked"] == 3


def test_public_snapshot_keeps_aggregate_holdout_and_is_immutable(snapshot):
    from sqlalchemy import func, select, text
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.orm import Session

    from modelstress.backend import LockedImage

    _, root = snapshot
    path = root / "public.sqlite"
    engine = database(path)
    counts = import_snapshot(engine, root, public=True)
    assert counts["development_images"] == 3 and counts["locked_images"] == 0
    engine.dispose()
    read_only = database(path, read_only=True)
    with Session(read_only) as db:
        assert db.scalar(select(func.count()).select_from(LockedImage)) == 0
        with pytest.raises(OperationalError, match="readonly"):
            db.execute(text("DELETE FROM images"))
    read_only.dispose()
    with TestClient(create_app(root, path, public=True)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/dataset/coverage").json() == {
            "total": 3153, "development": 3, "research_test_locked": 3150,
        }
        assert client.get("/analysis/training-readiness").json()["source_partitions"]["research_test_locked"] == 150
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        assert client.post("/infer").status_code == 404
        assert client.patch("/experiments/openrouter-nemotron-nano-omni").status_code == 405


def test_public_index_concurrent_readers(snapshot):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from sqlalchemy import text
    from sqlalchemy.orm import Session

    _, root = snapshot
    engine = database(root / "index.sqlite", read_only=True)
    ready = Barrier(8, timeout=5)

    def read():
        with Session(engine) as db:
            assert db.scalar(text("SELECT count(*) FROM images")) == 3
            ready.wait()
            return db.scalar(text("SELECT count(*) FROM images"))

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            assert list(pool.map(lambda _: read(), range(8))) == [3] * 8
    finally:
        engine.dispose()


def test_frozen_analytics_match_live_endpoints(snapshot, monkeypatch):
    from modelstress import backend
    from modelstress.staging import export_analytics

    _, root = snapshot
    path = root / "public.sqlite"
    engine = database(path)
    try:
        import_snapshot(engine, root, public=True)
        endpoints = [
            "/analysis/token-budgets", "/analysis/token-budgets/paired",
            "/analysis/training-readiness",
            "/experiments/openrouter-nemotron-nano-omni/accuracy?category=object_counting",
            "/experiments/openrouter-nemotron-nano-omni/accuracy?transformation=noise",
        ]
        with TestClient(create_app(root, path, public=True)) as client:
            expected = [client.get(url).json() for url in endpoints]
        export_analytics(engine, path.with_suffix(".analytics.json"))
    finally:
        engine.dispose()

    def unavailable(*args):
        pytest.fail("The serving API attempted to run research calculations.")

    for name in ("accuracy_summary", "paired_budgets_summary", "readiness_summary"):
        monkeypatch.setattr(backend, name, unavailable)
    with TestClient(create_app(root, path, public=True)) as client:
        assert [client.get(url).json() for url in endpoints] == expected
        assert client.get("/experiments/unknown/accuracy").status_code == 404


def test_serving_histogram_matches_numpy():
    import numpy as np

    from modelstress.measurements import histogram

    for values in ([4.0] * 5, list(range(17)), [-0.7, 0, 0.2, 0.5, 1]):
        counts, edges = np.histogram(values, bins=16)
        assert histogram(values) == {"count": len(values), "counts": counts.tolist(),
                                     "edges": edges.tolist()}
