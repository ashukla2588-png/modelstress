"""Read-only REST API over a local snapshot of ModelStress artifacts."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
from collections import Counter
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Annotated, Literal, TypeVar, Generic

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict
from sqlalchemy import JSON, ForeignKey, create_engine, delete, func, inspect, select
from sqlalchemy.engine import URL
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import QueuePool

from modelstress.measurements import FEATURE_COLUMNS, OBSERVED, histogram

Category = Literal["object_counting", "spatial_reasoning", "chart_interpretation",
                   "text_recognition", "pattern_recognition"]
Transformation = Literal["clean", "blur", "noise", "brightness", "resolution", "jpeg"]
Status = Literal["correct", "incorrect", "abstention", "empty_response", "api_error",
                 "rate_limited", "pending"]
Severity = Annotated[int, Query(ge=0, le=4)]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]
ROOT = Path.cwd()
RUNS = {
    "mock": ("pilot.json", "mock", None),
    "mock-cached": ("pilot.json", "mock", None),
    "openrouter": ("pilot.json", "openrouter", 512),
    "openrouter-gemma-4-31b": ("pilot.json", "openrouter", 512),
    "openrouter-muse-ember-1.1": ("pilot.json", "openrouter", 512),
    "openrouter-nemotron-nano-omni": ("pilot.json", "openrouter", 512),
    "openrouter-nemotron-nano-omni-2048": ("pilot.json", "openrouter", 2048),
    "blur-phase6-results": ("blur-phase6-plan.json", "openrouter", 2048),
}
CONTROLLED = ("openrouter-nemotron-nano-omni", "openrouter-nemotron-nano-omni-2048",
              "blur-phase6-results")
MODEL_ID = re.compile(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.:-]+")


class Base(DeclarativeBase):
    pass


class ImageRecord:
    """Shared storage fields for public and locked image tables."""
    id: Mapped[str] = mapped_column(primary_key=True)
    original_id: Mapped[str]
    category: Mapped[str] = mapped_column(index=True)
    transformation: Mapped[str]
    severity: Mapped[int]
    question: Mapped[str]
    file: Mapped[str]
    measurements: Mapped[dict[str, float] | None] = mapped_column(JSON)


class Image(ImageRecord, Base):
    __tablename__ = "images"


class LockedImage(ImageRecord, Base):
    __tablename__ = "locked_images"


class HoldoutTotals(Base):
    __tablename__ = "holdout_totals"
    id: Mapped[int] = mapped_column(primary_key=True)
    sources: Mapped[int]
    images: Mapped[int]


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(primary_key=True)
    provider: Mapped[str]
    max_output_tokens: Mapped[int | None]
    requested_model: Mapped[str | None]
    settings: Mapped[dict] = mapped_column(JSON)


class Result(Base):
    __tablename__ = "results"
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id"), primary_key=True)
    case_id: Mapped[str] = mapped_column(primary_key=True)
    image_id: Mapped[str] = mapped_column(ForeignKey("images.id"))
    position: Mapped[int]
    status: Mapped[str]
    model: Mapped[str | None]
    completion_tokens: Mapped[int | None]
    reasoning_tokens: Mapped[int | None]
    response_time_seconds: Mapped[float | None]
    cached: Mapped[bool]
    expected_answer: Mapped[str | None]
    answer: Mapped[str | None]
    run_cost_usd: Mapped[float | None]


class Schema(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ImageInfo(Schema):
    id: str
    original_id: str
    category: Category
    transformation: Transformation
    severity: int
    question: str


class EvaluationInfo(Schema):
    experiment_id: str
    case_id: str
    image_id: str
    status: Status
    model: str | None
    completion_tokens: int | None
    reasoning_tokens: int | None
    response_time_seconds: float | None
    cached: bool
    expected_answer: str | None
    answer: str | None
    run_cost_usd: float | None


class ExperimentInfo(Schema):
    id: str
    provider: str
    max_output_tokens: int | None
    requested_model: str | None
    settings: dict
    progress: dict[str, int]
    spending_usd: float | None


class AccuracyInfo(BaseModel):
    severity: int
    planned: int
    completed: int
    pending: int
    rate_limited: int
    api_errors: int
    correct: int
    incorrect: int
    abstentions: int
    empty_responses: int
    accuracy: float | None
    accuracy_lo: float | None
    accuracy_hi: float | None


class MetricInfo(BaseModel):
    count: int
    mean: float | None


class PairedAccuracyInfo(BaseModel):
    severity: int
    pairs: int
    gains: int
    losses: int
    effect_pp: float | None
    ci_low_pp: float | None
    ci_high_pp: float | None
    exact_mcnemar_p: float | None


class TokenBudgetInfo(BaseModel):
    experiment_id: str
    max_output_tokens: int
    by_severity: list[AccuracyInfo]
    usage: dict[str, MetricInfo]


class ReadinessInfo(BaseModel):
    labeled_observations: int
    unique_sources: int
    class_balance: dict[str, int]
    by_category: dict[str, int]
    by_transformation: dict[str, int]
    research_test_locked: bool
    predictor_trained: bool
    source_partitions: dict[str, int]


T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    total: int
    limit: int
    offset: int
    items: list[T]


def artifact_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def identity(row):
    return (row["category"], row["original_id"], row["transformation"], int(row["severity"]))


def image_path(root, relative, *, split="dev"):
    """Resolve an indexed image without crossing its dataset split boundary."""
    relative = Path(relative)
    if (len(relative.parts) != 5 or relative.parts[0] != "data"
            or relative.parts[1] not in {"generated", "transformed"}
            or relative.parts[2] != split or ".." in relative.parts
            or relative.suffix.lower() not in {".png", ".jpg", ".jpeg"}):
        raise ValueError("Invalid image path.")
    parent = root / Path(*relative.parts[:3])
    path = (root / relative).resolve()
    if not path.is_relative_to(parent) or not path.is_file():
        raise ValueError("Image is unavailable.")
    return path


def read_images(root, split, image_model):
    images = {}
    for dataset in ("generated", "transformed"):
        for manifest in sorted((root / "data" / dataset / split).glob("*/annotations.json")):
            category = manifest.parent.name
            for row in json.loads(manifest.read_text(encoding="utf-8")):
                original = dataset == "generated"
                item = {
                    "category": category,
                    "original_id": row["id"] if original else row["original_id"],
                    "transformation": "clean" if original else row["transformation"],
                    "severity": 0 if original else int(row["severity"]),
                    "question": row["question"],
                }
                key = identity(item)
                file = (manifest.parent.relative_to(root) / row["image"]).as_posix()
                image_path(root, file, split=split)
                if key in images:
                    raise ValueError("Duplicate image within dataset split.")
                images[key] = image_model(id=hashlib.sha256(repr(key if split == "dev" else (split, key)).encode()).hexdigest()[:24],
                                    file=file, **item)
    features = root / "data/features"
    if (features / "features.csv").is_file() and (features / "metadata.csv").is_file():
        measurements = {row["image_id"]: row for row in artifact_rows(features / "features.csv")}
        for row in artifact_rows(features / "metadata.csv"):
            if row["split"] == split and identity(row) in images:
                values = measurements[row["image_id"]]
                images[identity(row)].measurements = {name: metric(values, name, float)
                                                       for name in FEATURE_COLUMNS}
    return images


def model_id(value):
    return value if value and MODEL_ID.fullmatch(value) else None


def metric(row, key, convert):
    value = row.get(key)
    if value in (None, ""):
        return None
    number = convert(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("Invalid evaluation metric.")
    return number


def checkpoint_rows(folder, source, name):
    """Read committed checkpoint rows without changing the evaluation database."""
    paths = (folder / (name.removesuffix("-results") + ".sqlite"), folder / "state.sqlite")
    for path in paths:
        if not path.is_file():
            continue
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='results'").fetchone():
                rows = db.execute("SELECT row FROM results WHERE experiment=? ORDER BY position",
                                  (str(source.resolve()),)).fetchall()
                if rows:
                    return [json.loads(row) for (row,) in rows]
    return []


# Benchmark answers are short. Redact common credential markers and long opaque tokens.
SENSITIVE_TEXT = re.compile(
    r"(?:\b(?:sk-[\w-]+|gh[pousr]_[\w-]+|github_pat_[\w-]+|xox[baprs]-[\w-]+|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16})\b|[A-Za-z0-9_+/=-]{24,}|"
    r"-----BEGIN [^-]*PRIVATE KEY-----|"
    r"\bbearer\s+|(?:authorization|api[_ -]?key|password|secret|token)\s*[:=])", re.IGNORECASE,
)


PRIVATE_PATH = re.compile(r"(?:file://|(?:^|[\s(\"'])(?:/[\w.~-]+/|[A-Za-z]:[\\/]|\\\\))")


def safe_answer(value):
    if not isinstance(value, str) or not value.strip():
        return None
    if SENSITIVE_TEXT.search(value) or PRIVATE_PATH.search(value) or len(value) > 300:
        return "[redacted]"
    return value.strip()


def initialize_index(engine):
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("results")}
        for name, kind in (("expected_answer", "TEXT"), ("answer", "TEXT"), ("run_cost_usd", "REAL")):
            if name not in columns:
                connection.exec_driver_sql(f"ALTER TABLE results ADD COLUMN {name} {kind}")


def import_snapshot(engine, root, *, public=False):
    """Atomically replace the local index using only known source artifacts."""
    root = root.resolve()
    images = read_images(root, "dev", Image)
    locked = {} if public else read_images(root, "test", LockedImage)
    if public:
        from modelstress.dataset import RENDERERS, SPLITS
        from modelstress.transform import PARAMETERS

        sources = SPLITS["test"][0] * len(RENDERERS)
        locked_count = sources * (1 + sum(len(levels) for _, levels in PARAMETERS.values()))
    else:
        sources = len({image.original_id for image in locked.values()})
        locked_count = len(locked)
    if not images:
        raise ValueError("Generate the development dataset before importing.")
    folder = root / "data/evaluation"
    config_path = folder / "experiments.json"
    pilot_config = (json.loads(config_path.read_text(encoding="utf-8")).get("fixed_model_comparison", {})
                    if config_path.is_file() else {})
    experiments, evaluations = [], []
    for name, (plan_name, provider, budget) in RUNS.items():
        source = folder / f"{name}.csv"
        checkpoint = [] if public else checkpoint_rows(folder, source, name)
        if not source.is_file() and not checkpoint:
            continue
        source_rows = [row for row in artifact_rows(source) if row["split"] == "dev"] if source.is_file() else []
        recorded = {row["case_id"]: row for row in source_rows}
        if len(recorded) != len(source_rows):
            raise ValueError("Duplicate evaluation case in source CSV.")
        recorded.update({row["case_id"]: row for row in checkpoint if row["split"] == "dev"})
        plan = json.loads((folder / plan_name).read_text(encoding="utf-8"))
        if not recorded.keys() <= {row["case_id"] for row in plan if row["split"] == "dev"}:
            raise ValueError("Result references a development case outside its plan.")
        models = {model_id(row.get("requested_model")) for row in recorded.values()} - {None}
        settings = {}
        if name == "blur-phase6-results":
            config = json.loads((folder / "blur-phase6-config.json").read_text(encoding="utf-8"))
            for field in ("selection_seed", "order_seed", "sources_per_category",
                          "request_delay_seconds", "rate_retries", "max_spend_usd"):
                value = config.get(field)
                if type(value) in (int, float) and math.isfinite(value):
                    settings[field] = value
        elif name in CONTROLLED[:2]:
            settings = {
                field: pilot_config[field] for field in
                ("request_delay_seconds", "rate_retries", "max_requests", "max_spend_usd")
                if type(pilot_config.get(field)) in (int, float) and math.isfinite(pilot_config[field])
            }
        experiments.append(Experiment(id=name, provider=provider, max_output_tokens=budget,
                                      requested_model=next(iter(models)) if len(models) == 1 else None,
                                      settings=settings))
        for position, case in enumerate(plan):
            if case["split"] != "dev":
                continue
            row = recorded.get(case["case_id"], {})
            status = row.get("status", "pending")
            if status not in OBSERVED | {"api_error", "rate_limited", "pending"}:
                raise ValueError("Invalid result status.")
            if row and identity(row) != identity(case):
                raise ValueError("Evaluation differs from the prepared plan.")
            if identity(case) not in images:
                raise ValueError("Planned development image is missing from the dataset.")
            evaluations.append(Result(
                experiment_id=name, case_id=case["case_id"], image_id=images[identity(case)].id,
                position=position, status=status, model=model_id(row.get("model")),
                completion_tokens=metric(row, "completion_tokens", int),
                reasoning_tokens=metric(row, "reasoning_tokens", int),
                response_time_seconds=metric(row, "response_time_seconds", float),
                cached=str(row.get("cached", "")).lower() == "true",
                expected_answer=safe_answer(case.get("expected_answer")),
                answer=safe_answer(row.get("answer")),
                run_cost_usd=metric(row, "run_cost_usd", float),
            ))
    initialize_index(engine)
    with Session(engine) as session, session.begin():
        for table in (Result, Experiment, Image, LockedImage, HoldoutTotals):
            session.execute(delete(table))
        session.add_all(images.values())
        session.add_all(locked.values())
        session.add(HoldoutTotals(id=1, sources=sources, images=locked_count))
        session.flush()
        session.add_all(experiments)
        session.flush()
        session.add_all(evaluations)
    counts = {"images": len(images) + len(locked), "development_images": len(images),
              "locked_images": len(locked), "experiments": len(experiments),
              "evaluations": len(evaluations)}
    if public:
        counts["locked_image_count"] = locked_count
    return counts


def database(path, *, read_only=False):
    if read_only:
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        return create_engine("sqlite://", poolclass=QueuePool, creator=lambda: sqlite3.connect(
            uri, uri=True, check_same_thread=False,
        ))
    path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(URL.create("sqlite", database=str(path)),
                         connect_args={"check_same_thread": False})


def outcome_summary(rows):
    counts = Counter(row.status for row in rows)
    completed = sum(counts[status] for status in OBSERVED)
    return {"planned": len(rows), "completed": completed, "pending": counts["pending"],
            "rate_limited": counts["rate_limited"], "api_errors": counts["api_error"],
            "correct": counts["correct"], "incorrect": counts["incorrect"],
            "abstentions": counts["abstention"], "empty_responses": counts["empty_response"],
            "accuracy": counts["correct"] / completed if completed else None}


def accuracy_summary(db, experiment_id, category, transformation):
    query = (select(Result, Image.severity).join(Image, Result.image_id == Image.id)
             .where(Result.experiment_id == experiment_id,
                    Image.transformation.in_(("clean", transformation))))
    if category is not None:
        query = query.where(Image.category == category)
    groups = {level: [] for level in range(5)}
    for row, level in db.execute(query):
        groups[level].append(row)
    from modelstress.analysis import bootstrap_mean

    summaries = []
    for level, rows in groups.items():
        low, high = bootstrap_mean([row.status == "correct" for row in rows if row.status in OBSERVED])
        summaries.append({"severity": level, **outcome_summary(rows),
                          "accuracy_lo": low if math.isfinite(low) else None,
                          "accuracy_hi": high if math.isfinite(high) else None})
    return summaries


def paired_budgets_summary(db):
    import pandas as pd

    from modelstress.analysis import paired_accuracy

    query = (select(Result.experiment_id, Image.original_id, Image.severity, Result.status)
             .join(Image, Result.image_id == Image.id)
             .where(Result.experiment_id.in_(CONTROLLED[:2]), Result.status.in_(OBSERVED)))
    frame = pd.DataFrame(db.execute(query).all(),
                         columns=["experiment_id", "original_id", "severity", "status"])
    frame["correct"] = frame["status"].eq("correct").astype(float)
    comparisons = []
    for level in sorted(frame["severity"].unique()):
        condition = frame[frame["severity"].eq(level)]
        before, after = [condition[condition["experiment_id"].eq(name)] for name in CONTROLLED[:2]]
        comparison = paired_accuracy(before, after)
        comparisons.append({"severity": int(level), **{
            key: None if pd.isna(value) else value for key, value in comparison.items()
        }})
    return comparisons


def readiness_summary(db):
    query = (select(Result, Image).join(Image, Result.image_id == Image.id)
             .where(Result.experiment_id.in_(CONTROLLED), Result.status.in_(OBSERVED),
                    Result.cached.is_(False)))
    rows = list(db.execute(query))
    import pandas as pd

    from modelstress.features import assign_splits

    sources = list(db.execute(select(Image.original_id, Image.category).distinct()))
    development = pd.DataFrame(sources, columns=["original_id", "category"]).assign(split="dev")
    partitions = Counter(assign_splits(development).values())
    totals = db.get(HoldoutTotals, 1)
    partitions["research_test_locked"] = (
        totals.sources if totals else db.scalar(select(func.count(func.distinct(LockedImage.original_id))))
    )
    # Locked research outcomes are outside this index.
    return {"labeled_observations": len(rows),
            "unique_sources": len({image.original_id for _, image in rows}),
            "class_balance": dict(Counter("correct" if result.status == "correct" else "not_correct"
                                          for result, _ in rows)),
            "by_category": dict(Counter(image.category for _, image in rows)),
            "by_transformation": dict(Counter(image.transformation for _, image in rows)),
            "research_test_locked": True, "predictor_trained": False,
            "source_partitions": dict(partitions)}


def create_app(root=ROOT, db_path=None, *, public=False):
    root = root.resolve()
    path = db_path or root / "data/backend/index.sqlite"
    summaries = path.with_suffix(".analytics.json")
    snapshot = json.loads(summaries.read_text()) if public and summaries.is_file() else None

    @asynccontextmanager
    async def lifespan(app):
        engine = database(path, read_only=public)
        try:
            if public:
                with Session(engine) as db:
                    if db.get(HoldoutTotals, 1) is None or db.scalar(
                        select(func.count()).select_from(LockedImage)
                    ):
                        raise RuntimeError("A public index with aggregate-only holdout data is required.")
                    if not db.scalar(select(func.count()).select_from(Image)):
                        raise RuntimeError("The public index has no development images.")
            else:
                initialize_index(engine)
            app.state.engine = engine
            yield
        finally:
            engine.dispose()

    docs = {} if not public else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="ModelStress Research API", lifespan=lifespan, **docs)

    def session():
        with Session(app.state.engine) as db:
            yield db

    def require(db, table, key):
        row = db.get(table, key)
        if row is None:
            raise HTTPException(404, "Resource not found.")
        return row

    def page(db, query, limit, offset, schema):
        count = db.scalar(select(func.count()).select_from(query.order_by(None).subquery()))
        return {"total": count, "limit": limit, "offset": offset,
                "items": [schema.model_validate(row) for row in db.scalars(query.limit(limit).offset(offset))]}

    @app.get("/healthz", include_in_schema=False)
    def health(db: Session = Depends(session)):
        if not db.scalar(select(Image.id).limit(1)):
            raise HTTPException(503, "Research index unavailable.")
        return {"status": "ok"}

    @app.get("/dataset/coverage")
    def coverage(db: Session = Depends(session)):
        development = db.scalar(select(func.count()).select_from(Image))
        totals = db.get(HoldoutTotals, 1)
        locked = totals.images if totals else db.scalar(select(func.count()).select_from(LockedImage))
        return {"total": development + locked, "development": development, "research_test_locked": locked}

    @app.get("/dataset", response_model=Page[ImageInfo])
    def dataset(category: Category | None = None, transformation: Transformation | None = None,
                split: Literal["dev"] = "dev", original_id: str | None = None,
                severity: Severity | None = None,
                limit: Limit = 25, offset: Offset = 0, db: Session = Depends(session)):
        query = select(Image).order_by(Image.original_id, Image.transformation, Image.severity)
        for column, value in ((Image.category, category), (Image.transformation, transformation),
                              (Image.severity, severity), (Image.original_id, original_id)):
            if value is not None:
                query = query.where(column == value)
        return page(db, query, limit, offset, ImageInfo)

    @app.get("/dataset/{image_id}/image", response_class=Response, responses={200: {"content": {
        "image/png": {}, "image/jpeg": {},
    }}})
    def image(image_id: str, db: Session = Depends(session)):
        row = require(db, Image, image_id)
        try:
            path = image_path(root, row.file)
            data = path.read_bytes()
        except (ValueError, OSError):
            raise HTTPException(404, "Image unavailable.") from None
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return Response(data, media_type=mime, headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/dataset/{image_id}/features", response_model=dict[str, float])
    def features(image_id: str, db: Session = Depends(session)):
        item = require(db, Image, image_id)
        if item.measurements is None:
            raise HTTPException(404, "Image features have not been imported.")
        return item.measurements

    def results_for(db, experiment_id):
        return list(db.scalars(select(Result).where(Result.experiment_id == experiment_id)))

    def experiment_info(db, item):
        rows = results_for(db, item.id)
        progress = outcome_summary(rows)
        spending = [row.run_cost_usd for row in rows if row.run_cost_usd is not None]
        return ExperimentInfo(
            id=item.id, provider=item.provider, max_output_tokens=item.max_output_tokens,
            requested_model=item.requested_model, settings=item.settings,
            progress={key: value for key, value in progress.items() if key != "accuracy"},
            spending_usd=sum(spending) if spending else None,
        )

    @app.get("/experiments", response_model=Page[ExperimentInfo])
    def experiments(provider: Literal["openrouter", "mock"] | None = None,
                    model: str | None = None, budget: Annotated[int, Query(gt=0)] | None = None,
                    limit: Limit = 25, offset: Offset = 0, db: Session = Depends(session)):
        query = select(Experiment).order_by(Experiment.id)
        if provider is not None:
            query = query.where(Experiment.provider == provider)
        if model is not None:
            query = query.where((Experiment.requested_model == model) | Experiment.id.in_(
                select(Result.experiment_id).where(Result.model == model)
            ))
        if budget is not None:
            query = query.where(Experiment.max_output_tokens == budget)
        count = db.scalar(select(func.count()).select_from(query.order_by(None).subquery()))
        return {"total": count, "offset": offset, "limit": limit,
                "items": [experiment_info(db, row) for row in db.scalars(query.limit(limit).offset(offset))]}

    @app.get("/experiments/{experiment_id}", response_model=ExperimentInfo)
    def experiment(experiment_id: str, db: Session = Depends(session)):
        return experiment_info(db, require(db, Experiment, experiment_id))

    @app.get("/dataset/{image_id}/outcomes", response_model=Page[EvaluationInfo])
    def image_outcomes(image_id: str, limit: Limit = 25, offset: Offset = 0,
                       db: Session = Depends(session)):
        require(db, Image, image_id)
        query = (select(Result).join(Experiment)
                 .where(Result.image_id == image_id, Experiment.provider != "mock",
                        Result.status != "pending")
                 .order_by(Result.experiment_id))
        return page(db, query, limit, offset, EvaluationInfo)

    @app.get("/experiments/{experiment_id}/results", response_model=Page[EvaluationInfo])
    def results(experiment_id: str, status: Status | None = None, category: Category | None = None,
                model: str | None = None,
                severity: Severity | None = None, transformation: Transformation | None = None,
                limit: Limit = 25, offset: Offset = 0, db: Session = Depends(session)):
        experiment = require(db, Experiment, experiment_id)
        query = (select(Result).join(Image, Result.image_id == Image.id)
                 .where(Result.experiment_id == experiment_id).order_by(Result.position))
        if model is not None:
            condition = Result.model == model
            if experiment.requested_model == model:
                condition |= Result.model.is_(None)
            query = query.where(condition)
        for column, value in ((Result.status, status), (Image.category, category),
                              (Image.severity, severity), (Image.transformation, transformation)):
            if value is not None:
                query = query.where(column == value)
        return page(db, query, limit, offset, EvaluationInfo)

    @app.get("/experiments/{experiment_id}/accuracy", response_model=list[AccuracyInfo])
    def accuracy(experiment_id: str, category: Category | None = None,
                 transformation: Transformation = "blur", db: Session = Depends(session)):
        require(db, Experiment, experiment_id)
        if snapshot is not None:
            return snapshot["accuracy"][experiment_id][category or "all"][transformation]
        return accuracy_summary(db, experiment_id, category, transformation)

    @app.get("/experiments/{experiment_id}/usage", response_model=dict[str, MetricInfo])
    def usage(experiment_id: str, severity: Severity | None = None, db: Session = Depends(session)):
        require(db, Experiment, experiment_id)
        query = (select(Result).join(Image, Result.image_id == Image.id)
                 .where(Result.experiment_id == experiment_id, Result.status.in_(OBSERVED)))
        if severity is not None:
            query = query.where(Image.severity == severity)
        rows = list(db.scalars(query))
        result = {}
        for field in ("completion_tokens", "reasoning_tokens", "response_time_seconds"):
            values = [value for row in rows if (value := getattr(row, field)) is not None]
            result[field] = {"count": len(values), "mean": sum(values) / len(values) if values else None}
        return result

    @app.get("/analysis/models", response_model=list[str])
    def model_inventory(db: Session = Depends(session)):
        requested = select(Experiment.requested_model).where(Experiment.requested_model.is_not(None))
        reported = select(Result.model).where(Result.model.is_not(None))
        return sorted(db.scalars(requested.union(reported)))

    @app.get("/analysis/token-budgets", response_model=list[TokenBudgetInfo])
    def token_budgets(db: Session = Depends(session)):
        return [
            {"experiment_id": item.id, "max_output_tokens": item.max_output_tokens,
             "by_severity": accuracy(item.id, db=db), "usage": usage(item.id, db=db)}
            for name in CONTROLLED[:2] if (item := db.get(Experiment, name)) is not None
        ]

    @app.get("/analysis/token-budgets/paired", response_model=list[PairedAccuracyInfo])
    def paired_budgets(db: Session = Depends(session)):
        if snapshot is not None:
            return snapshot["paired_budgets"]
        return paired_budgets_summary(db)

    @app.get("/analysis/training-readiness", response_model=ReadinessInfo)
    def readiness(db: Session = Depends(session)):
        if snapshot is not None:
            return snapshot["readiness"]
        return readiness_summary(db)

    @app.get("/analysis/features/{feature}")
    def feature_distribution(feature: str, category: Category | None = None,
                             transformation: Transformation | None = None,
                             severity: Severity | None = None, db: Session = Depends(session)):
        if feature not in FEATURE_COLUMNS:
            raise HTTPException(404, "Unknown image feature.")
        query = select(Image.measurements)
        for column, value in ((Image.category, category), (Image.transformation, transformation),
                              (Image.severity, severity)):
            if value is not None:
                query = query.where(column == value)
        values = [item[feature] for item in db.scalars(query)
                  if item is not None and item.get(feature) is not None]
        return histogram(values)

    return app


app = create_app(public=os.environ.get("MODELSTRESS_PUBLIC") == "1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["import"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    engine = database(args.root / "data/backend/index.sqlite")
    try:
        print(json.dumps(import_snapshot(engine, args.root)))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
