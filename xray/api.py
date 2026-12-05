from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel

from .images import InvalidImage, MAX_FILE_BYTES, decode_image, image_array
from .spec import DEFAULT_MODEL, LABELS, MODEL_NAMES, PROJECT_ROOT

logger = logging.getLogger(__name__)
Label = Literal["non_covid", "covid"]


@dataclass
class LoadedModel:
    input_size: int
    network: Any

    @classmethod
    def load(cls, directory: Path, model_id: str) -> "LoadedModel":
        from tensorflow import keras

        metadata = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        size = metadata["input_size"]
        if (
            metadata.get("schema_version") != 1
            or metadata.get("architecture") != model_id
            or metadata.get("labels") != list(LABELS)
            or type(size) is not int
            or not 96 <= size <= 512
        ):
            raise ValueError("Invalid model metadata.")

        network = keras.models.load_model(directory / "model.keras", compile=False)
        if network.input_shape != (None, size, size, 3) or network.output_shape != (None, 2):
            raise ValueError("Checkpoint dimensions disagree with its metadata.")
        return cls(size, network)


class ModelInfo(BaseModel):
    id: str
    name: str
    ready: bool
    input_size: int | None = None


class Prediction(BaseModel):
    model_id: str
    label: Label
    scores: dict[Label, float]
    input_size: int
    processing_ms: float


def create_app(
    artifacts: Path | None = None, frontend: Path | None = None
) -> FastAPI:
    artifacts = artifacts or Path(os.environ.get("XRAY_ARTIFACTS", PROJECT_ROOT / "artifacts"))
    frontend = frontend or PROJECT_ROOT / "frontend" / "dist"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        models = {}
        for model_id in MODEL_NAMES:
            directory = artifacts / model_id
            if not directory.is_dir():
                continue
            try:
                models[model_id] = LoadedModel.load(directory, model_id)
            except Exception:
                logger.exception("Unable to load the %s checkpoint", model_id)
        app.state.models = models
        yield

    app = FastAPI(
        title="Radiograph Lab API",
        description="Chest radiograph classification for education and research.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/api/health")
    def health(request: Request) -> dict[str, str | int]:
        return {"status": "ok", "ready_models": len(request.app.state.models)}

    @app.get("/api/models", response_model=list[ModelInfo])
    def models(request: Request) -> list[ModelInfo]:
        loaded = request.app.state.models
        return [
            ModelInfo(
                id=model_id,
                name=name,
                ready=model_id in loaded,
                input_size=loaded[model_id].input_size if model_id in loaded else None,
            )
            for model_id, name in MODEL_NAMES.items()
        ]

    @app.post("/api/predict", response_model=Prediction)
    def predict(
        request: Request,
        file: Annotated[UploadFile, File(description="A PNG or JPEG chest radiograph")],
        model_id: Annotated[str, Form()] = DEFAULT_MODEL,
    ) -> Prediction:
        if model_id not in MODEL_NAMES:
            raise HTTPException(422, "Choose a known model.")
        if file.size is not None and file.size > MAX_FILE_BYTES:
            raise HTTPException(413, "The file exceeds 10 MB.")

        started = perf_counter()
        raw = file.file.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise HTTPException(413, "The file exceeds 10 MB.")
        try:
            image = decode_image(raw)
        except InvalidImage as exc:
            raise HTTPException(422, str(exc)) from exc

        model = request.app.state.models.get(model_id)
        if model is None:
            raise HTTPException(503, "This model needs a trained checkpoint before it can run.")

        pixels = image_array(image, model.input_size)
        scores = np.asarray(model.network(pixels[None, ...], training=False))[0]
        if not np.isfinite(scores).all() or not np.isclose(scores.sum(), 1):
            raise HTTPException(500, "The model returned invalid class scores.")

        return Prediction(
            model_id=model_id,
            label=LABELS[int(np.argmax(scores))],
            scores=dict(zip(LABELS, map(float, scores))),
            input_size=model.input_size,
            processing_ms=round((perf_counter() - started) * 1000, 2),
        )

    if (frontend / "index.html").is_file():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")

    return app


app = create_app()
