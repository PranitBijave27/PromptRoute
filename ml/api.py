"""Local inference service. Load the encoder once per worker."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from .classifier import Classifier
from .selection.router import LocalRouter


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=4000)


@asynccontextmanager
async def lifespan(app):
    app.state.classifier = Classifier()
    app.state.router = LocalRouter(app.state.classifier.encoder)
    yield


app = FastAPI(title="PromptRoute classifier", lifespan=lifespan)


@app.post("/classify")
def classify(body: Prompt):
    return app.state.classifier.predict(body.prompt)


@app.post("/select")
def select(body: Prompt):
    return app.state.router.select(body.prompt)
