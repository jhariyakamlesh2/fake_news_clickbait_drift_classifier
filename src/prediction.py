"""
src/prediction.py
Batch prediction with the saved models. Models are loaded ONCE and cached.

    predictor = load_predictor("fake")
    predictor.predict(["Some headline", "Another one"])

Status values: the positive label (Fake / Clickbait), the negative label
(Real / Non-Clickbait), "Uncertain" (confidence below the threshold) or
"Invalid" (empty / missing headline: nothing to analyse).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.logger import get_logger
from src.model_training import ModelNotFoundError, get_task, load_model_artifacts
from src.preprocessing import preserve_original

logger = get_logger(__name__)

STATUS_UNCERTAIN = "Uncertain"
STATUS_INVALID = "Invalid"
CHUNK_SIZE = 10_000


def status_from_scores(scores, positive_label, negative_label,
                       threshold=config.UNCERTAIN_THRESHOLD) -> np.ndarray:
    """P(positive) -> status text. confidence = max(p, 1-p)."""
    p = np.asarray(scores, dtype=float)
    confident = np.maximum(p, 1.0 - p) >= threshold
    return np.where(~confident, STATUS_UNCERTAIN,
                    np.where(p >= 0.5, positive_label, negative_label))


@dataclass
class Predictor:
    task: str
    pipeline: object
    metadata: dict
    positive_label: str
    negative_label: str
    threshold: float

    def predict(self, headlines, threshold=None) -> pd.DataFrame:
        """One row per input headline, in the same order.

        Columns: headline, probability (of the positive class), confidence,
        status. Empty / missing headlines get status 'Invalid' and no score.
        """
        thr = self.threshold if threshold is None else threshold
        if isinstance(headlines, (str, bytes)) or headlines is None:
            headlines = [headlines]
        items = list(headlines)
        shown = [preserve_original(h) for h in items]
        valid = np.array([bool(s) for s in shown])

        prob = np.full(len(items), np.nan)
        if valid.any():
            texts = [h for h, ok in zip(items, valid) if ok]
            parts = []
            for i in range(0, len(texts), CHUNK_SIZE):
                chunk = pd.DataFrame({"headline": texts[i:i + CHUNK_SIZE]})
                parts.append(np.asarray(self.pipeline.predict_proba(chunk))[:, 1])
            prob[valid] = np.concatenate(parts)

        status = np.full(len(items), STATUS_INVALID, dtype=object)
        if valid.any():
            status[valid] = status_from_scores(prob[valid], self.positive_label,
                                               self.negative_label, thr)
        confidence = np.where(valid, np.maximum(prob, 1 - prob), np.nan)
        return pd.DataFrame({"headline": shown, "probability": prob,
                             "confidence": confidence, "status": status})


_CACHE = {}


def load_predictor(task: str, model_dir=None) -> Predictor:
    """Load (and cache) the saved model of a task.

    The cache key includes the model file's modification time, so a newly
    trained model is picked up automatically, while repeated calls do not
    reload the model.
    """
    spec = get_task(task)
    model_dir = Path(model_dir or spec["model_dir"])
    pipe_file = model_dir / "pipeline.joblib"
    if not pipe_file.is_file():
        raise ModelNotFoundError(
            f"No trained {task} model in {model_dir}. Run: python -m src.model_training")
    key = (task, str(model_dir.resolve()), pipe_file.stat().st_mtime_ns)
    if key not in _CACHE:
        pipeline, meta = load_model_artifacts(model_dir)
        lm = meta["label_mapping"]
        _CACHE.clear() if len(_CACHE) > 8 else None
        _CACHE[key] = Predictor(
            task=task, pipeline=pipeline, metadata=meta,
            positive_label=lm["positive_label"], negative_label=lm["negative_label"],
            threshold=float(meta.get("uncertain_threshold", config.UNCERTAIN_THRESHOLD)))
        logger.info("Loaded %s model '%s' (cache size %d)", task, meta.get("model_name"), len(_CACHE))
    return _CACHE[key]


def clear_predictor_cache() -> None:
    _CACHE.clear()