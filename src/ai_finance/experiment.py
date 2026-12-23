"""One price panel, one split and one forecast grid for all five models."""

from __future__ import annotations

import hashlib
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch

from .config import data_dir, load_config
from .data import load_universe, pivot_close
from .labels import build_dataset, split_by_time
from .models import MODELS, feature_columns, predict_scores
from .sequence_models import SequenceRegressor


def load_panel():
    cfg = load_config()["data"]
    frame = pd.read_parquet(data_dir("processed") / "prices_tidy.parquet")
    frame = frame[frame["date"].between(cfg["start"], cfg["end"], inclusive="left")]
    close = pivot_close(frame).sort_index(axis=1)
    volume = frame.pivot(index="date", columns="ticker", values="volume").reindex_like(close)
    if list(close.columns) != sorted(load_universe()):
        raise ValueError("Incomplete price universe. Check the download log.")
    for name, panel in (("close", close), ("volume", volume)):
        invalid = panel <= 0 if name == "close" else panel < 0
        if panel.empty or not np.isfinite(panel.to_numpy()).all() or invalid.any().any():
            raise ValueError(f"Missing or invalid {name} in the price panel")
    return close, volume


def with_history(dataset, part, length):
    """Attach prior features to warm up windows, never prior labels."""
    if length <= 1:
        return part
    earlier = dataset[dataset.date < part.date.min()].sort_values("date")
    context = earlier.groupby("ticker").tail(length - 1)
    context = context.assign(fwd_ret=np.nan, label=np.nan, label_end=pd.NaT)
    return pd.concat([context, part], ignore_index=True)


def fit_models(close, volume, *, quick=False):
    cfg = load_config()["models"]
    torch.set_num_threads(3)
    dataset = build_dataset(close, volume)
    train, valid, test = split_by_time(dataset)
    if not quick:
        dataset.to_parquet(data_dir("processed") / "dataset.parquet", index=False)
    if any(part.empty for part in (train, valid, test)):
        raise ValueError("Training, validation and test periods must all be present")
    cols = feature_columns(dataset)
    scores = {}
    weights = {}
    info = {}
    for name, fit in MODELS.items():
        if quick and name == "mlp":
            continue
        print(f"Fitting {name}", flush=True)
        model, features = fit(train)
        scores[name] = predict_scores(model, features, test)
        if name == "mlp":
            info[name] = {"epochs_run": int(model[-1].n_iter_),
                          "max_epochs": int(cfg["mlp_epochs"])}
        if name == "linear":
            weights = dict(zip(features, model[-1].coef_.tolist()))
    length = int(cfg["seq_len"])
    validation = with_history(dataset, valid, length)
    inputs = with_history(dataset, test, length)[["date", "ticker", *cols]]
    for name in ("lstm", "gru"):
        print(f"Fitting {name}", flush=True)
        model = SequenceRegressor(cell=name)
        if quick:
            model.epochs = 1
        model.fit(train, valid_df=validation)
        pred = model.predict_frame(inputs)
        scores[name] = pred[pred.date >= test.date.min()]
        info[name] = model.train_info_
        print(name, info[name], flush=True)

    grid = pd.MultiIndex.from_product(
        [close.index[close.index >= test.date.min()], close.columns], names=["date", "ticker"]
    )
    panel = pd.DataFrame(index=grid)
    for name, pred in scores.items():
        series = pred.set_index(["date", "ticker"])["score"].sort_index()
        if not series.index.equals(grid) or not np.isfinite(series).all():
            raise ValueError(f"{name} does not cover the complete test grid")
        panel[name] = series
    checksum = hashlib.sha256()
    for data in (close, volume):
        checksum.update(pd.util.hash_pandas_object(data, index=True).values.tobytes())
    details = {
        "price_volume_sha256": checksum.hexdigest(),
        "tickers": len(close.columns),
        "first_close": str(close.index.min().date()),
        "last_close": str(close.index.max().date()),
        "features": cols,
        "seed": cfg["seed"],
        "versions": {p: version(p) for p in ("pandas", "numpy", "scikit-learn", "torch", "pyarrow")},
        "train_complete_rows": len(train.dropna(subset=cols + ["fwd_ret"])),
        "linear_weights": weights,
        "training": info,
        "split": {
            name: {"first_signal": str(part.date.min().date()),
                   "last_signal": str(part.date.max().date()), "rows": len(part),
                   "last_label": str(part.label_end.max().date()) if name != "test" else None}
            for name, part in zip(("train", "valid", "test"), (train, valid, test))
        },
    }
    return panel.reset_index(), details
