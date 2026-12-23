"""模型层：线性/逻辑回归基线 + 小型 MLP。

刻意保持简单：
- 基线用 sklearn 的线性模型，本身就能当作"因子加权"的可解释解释器
- MLP 只在同一批标准化特征上做非线性拟合，用来检验"深度学习是否真的带来增量"

分类器按正类概率排序，回归器按预测收益排序。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import load_config

FACTOR_PREFIXES = ("mom_", "rev_", "vol_", "volratio_", "rs_")


def feature_columns(dataset: pd.DataFrame) -> list[str]:
    """从训练表中挑出因子列（按前缀识别，避免误选 fwd_ret/label）。"""
    return [c for c in dataset.columns if c.startswith(FACTOR_PREFIXES)]


def _xy(df: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    clean = df.dropna(subset=cols + ["fwd_ret"])
    return clean[cols].to_numpy(dtype=np.float64), clean


def fit_linear_baseline(train: pd.DataFrame) -> tuple[Pipeline, list[str]]:
    """线性回归基线：直接回归未来收益（排序信号 = 预测值本身）。"""
    cols = feature_columns(train)
    X, clean = _xy(train, cols)
    model = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    model.fit(X, clean["fwd_ret"].to_numpy())
    return model, cols


def fit_logistic(train: pd.DataFrame) -> tuple[Pipeline, list[str]]:
    """逻辑回归基线：预测"未来收益落在最高分位"的二分类概率。"""
    cols = feature_columns(train)
    X, clean = _xy(train.dropna(subset=["label"]), cols)
    y = (clean["label"] == int(load_config()["labels"]["n_classes"]) - 1).astype(int)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    model.fit(X, y.to_numpy())
    return model, cols


def fit_mlp(train: pd.DataFrame) -> tuple[Pipeline, list[str]]:
    """小型 MLP：回归未来收益，检验非线性是否有增量。

    用 sklearn 的 MLPRegressor，避免为了一个实验引入 PyTorch 依赖。
    """
    from sklearn.neural_network import MLPRegressor

    cfg = load_config()["models"]
    cols = feature_columns(train)
    X, clean = _xy(train, cols)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=tuple(cfg["mlp_hidden"]),
                    max_iter=int(cfg["mlp_epochs"]),
                    learning_rate_init=float(cfg["mlp_lr"]),
                    batch_size=int(cfg["mlp_batch"]),
                    random_state=int(cfg["seed"]),
                    early_stopping=True,
                    n_iter_no_change=20,
                ),
            ),
        ]
    )
    model.fit(X, clean["fwd_ret"].to_numpy())
    return model, cols


def predict_scores(model: Pipeline, cols: list[str], df: pd.DataFrame) -> pd.DataFrame:
    """生成预测分数并保留原始索引信息，供回测使用。"""
    out = df.dropna(subset=cols).copy()
    if out.empty:
        return out.assign(score=np.nan)[["date", "ticker", "score"]]
    X = out[cols].to_numpy(dtype=np.float64)
    if hasattr(model, "predict_proba"):
        positive = list(model.classes_).index(1)
        out["score"] = model.predict_proba(X)[:, positive]
    else:
        out["score"] = model.predict(X)
    return out[["date", "ticker", "score"]]


MODELS = {
    "linear": fit_linear_baseline,
    "logistic": fit_logistic,
    "mlp": fit_mlp,
}
