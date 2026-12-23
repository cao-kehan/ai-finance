"""Sequence regression with windows ending at the signal close."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .config import load_config
from .models import feature_columns

DEVICE = torch.device("cpu")


# ---------------------------------------------------------------- 数据处理


def build_sequences(
    df: pd.DataFrame,
    cols: Sequence[str],
    seq_len: int,
    *,
    require_target: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """把长表(df) 转成 (样本数, seq_len, 特征数) 的序列张量。

    对每只股票按日期排序，用滑动窗口构造序列。窗口内最后一天对应标签日。

    返回
    ----
    X: (N, seq_len, F)
    y: (N,)  未来收益
    meta: DataFrame 保留 date/ticker，供回测使用
    """
    if seq_len < 1:
        raise ValueError("seq_len must be positive")
    parts_x, parts_y, meta = [], [], []
    for ticker, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date")
        vals = g[list(cols)].to_numpy(dtype=np.float32)
        dates = g["date"].to_numpy()
        if len(g) < seq_len:
            continue
        target = (g["fwd_ret"].to_numpy(dtype=np.float32) if require_target
                  else np.full(len(g), np.nan, dtype=np.float32))
        # Features through t are known after the close. No future target is required at inference.
        windows = np.lib.stride_tricks.sliding_window_view(vals, seq_len, axis=0).swapaxes(1, 2)
        idx = np.arange(seq_len - 1, len(g))
        keep = np.isfinite(windows).all(axis=(1, 2))
        if require_target:
            keep &= np.isfinite(target[idx])
        if not keep.any():
            continue
        windows = windows[keep]
        idx = idx[keep]

        parts_x.append(windows)
        parts_y.append(target[idx])
        meta.append(pd.DataFrame({"date": dates[idx], "ticker": ticker}))

    if not parts_x:
        raise ValueError("没有足够的序列样本，检查 seq_len 或数据长度")

    X = np.concatenate(parts_x)
    y = np.concatenate(parts_y)
    m = pd.concat(meta, ignore_index=True)
    return X, y, m


class _SequenceModel(nn.Module):
    """通用循环网络骨架。"""

    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float, cell: str):
        super().__init__()
        rnn_cls = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=n_features,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        last = out[:, -1, :]  # 只用最后一个时间步的隐状态
        return self.head(last).squeeze(-1)


class SequenceRegressor:
    """sklearn 风格的包装器，接口与现有模型一致：fit / predict。"""

    def __init__(self, cell: str = "lstm", seq_len: int | None = None, seed: int | None = None):
        cfg = load_config()["models"]
        self.cell = cell
        self.seq_len = seq_len or int(cfg.get("seq_len", 20))
        self.hidden = int(cfg.get("seq_hidden", 32))
        self.layers = int(cfg.get("seq_layers", 1))
        self.dropout = float(cfg.get("seq_dropout", 0.2))
        self.epochs = int(cfg.get("seq_epochs", 30))
        self.lr = float(cfg.get("seq_lr", 1e-3))
        self.batch = int(cfg.get("seq_batch", 512))
        self.patience = int(cfg.get("seq_patience", 5))
        self.seed = seed if seed is not None else int(cfg.get("seed", 42))
        self.cols: list[str] = []
        self.net: _SequenceModel | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    # -- 内部
    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = X.mean(axis=(0, 1), keepdims=True)
            self.std_ = X.std(axis=(0, 1), keepdims=True) + 1e-8
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def _make_loader(self, X, y, shuffle: bool) -> DataLoader:
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=self.batch, shuffle=shuffle)

    # -- 公共接口
    def fit(self, df: pd.DataFrame, valid_df: pd.DataFrame | None = None, cols=None):
        """训练。传入 valid_df 时用它做早停。"""
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.cols = cols or feature_columns(df)
        if not self.cols:
            raise ValueError(
                "没有识别到任何因子列。请确认传入的 DataFrame 含 mom_/rev_/vol_/volratio_/rs_ 前缀的列，"
                "或显式传入 cols 参数。"
            )
        X_tr, y_tr, _ = build_sequences(df, self.cols, self.seq_len)
        X_tr = self._standardize(X_tr, fit=True)

        self.net = _SequenceModel(
            n_features=len(self.cols),
            hidden=self.hidden,
            layers=self.layers,
            dropout=self.dropout,
            cell=self.cell,
        ).to(DEVICE)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        val_loader = None
        if valid_df is not None and len(valid_df) > 0:
            X_va, y_va, _ = build_sequences(valid_df, self.cols, self.seq_len)
            X_va = self._standardize(X_va)
            val_loader = self._make_loader(X_va, y_va, shuffle=False)

        train_loader = self._make_loader(X_tr, y_tr, shuffle=True)
        best_val = float("inf")
        best_state = None
        bad_epochs = 0

        for epoch in range(self.epochs):
            self.net.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad()
                loss = loss_fn(self.net(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()

            if val_loader is None:
                continue

            # 验证
            self.net.eval()
            vloss, n = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    vloss += loss_fn(self.net(xb), yb).item() * len(xb)
                    n += len(xb)
            vloss = vloss / max(1, n)

            if vloss < best_val - 1e-7:
                best_val = vloss
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.train_info_ = {"epochs_run": epoch + 1, "best_val_loss": best_val}
        return self

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """返回 date/ticker/score，供回测使用。"""
        if self.net is None:
            raise RuntimeError("先调用 fit")
        X, _, meta = build_sequences(df, self.cols, self.seq_len, require_target=False)
        X = self._standardize(X)
        self.net.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(X), self.batch):
                xb = torch.from_numpy(X[i : i + self.batch]).to(DEVICE)
                preds.append(self.net(xb).cpu().numpy())
        meta = meta.copy()
        meta["score"] = np.concatenate(preds)
        return meta[["date", "ticker", "score"]]
