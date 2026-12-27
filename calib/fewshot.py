"""小样本特征校准：用 k 条/类的标注把判据"搬"到可用的尺度与决策边界上。

要解决的问题
------------
`DecisionHead` 是 15 维多项逻辑回归，用 2,900 条 train_rest 全量训练。它有两个弱点：

1. **尺度漂移**：不同合同类型、不同条款密度下，同一个 `conf` 值对应的正确率并不相同，
   于是 `tau_conf`（低置信度进可疑缓冲区）这个门限在某些子集上必然空转；
2. **小样本无法直接重训**：每类只有 5~30 条新标注时，重训 15 维 LR 会过拟合，
   而"不重训"又无法适应新领域。

三种校准模式（`mode`）
--------------------
- ``temp``：只做**温度校准** ``p = softmax(log p_head / T)``，T 由支持集 NLL 一维搜索。
  不改变 argmax，只让 conf 可解释 —— 用来回答"置信度能不能当门限用"。
- ``ncm``：**标准化特征 + 类原型最近邻**（nearest class mean）。只用支持集估 μ/σ 与
  每类原型，参数量 = 15×3，k=5 也不至于崩 —— 这是"小样本自适应"的主力。
- ``probe``：在标准化特征上重训一个**线性探针**（带类平衡的逻辑回归），
  用来检验"参数化适配 vs 原型适配"在小样本下谁更稳。

共同前提 `use_std=True`：特征标准化 ``z = (x - μ) / σ`` 只在支持集上估计。
这是"特征校准"的字面含义 —— 把 15 维判据特征搬到支持集定义的尺度上。

不做什么：不改 `DecisionHead` 的权重（那是全量训练的），校准只作用于输出层与特征层。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- 校准指标
def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected Calibration Error（等宽分箱，按箱内样本占比加权）。"""
    conf = np.asarray(conf, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if conf.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = conf.size
    err = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if not m.any():
            continue
        err += abs(conf[m].mean() - correct[m].mean()) * m.sum() / total
    return float(err)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def _log_nll(proba: np.ndarray, y_idx: np.ndarray) -> float:
    p = np.clip(proba[np.arange(len(y_idx)), y_idx], 1e-12, 1.0)
    return float(-np.log(p).mean())


# ---------------------------------------------------------------- 校准器
@dataclass
class FewShotCalibrator:
    """支持集拟合出的输出层/特征层校准器。"""

    mode: str = "temp"                 # temp | ncm | probe
    mu: np.ndarray | None = None
    sd: np.ndarray | None = None
    T: float = 1.0
    protos: dict[str, np.ndarray] = field(default_factory=dict)
    sigma: float = 1.0
    coef: np.ndarray | None = None     # probe 模式
    intercept: np.ndarray | None = None
    classes: tuple[str, ...] = ()
    n_support: int = 0

    # ------------------------------------------------------------ 拟合
    @classmethod
    def fit(cls, X: np.ndarray, proba: np.ndarray, y: list[str],
            classes: tuple[str, ...] | None = None, mode: str = "temp",
            C: float = 1.0, t_min: float = 0.5) -> "FewShotCalibrator":
        X = np.asarray(X, dtype=np.float64)
        proba = np.asarray(proba, dtype=np.float64)
        classes = tuple(classes or sorted(set(y)))
        idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([idx[t] for t in y], dtype=int)

        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        Z = (X - mu) / sd

        cal = cls(mode=mode, mu=mu, sd=sd, classes=classes, n_support=int(len(y)))

        if mode == "temp":
            logp = np.log(np.clip(proba, 1e-12, 1.0))
            best = (math.inf, 1.0)
            for T0 in np.exp(np.linspace(math.log(0.25), math.log(4.0), 49)):
                nll = _log_nll(_softmax(logp / T0), y_idx)
                if nll < best[0]:
                    best = (nll, float(T0))
            lo, hi = best[1] / 1.12, best[1] * 1.12
            for T0 in np.linspace(lo, hi, 25):
                nll = _log_nll(_softmax(logp / T0), y_idx)
                if nll < best[0]:
                    best = (nll, float(T0))
            cal.T = best[1]
            return cal

        # --- 原型（ncm 需要，probe 也用它做兜底初始化）
        protos: dict[str, np.ndarray] = {}
        intra: list[float] = []
        for c in classes:
            m = np.array([yc == c for yc in y])
            if m.sum() >= 1:
                protos[c] = Z[m].mean(axis=0)
                if m.sum() >= 2:
                    intra.extend(np.linalg.norm(Z[m] - protos[c], axis=1).tolist())
        cal.protos = protos
        cal.sigma = max(float(np.mean(intra)) if intra else 1.0, 1e-3)

        # --- ncm_temp：原型分类器自己的 logit 尺度也要校准，否则 tau_conf 失效
        if mode == "ncm_temp":
            cls = list(classes)
            logits = np.array([
                [-float(((z - protos[c]) ** 2).sum()) / (2.0 * cal.sigma ** 2)
                 if c in protos else -1e9 for c in cls]
                for z in Z
            ])
            best = (math.inf, 1.0)
            for T0 in np.exp(np.linspace(math.log(max(0.02, t_min)), math.log(50.0), 80)):
                nll = _log_nll(_softmax(logits / T0), y_idx)
                if nll < best[0]:
                    best = (nll, float(T0))
            lo, hi = max(t_min, best[1] / 1.15), best[1] * 1.15
            for T0 in np.linspace(lo, hi, 25):
                nll = _log_nll(_softmax(logits / T0), y_idx)
                if nll < best[0]:
                    best = (nll, float(T0))
            cal.T = best[1]

        if mode == "probe":
            from sklearn.linear_model import LogisticRegression

            lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
            lr.fit(Z, y)
            cal.coef = lr.coef_.astype(np.float64)
            cal.intercept = lr.intercept_.astype(np.float64)
            cal.classes = tuple(lr.classes_)
        return cal

    # ------------------------------------------------------------ 推理
    def calibrate(self, proba: np.ndarray, x: np.ndarray,
                  classes: tuple[str, ...] | None = None) -> np.ndarray:
        p = np.asarray(proba, dtype=np.float64).reshape(-1)
        if self.mode == "temp":
            return _softmax(np.log(np.clip(p, 1e-12, 1.0)) / max(self.T, 1e-6))

        z = (np.asarray(x, dtype=np.float64).reshape(-1) - self.mu) / self.sd

        if self.mode == "probe" and self.coef is not None:
            z2 = z.reshape(1, -1) @ self.coef.T + self.intercept
            return _softmax(z2)[0]

        # ncm：p ∝ exp(-‖z-μ_c‖² / 2σ²)；ncm_temp 再把 logit 除以温度
        cls = self.classes or tuple(self.protos.keys())
        logits = np.array([
            -float(((z - self.protos[c]) ** 2).sum()) / (2.0 * self.sigma ** 2)
            if c in self.protos else -1e9
            for c in cls
        ])
        if self.mode == "ncm_temp":
            logits = logits / max(self.T, 1e-6)
        return _softmax(logits)

    # ------------------------------------------------------------ 持久化
    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "mu": None if self.mu is None else self.mu.tolist(),
            "sd": None if self.sd is None else self.sd.tolist(),
            "T": self.T, "sigma": self.sigma,
            "protos": {k: v.tolist() for k, v in self.protos.items()},
            "coef": None if self.coef is None else self.coef.tolist(),
            "intercept": None if self.intercept is None else self.intercept.tolist(),
            "classes": list(self.classes), "n_support": self.n_support,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "FewShotCalibrator":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            mode=d.get("mode", "temp"),
            mu=None if d.get("mu") is None else np.asarray(d["mu"], dtype=np.float64),
            sd=None if d.get("sd") is None else np.asarray(d["sd"], dtype=np.float64),
            T=float(d.get("T", 1.0)), sigma=float(d.get("sigma", 1.0)),
            protos={k: np.asarray(v, dtype=np.float64) for k, v in d.get("protos", {}).items()},
            coef=None if d.get("coef") is None else np.asarray(d["coef"], dtype=np.float64),
            intercept=None if d.get("intercept") is None else np.asarray(d["intercept"], dtype=np.float64),
            classes=tuple(d.get("classes", ())), n_support=int(d.get("n_support", 0)),
        )


def confidence(proba: np.ndarray) -> tuple[int, float]:
    """argmax 下标与置信度。"""
    k = int(np.argmax(proba))
    return k, float(proba[k])
