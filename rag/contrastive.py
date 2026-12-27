"""对比式重排：用"本场景条款 vs 高相似度他场景条款"的难负样本，学一个轻量重排器。

动机
----
纯 TF-IDF 检索在两个地方会错：
1. 模板化条款（"the Licensee shall not assign..."）在库里成千上万条几乎同义，词面相似度无法区分；
2. 真正决定合规的往往是带例外/条件的那一条，但它的词面不一定最像场景。

对比式做法
----------
- **正例**：场景自己的条款（同一合同的候选条款，按构造必然相关）；
- **难负例**：从全库检索出的 top-N 中、**不属于本场景**的条款 —— 它们词面最像，正是最容易混淆的；
- 特征：余弦分、词面 Jaccard、长度比、检索名次、例外/条件类词是否命中、数字/期限是否与场景共享；
- 模型：逻辑回归（可解释、在小样本上稳），系数落盘可复查。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EXC_WORDS = re.compile(r"\b(except|unless|notwithstanding|subject to|provided that|other than)\b", re.I)
NUM = re.compile(r"\d+(?:\.\d+)?")
TOKEN = re.compile(r"[A-Za-z]{3,}")


def _tokens(s: str) -> set[str]:
    return {t.lower() for t in TOKEN.findall(s or "")}


def pair_features(query: str, clause: str, cos: float, rank: int) -> list[float]:
    """一对 (场景, 条款) 的 6 维特征。"""
    qt, ct = _tokens(query), _tokens(clause)
    inter = len(qt & ct)
    union = max(1, len(qt | ct))
    qn, cn = set(NUM.findall(query)), set(NUM.findall(clause))
    return [
        float(cos),
        inter / union,
        len(clause) / max(1, len(query)),
        1.0 / (1.0 + rank),
        1.0 if EXC_WORDS.search(clause or "") else 0.0,
        len(qn & cn) / max(1, len(qn)) if qn else 0.0,
    ]


@dataclass
class ContrastiveReranker:
    coef: np.ndarray | None = None
    intercept: float = 0.0
    n_train: int = 0
    n_pos: int = 0
    n_neg: int = 0

    # ------------------------------------------------------------ 训练
    @classmethod
    def train(cls, corpus, index, split: str = "train_rest", n_scen: int = 600,
              top_n: int = 12, C: float = 1.0, seed: int = 0) -> "ContrastiveReranker":
        """在「本场景条款 ∪ 全库 top-N」这份混合候选池上训练。

        注意：候选池必须同时含正负两类，且两类都按同一尺度打分（余弦来自同一次检索），
        否则正例只能靠特征兜底的常数表达自己，模型会学到"余弦越低越是正例"的伪相关。
        """
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(seed)
        sids = list(corpus.ids(split))
        if n_scen and n_scen < len(sids):
            sids = [sids[i] for i in rng.choice(len(sids), n_scen, replace=False)]

        X: list[list[float]] = []
        y: list[int] = []
        for sid in sids:
            sc = corpus.scen(sid)
            score = index.score(sc.text)
            own = index.own_rows(sid)
            pool = {row for row, _ in index.search(sc.text, top_n)} | set(own)
            pool = sorted(pool, key=lambda r: -float(score[r]))
            for rank, row in enumerate(pool):
                X.append(pair_features(sc.text, index.texts[row], float(score[row]), rank))
                y.append(1 if row in own else 0)

        Xa = np.asarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=int)
        lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        lr.fit(Xa, ya)
        return cls(coef=lr.coef_.ravel().astype(np.float64),
                   intercept=float(lr.intercept_[0]),
                   n_train=int(len(ya)), n_pos=int(ya.sum()), n_neg=int(len(ya) - ya.sum()))

    # ------------------------------------------------------------ 推理
    def rerank_texts(self, query: str, texts: list[str], coss: list[float],
                     k: int = 5) -> list[int]:
        """对任意候选条款（不只全库行号）重排，返回保留的下标。"""
        if self.coef is None:
            return list(np.argsort(-np.asarray(coss, dtype=np.float64))[:k])
        order = np.argsort(-np.asarray(coss, dtype=np.float64))     # 先按余弦排名
        feats = np.asarray([pair_features(query, texts[i], coss[i], rank)
                            for rank, i in enumerate(order)], dtype=np.float64)
        s = feats @ self.coef + self.intercept
        pick = [int(order[i]) for i in np.argsort(-s)[:k]]
        return pick

    def rerank(self, query: str, index, cand: list[tuple[int, float]],
               k: int = 5) -> list[tuple[int, float]]:
        if self.coef is None:
            return cand[:k]
        feats = np.asarray([pair_features(query, index.texts[row], cos, rank)
                            for rank, (row, cos) in enumerate(cand)], dtype=np.float64)
        s = feats @ self.coef + self.intercept
        order = np.argsort(-s)
        return [(cand[i][0], float(s[i])) for i in order[:k]]

    # ------------------------------------------------------------ 持久化
    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "coef": None if self.coef is None else self.coef.tolist(),
            "intercept": self.intercept, "n_train": self.n_train,
            "n_pos": self.n_pos, "n_neg": self.n_neg,
            "features": ["cos", "jaccard", "len_ratio", "rank", "exc_hit", "num_overlap"],
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ContrastiveReranker":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(coef=None if d["coef"] is None else np.asarray(d["coef"], dtype=np.float64),
                   intercept=float(d.get("intercept", 0.0)),
                   n_train=int(d.get("n_train", 0)), n_pos=int(d.get("n_pos", 0)),
                   n_neg=int(d.get("n_neg", 0)))
