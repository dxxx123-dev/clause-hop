"""证据集判据：把任意"条款证据集"映射为合规标签，供检索增强与混合搜索共用。

为什么需要一个独立的小判据
--------------------------
要让"检索增强"和"混合搜索"可比，必须只差**证据怎么选**这一件事。检索出的条款可能来自别的合同，
不在本场景的条款图里，所以不能直接用 `ScenarioDecision`（它按 facet 节点算特征）。
这里训练一个只看证据文本的小判据 `TextEvidenceReader`：

- 训练证据：`train_rest` 每个场景**自己的条款**（按构造一定相关，等于"完美证据"），
  这样判据本身不偏向任何一条路线；
- 输入特征（8 维，全部与"证据是否支撑结论"直接相关）：证据与场景的最高/平均余弦、
  证据条数、是否含例外/条件、是否含义务、场景是否出现违约信号、数字/期限重合度；
- 输出：三分类概率，argmax 为标签，max 为置信度。

由此得到幻觉代理指标：`conf ≥ tau` 但 `max_cos < sim_floor` → **无据断言**。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EXC_WORDS = re.compile(r"\b(except|unless|notwithstanding|subject to|provided that|other than)\b", re.I)
OBL_WORDS = re.compile(r"\b(shall|must|may|is entitled|agrees to|undertakes)\b", re.I)
BREACH = re.compile(r"\b(without|fail(?:s|ed)? to|not (?:obtain|pay|provide|notify)|omit)\b", re.I)
NUM = re.compile(r"\d+(?:\.\d+)?")

LABELS = ("Compliant", "Non-Compliant", "Not-Applicable")


def evidence_features(texts: list[str], query: str, coss: list[float]) -> np.ndarray:
    top = max(coss) if coss else 0.0
    mean = float(np.mean(coss)) if coss else 0.0
    joined = " ".join(texts)
    qn, cn = set(NUM.findall(query)), set(NUM.findall(joined))
    return np.asarray([
        top,
        mean,
        top - mean,
        min(1.0, len(texts) / 5.0),
        1.0 if EXC_WORDS.search(joined) else 0.0,
        1.0 if OBL_WORDS.search(joined) else 0.0,
        1.0 if BREACH.search(query) else 0.0,
        len(qn & cn) / max(1, len(qn)) if qn else 0.0,
    ], dtype=np.float64)


@dataclass
class TextEvidenceReader:
    coef: np.ndarray | None = None
    intercept: np.ndarray | None = None
    classes: tuple[str, ...] = LABELS
    n_train: int = 0

    # ------------------------------------------------------------ 训练
    @classmethod
    def fit(cls, corpus, index, split: str = "train_rest", C: float = 1.0) -> "TextEvidenceReader":
        from sklearn.linear_model import LogisticRegression

        X, y = [], []
        for sid in corpus.ids(split):
            sc = corpus.scen(sid)
            texts = list(sc.clauses.values())
            if not texts:
                continue
            rows = [index.row_of[(sid, cid)] for cid in sc.clauses]
            q = index.encode(sc.text)
            coss = [float((index.mat[r] @ q.T).toarray().ravel()[0]) for r in rows]
            X.append(evidence_features(texts, sc.text, coss))
            y.append(sc.label)
        lr = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
        lr.fit(np.asarray(X), y)
        return cls(coef=lr.coef_.astype(np.float64), intercept=lr.intercept_.astype(np.float64),
                   classes=tuple(lr.classes_), n_train=len(y))

    # ------------------------------------------------------------ 推理
    def read(self, scenario_text: str, clause_texts: list[str], coss: list[float],
             tau_conf: float = 0.6, sim_floor: float = 0.08) -> dict:
        x = evidence_features(clause_texts, scenario_text, coss)
        z = (x.reshape(1, -1) @ self.coef.T + self.intercept)[0]
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        k = int(np.argmax(p))
        conf = float(p[k])
        max_cos = max(coss) if coss else 0.0
        return {"answer": self.classes[k], "conf": conf, "n_evidence": len(clause_texts),
                "max_sim": max_cos,
                "unfounded": bool(conf >= tau_conf and max_cos < sim_floor)}

    # ------------------------------------------------------------ 持久化
    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({
            "coef": self.coef.tolist(), "intercept": self.intercept.tolist(),
            "classes": list(self.classes), "n_train": self.n_train,
            "features": ["max_cos", "mean_cos", "gap", "n_ev", "has_exc", "has_obl",
                         "breach_sig", "num_overlap"],
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TextEvidenceReader":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(coef=np.asarray(d["coef"], dtype=np.float64),
                   intercept=np.asarray(d["intercept"], dtype=np.float64),
                   classes=tuple(d.get("classes", LABELS)), n_train=int(d.get("n_train", 0)))
