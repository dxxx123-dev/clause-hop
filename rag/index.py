"""条款级检索索引：把 train_rest 的全部条款当成"条款库"，按场景文本检索。

为什么需要
----------
混合搜索（本文方法）是在**单场景条款图**上找证据链；对照实验需要一条"普通检索增强"路线：
把整个条款库当语料，用场景文本检索 top-k 条款，再交给判据头判定。两者唯一的差别是
**证据集怎么选**（搜索 vs 检索），所以能干净地比较"证据选择"这一件事。

索引口径
--------
- 语料：`train_rest` 全部场景的全部条款（dev/heldout/test 的条款不入库，避免"答案就在库里"式的泄漏）；
- 向量：词级 + 字符级 TF-IDF 拼接，L2 归一化后内积即余弦；
- 查询：场景文本（`scenario_text`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


@dataclass
class ClauseIndex:
    """条款库 + 稀疏检索。"""

    keys: list[tuple[str, str]] = field(default_factory=list)   # (sid, clause_id)
    texts: list[str] = field(default_factory=list)
    vec: object | None = None
    mat: object | None = None
    _row_owner: dict[str, set[int]] = field(default_factory=dict)
    row_of: dict[tuple[str, str], int] = field(default_factory=dict)   # (sid, cid) -> 行号

    # ------------------------------------------------------------ 构建
    @classmethod
    def build(cls, corpus, split: str = "train_rest") -> "ClauseIndex":
        from sklearn.feature_extraction.text import TfidfVectorizer

        idx = cls()
        for sid in corpus.ids(split):
            sc = corpus.scen(sid)
            rows: set[int] = set()
            for cid, text in sc.clauses.items():
                idx.row_of[(sid, cid)] = len(idx.keys)
                rows.add(len(idx.keys))
                idx.keys.append((sid, cid))
                idx.texts.append(text or "")
            idx._row_owner[sid] = rows

        word = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                               stop_words="english", max_features=120_000)
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                               max_features=120_000, sublinear_tf=True)
        mw = word.fit_transform(idx.texts)
        mc = char.fit_transform(idx.texts)
        idx.vec = (word, char)
        idx.mat = sp.hstack([mw, mc]).tocsr()
        # 行归一化，内积=余弦
        norms = np.sqrt(np.asarray(idx.mat.multiply(idx.mat).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        idx.mat = sp.diags(1.0 / norms) @ idx.mat
        return idx

    # ------------------------------------------------------------ 查询
    def encode(self, query: str):
        word, char = self.vec
        q = sp.hstack([word.transform([query]), char.transform([query])]).tocsr()
        n = np.sqrt(float(q.multiply(q).sum()))
        return q / (n if n > 0 else 1.0)

    def score(self, query: str) -> np.ndarray:
        """返回对全库每个条款的余弦分。"""
        return np.asarray((self.encode(query) @ self.mat.T).todense()).ravel()

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        s = self.score(query)
        k = min(k, s.size)
        top = np.argpartition(-s, k - 1)[:k]
        return sorted(((int(i), float(s[i])) for i in top), key=lambda t: -t[1])

    # ------------------------------------------------------------ 评估辅助
    def own_rows(self, sid: str) -> set[int]:
        return self._row_owner.get(sid, set())

    def recall_at(self, sid: str, query: str, k: int) -> float:
        own = self.own_rows(sid)
        if not own:
            return float("nan")
        got = {i for i, _ in self.search(query, k)}
        return len(own & got) / len(own)
