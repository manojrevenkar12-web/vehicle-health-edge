"""Online log template mining (Drain-style) with a frozen vocabulary for the device.

Lines are masked (hex, MACs, numbers, pids), split into tokens, and grouped by token count and first token. Within a
group a line joins the most similar cluster if at least `similarity` of its positions agree, and differing positions
become `<*>`. Training builds the clusters; on the device the vocabulary is frozen and a line that fits no known
template is reported as novel, with its masked shape kept so repeats of the same novelty can be counted.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_PREFIX = re.compile(r"^\[\s*[\d.]+\]\s*")
_MASKS = [
    (re.compile(r"\b(?:[0-9a-f]{2}:){5}[0-9a-f]{2}\b"), "<MAC>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<HEX>"),
    (re.compile(r"\[\d+\]"), "[<PID>]"),
    (re.compile(r"(?<![A-Za-z])-?\d+(?:\.\d+)?"), "<NUM>"),
]
WILD = "<*>"


def mask(line: str) -> str:
    s = _PREFIX.sub("", line)
    for rx, rep in _MASKS:
        s = rx.sub(rep, s)
    return s


def family(template: str) -> str:
    """The emitting process, e.g. 'mediaservice', 'can1', 'pmic'."""
    head = template.split(":", 1)[0]
    return head.split("[", 1)[0].strip()


@dataclass
class Cluster:
    tokens: list[str]
    count: int = 0

    @property
    def template(self) -> str:
        return " ".join(self.tokens)


@dataclass
class Drain:
    similarity: float = 0.85
    max_clusters: int = 512
    clusters: list[Cluster] = field(default_factory=list)
    frozen: bool = False
    _groups: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict)

    def _sim(self, a: list[str], b: list[str]) -> float:
        same = sum(1 for x, y in zip(a, b, strict=True) if x == y or x == WILD)
        return same / len(a)

    def add(self, line: str) -> int:
        """Learn from one line; returns the cluster id. A frozen vocabulary only matches."""
        if self.frozen:
            return self.match(line)[0]
        m = mask(line)
        if m in self._cache:
            cid = self._cache[m]
            self.clusters[cid].count += 1
            return cid
        toks = m.split()
        key = (len(toks), toks[0] if toks else "")
        best, best_s = -1, -1.0
        for cid in self._groups.get(key, []):
            s = self._sim(self.clusters[cid].tokens, toks)
            if s > best_s:
                best, best_s = cid, s
        if best >= 0 and best_s >= self.similarity:
            c = self.clusters[best]
            c.tokens = [x if x == y else WILD for x, y in zip(c.tokens, toks, strict=True)]
            c.count += 1
            self._cache[m] = best
            return best
        if len(self.clusters) >= self.max_clusters:
            return -1
        self.clusters.append(Cluster(toks, 1))
        cid = len(self.clusters) - 1
        self._groups.setdefault(key, []).append(cid)
        self._cache[m] = cid
        return cid

    def freeze(self) -> Drain:
        self.frozen = True
        self._cache = {}   # merges during training changed templates; rebuild the cache lazily against final templates
        return self

    def match(self, line: str) -> tuple[int, str]:
        """Frozen lookup: (cluster id or -1, masked line). Never changes the vocabulary."""
        m = mask(line)
        cid = self._cache.get(m)
        if cid is None:
            toks = m.split()
            cid = -1
            for c in self._groups.get((len(toks), toks[0] if toks else ""), []):
                if all(x == WILD or x == y for x, y in zip(self.clusters[c].tokens, toks, strict=True)):
                    cid = c
                    break
            if len(self._cache) < 50_000:
                self._cache[m] = cid
        return cid, m

    def families(self) -> list[str]:
        return [family(c.template) for c in self.clusters]

    def to_json(self) -> str:
        return json.dumps({"similarity": self.similarity, "templates": [c.template for c in self.clusters], "counts": [c.count for c in self.clusters]})

    @classmethod
    def from_json(cls, text: str) -> Drain:
        d = json.loads(text)
        dr = cls(similarity=d["similarity"], frozen=True)
        for t, n in zip(d["templates"], d["counts"], strict=True):
            toks = t.split()
            dr.clusters.append(Cluster(toks, n))
            dr._groups.setdefault((len(toks), toks[0] if toks else ""), []).append(len(dr.clusters) - 1)
        return dr
