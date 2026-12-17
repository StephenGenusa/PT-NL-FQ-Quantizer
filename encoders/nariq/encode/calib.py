"""Calibration set: token sequences plus a mask of model-written positions (the KL targets, paper eq. 1).

Stored as one .npz: ids int32 (all sequences concatenated), mask uint8 (1 where the token was written by the model,
so the prediction at the previous position is a KL target), offsets int64 [n + 1], sources uint8 [n] (AGENT or
GENERAL) and groups [n] (the repository of an agent session; one id per general prompt).

Paper section 3.1: agent sessions are split by repository into calibration, development and reserve sets. Section 2:
the allocation and the rounding statistics use the agent traces; scale tuning adds general data at a 70:30 weight.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

AGENT, GENERAL = 0, 1
SPLITS = ("calibration", "development", "reserve")


@dataclass
class Calib:
    ids: np.ndarray
    mask: np.ndarray
    offsets: np.ndarray
    sources: np.ndarray
    groups: list[str]

    def __len__(self):
        return len(self.offsets) - 1

    def seq(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.ids[a:b], self.mask[a:b]

    @property
    def n_tokens(self) -> int:
        return int(self.offsets[-1])

    def save(self, path: str | Path):
        np.savez(path, ids=self.ids, mask=self.mask, offsets=self.offsets, sources=self.sources,
                 groups=np.asarray(self.groups, dtype=str))

    @staticmethod
    def load(path: str | Path) -> "Calib":
        z = np.load(path, allow_pickle=False)
        n = len(z["offsets"]) - 1
        sources = z["sources"] if "sources" in z else np.zeros(n, np.uint8)
        if "groups" in z:
            groups = [str(g) for g in z["groups"]]
        else:  # an old file: every sequence its own group, so sessions of one repository can straddle splits
            import warnings
            warnings.warn(f"{path}: no repository groups, the splits are by sequence (paper 3.1 splits by repository)")
            groups = [f"seq{i}" for i in range(n)]
        return Calib(z["ids"], z["mask"], z["offsets"], sources, groups)

    @staticmethod
    def build(seqs: list[tuple[np.ndarray, np.ndarray]], groups: list[str] | None = None,
              sources: list[int] | None = None) -> "Calib":
        lens = [len(s[0]) for s in seqs]
        offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        ids = np.concatenate([s[0] for s in seqs]).astype(np.int32)
        mask = np.concatenate([s[1] for s in seqs]).astype(np.uint8)
        groups = groups or [f"seq{i}" for i in range(len(seqs))]
        src = np.asarray(sources if sources is not None else [AGENT] * len(seqs), np.uint8)
        return Calib(ids, mask, offsets, src, list(groups))

    def subset(self, idx) -> "Calib":
        idx = [int(i) for i in idx]
        return Calib.build([self.seq(i) for i in idx], [self.groups[i] for i in idx],
                           [int(self.sources[i]) for i in idx])

    @staticmethod
    def concat(parts: list["Calib"]) -> "Calib":
        seqs, groups, sources = [], [], []
        for c in parts:
            for i in range(len(c)):
                seqs.append(c.seq(i))
                groups.append(c.groups[i])
                sources.append(int(c.sources[i]))
        return Calib.build(seqs, groups, sources)

    def split(self, fractions=(0.8, 0.1, 0.1), salt: str = "nariq") -> dict[str, list[int]]:
        """Whole groups (repositories) go to one split, by a hash of the group name; every split gets agent data."""
        def bucket(g: str) -> str:
            h = int.from_bytes(hashlib.sha256((salt + g).encode()).digest()[:8], "little") / 2 ** 64
            return SPLITS[0] if h < fractions[0] else SPLITS[1] if h < fractions[0] + fractions[1] else SPLITS[2]
        out = {k: [] for k in SPLITS}
        agent_groups = sorted({g for g, s in zip(self.groups, self.sources) if s == AGENT})
        forced = {}
        for k in SPLITS:  # a split that hashing left without agent repositories takes one
            if agent_groups and not any(bucket(g) == k for g in agent_groups):
                cands = [g for g in agent_groups if g not in forced and
                         sum(bucket(x) == bucket(g) for x in agent_groups) > 1]
                if cands:
                    forced[cands[0]] = k
        for i, g in enumerate(self.groups):
            out[forced.get(g, bucket(g))].append(i)
        return out

    def take(self, idx, max_tokens: int | None, seed: int = 0) -> list[int]:
        """A reproducible subset of the sequences idx with at most max_tokens tokens in total (None: all of them),
        drawn in a seeded random order and returned in the original order. It stops at the first sequence that does
        not fit: filling the remainder with sequences that still fit would over-sample short sessions."""
        idx = [int(i) for i in idx]
        if max_tokens is None:
            return idx
        import random
        order = idx[:]
        random.Random(seed).shuffle(order)
        out, used = [], 0
        for i in order:
            n = int(self.offsets[i + 1] - self.offsets[i])
            if used + n > max_tokens:
                break
            out.append(i)
            used += n
        return sorted(out)

    def targets(self, i: int) -> int:
        return int(self.seq(i)[1][1:].sum())

    def mix_weights(self, idx, general_share: float = 0.3) -> dict[int, float]:
        """Per-sequence loss weights so general data carries `general_share` of the total target weight."""
        idx = [int(i) for i in idx]
        na = sum(self.targets(i) for i in idx if self.sources[i] == AGENT)
        ng = sum(self.targets(i) for i in idx if self.sources[i] == GENERAL)
        wa = (1 - general_share) / na if na else 0.0
        wg = general_share / ng if ng else 0.0
        return {i: (wa if self.sources[i] == AGENT else wg) for i in idx}


def chunk_text(tokenizer, texts: list[str], seq_len: int) -> Calib:
    """Development set: plain texts cut into sequences, every position a target."""
    ids = []
    for t in texts:
        ids.extend(tokenizer.encode(t))
    ids = np.asarray(ids, np.int32)
    seqs = [(ids[a:a + seq_len], np.ones(seq_len, np.uint8)) for a in range(0, len(ids) - seq_len + 1, seq_len)]
    return Calib.build(seqs, groups=[f"doc{i // 4}" for i in range(len(seqs))])
