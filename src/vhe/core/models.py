"""The two on-device models, trained in PyTorch and run on the device from their int8 form.

- `TripAutoencoder`: reconstructs a trip's standardised features; the error per feature group is the signal score.
- `LogGRU`: predicts the next log template from the previous ones; a line's negative log-likelihood is its surprise.

Training sees fleet data only (no fault labels): faults are rare enough that the models learn normal behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from vhe.core.features import FEATURES, GROUP_INDEX, GROUPS

CLIP = 8.0   # robust SDs; beyond this a feature is saturated (int8 saturates there anyway)


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> Scaler:
        # robust: median and a trimmed spread, so the few faulty trips in the training fleet do not set the scale
        med = np.nanmedian(X, axis=0)
        lo, hi = np.nanpercentile(X, [5, 95], axis=0)
        std = np.maximum((hi - lo) / 3.29, np.maximum(0.01 * np.abs(med), 1e-3))
        return cls(med.astype(np.float32), std.astype(np.float32))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, np.float32) - self.mean) / self.std
        Z = np.where(np.isnan(Z), np.float32(0), Z)
        return np.clip(Z, np.float32(-CLIP), np.float32(CLIP)).astype(np.float32)


class TripAutoencoder(nn.Module):
    def __init__(self, n_in: int, hidden: list[int]):
        super().__init__()
        dims = [n_in, *hidden, *hidden[-2::-1], n_in]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:], strict=True))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = torch.relu(x)
        return x

    def numpy_layers(self) -> list[tuple[np.ndarray, np.ndarray, bool]]:
        n = len(self.layers)
        return [(layer.weight.detach().numpy().astype(np.float32), layer.bias.detach().numpy().astype(np.float32), i < n - 1)
                for i, layer in enumerate(self.layers)]


def _clip_outliers(Z: np.ndarray, at: float = 8.0) -> np.ndarray:
    return np.clip(Z, -at, at)


def train_autoencoder(Z: np.ndarray, hidden: list[int], epochs: int, lr: float, batch: int, seed: int, weight_decay: float = 0.0,
                      teacher: TripAutoencoder | None = None) -> TripAutoencoder:
    """Z: standardised features. With a teacher, the student learns to match the teacher's reconstruction (distillation)."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    X = torch.from_numpy(_clip_outliers(Z))
    target = X if teacher is None else teacher(X).detach()
    model = TripAutoencoder(Z.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        perm = g.permutation(len(X))
        for i in range(0, len(X), batch):
            idx = torch.from_numpy(perm[i: i + batch])
            loss = ((model(X[idx]) - target[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model.eval()


def ae_forward_fp32(layers, Z: np.ndarray) -> np.ndarray:
    x = Z.astype(np.float32)
    for W, b, relu in layers:
        x = x @ W.T + b
        if relu:
            x = np.maximum(x, 0)
    return x


SCORED = np.array([i for i, (_, g) in enumerate(FEATURES) if g != "context"])


def group_errors(Z: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Mean squared reconstruction error per feature group, float32[N, len(GROUPS)]."""
    se = (Z - R) ** 2
    return np.stack([se[:, GROUP_INDEX[g]].mean(axis=1) for g in GROUPS], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------- logs
class LogGRU(nn.Module):
    def __init__(self, vocab: int, embed: int, hidden: int):
        super().__init__()
        self.vocab, self.embed_dim, self.hidden = vocab, embed, hidden
        self.emb = nn.Embedding(vocab, embed)
        self.gru = nn.GRU(embed, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, tokens):
        h, _ = self.gru(self.emb(tokens))
        return self.out(h)


def train_log_model(seqs: list[np.ndarray], vocab: int, embed: int, hidden: int, epochs: int, lr: float, batch: int, max_len: int,
                    seed: int, bos: int) -> LogGRU:
    """Next-template prediction. Each sequence is one trip's template ids; position 0 is BOS."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    model = LogGRU(vocab, embed, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    seqs = [np.concatenate([[bos], s[: max_len - 1]]) for s in seqs if len(s)]
    order = np.argsort([len(s) for s in seqs])
    batches = [order[i: i + batch] for i in range(0, len(order), batch)]
    lossf = nn.CrossEntropyLoss(ignore_index=-1)
    for _ in range(epochs):
        for bi in g.permutation(len(batches)):
            b = [seqs[i] for i in batches[bi]]
            L = max(len(s) for s in b)
            x = np.full((len(b), L), bos, np.int64)
            y = np.full((len(b), L), -1, np.int64)
            for r, s in enumerate(b):
                x[r, : len(s)] = s
                y[r, : len(s) - 1] = s[1:]
            logits = model(torch.from_numpy(x))
            loss = lossf(logits.reshape(-1, vocab), torch.from_numpy(y).reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model.eval()


def gru_params(model: LogGRU) -> dict[str, np.ndarray]:
    sd = {k: v.detach().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    return {"emb": sd["emb.weight"], "w_ih": sd["gru.weight_ih_l0"], "w_hh": sd["gru.weight_hh_l0"], "b_ih": sd["gru.bias_ih_l0"],
            "b_hh": sd["gru.bias_hh_l0"], "w_o": sd["out.weight"], "b_o": sd["out.bias"]}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gru_nll(p: dict[str, np.ndarray], seqs: list[np.ndarray], bos: int, max_len: int) -> list[np.ndarray]:
    """Per-line negative log-likelihood (nats) for each sequence, batched over sequences. fp32 reference."""
    seqs = [np.concatenate([[bos], s[: max_len - 1]]).astype(np.int64) for s in seqs]
    if not seqs:
        return []
    H = p["w_hh"].shape[1]
    L = max(len(s) for s in seqs)
    N = len(seqs)
    tok = np.full((N, L), bos, np.int64)
    for r, s in enumerate(seqs):
        tok[r, : len(s)] = s
    h = np.zeros((N, H), np.float32)
    out = np.zeros((N, L - 1), np.float32)
    for t in range(L - 1):
        x = p["emb"][tok[:, t]]
        gi = x @ p["w_ih"].T + p["b_ih"]
        gh = h @ p["w_hh"].T + p["b_hh"]
        r = _sigmoid(gi[:, :H] + gh[:, :H])
        z = _sigmoid(gi[:, H: 2 * H] + gh[:, H: 2 * H])
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = ((1 - z) * n + z * h).astype(np.float32)
        logits = h @ p["w_o"].T + p["b_o"]
        m = logits.max(axis=1, keepdims=True)
        lse = (m[:, 0] + np.log(np.exp(logits - m).sum(axis=1)))
        out[:, t] = lse - logits[np.arange(N), tok[:, t + 1]]
    return [out[r, : len(s) - 1] for r, s in enumerate(seqs)]
