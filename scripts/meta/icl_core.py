"""Meta-learned in-context adaptation for MALDI-AMR.

Core idea: instead of fine-tuning per hospital, train a transformer that takes
the local validation panel (k isolates x co-measured drug labels) as a CONTEXT
SET and produces calibrated resistance predictions in one forward pass.

Episode design encodes the diagnostic findings:
  - hospitals differ in CLONE MIXTURE -> episodes sample Dirichlet weights over
    coarse clone clusters
  - the same clone carries different resistance (plasmids) across hospitals ->
    episodes apply a per-cluster "MDR lean" sampling bias so cluster-level
    resistance rates are decorrelated from their pool means; the model cannot
    memorize cluster-rate associations and must infer them from context
  - panels are co-measured -> context rows are (isolate, drug, label) triplets
    so cross-drug ecological evidence is shared through attention

Prediction is residual: logit = base_zero_shot_logit + f(query, context),
with f zero-initialized so training starts exactly at the zero-shot model.
"""
import numpy as np
import torch
from torch import nn


class EpisodeSampler:
    """Constructs synthetic hospital ecologies from source-site isolates."""

    def __init__(self, H, logits, Y, cc, rng_seed=0, min_cluster_n=25,
                 alpha=0.5, max_lean=1.5):
        """H:(n,d) embeddings, logits:(n,m) base logits, Y:(n,m) labels w/ NaN,
        cc:(n,) coarse cluster ids."""
        self.H, self.logits, self.Y, self.cc = H, logits, Y, cc
        self.n, self.m = Y.shape
        self.rng = np.random.default_rng(rng_seed)
        self.alpha = alpha
        self.max_lean = max_lean
        # per-isolate MDR score: fraction resistant among measured drugs
        meas = ~np.isnan(Y)
        self.mdr = np.where(meas.any(1), np.nan_to_num(Y).sum(1) / np.clip(meas.sum(1), 1, None), 0.0)
        # eligible clusters
        cl_sizes = np.bincount(cc[cc >= 0], minlength=cc.max() + 1)
        self.clusters = np.where(cl_sizes >= min_cluster_n)[0]
        self.by_cluster = {c: np.where(cc == c)[0] for c in self.clusters}

    def sample(self, k_ctx, n_query, k_jitter=0.0):
        """Returns dict with context rows and query rows.
        k_jitter: extra Dirichlet noise scale (0 = full ecology randomization).
        """
        rng = self.rng
        # 1. clone mixture weights
        w = rng.dirichlet(np.full(len(self.clusters), self.alpha))
        # 2. per-cluster MDR lean (plasmid-carriage jitter)
        leans = rng.uniform(-self.max_lean, self.max_lean, len(self.clusters))
        lean_of = dict(zip(self.clusters, leans))
        w_of = dict(zip(self.clusters, w))
        # sampling probability per isolate
        p = np.zeros(self.n)
        for c in self.clusters:
            idx = self.by_cluster[c]
            p[idx] = w_of[c] * np.exp(lean_of[c] * self.mdr[idx])
        p = p / p.sum()
        # 3. sample isolates without replacement
        need = k_ctx + n_query
        draws = rng.choice(self.n, size=min(need, self.n), replace=False, p=p)
        ctx_iso, qry_iso = draws[:k_ctx], draws[k_ctx:need]
        # 4. rows: context = all measured (isolate,drug); queries = all measured drugs
        crow, qrow = [], []
        for i in ctx_iso:
            for j in range(self.m):
                if not np.isnan(self.Y[i, j]):
                    crow.append((i, j, self.Y[i, j]))
        for i in qry_iso:
            for j in range(self.m):
                if not np.isnan(self.Y[i, j]):
                    qrow.append((i, j, self.Y[i, j]))
        return {"ctx": crow, "qry": qrow, "ctx_iso": ctx_iso, "qry_iso": qry_iso}


class ICLModel(nn.Module):
    def __init__(self, h_dim, n_drugs, d_model=128, nhead=8, nlayers=4, dropout=0.1):
        super().__init__()
        self.h_proj = nn.Linear(h_dim, d_model)
        self.drug_emb = nn.Embedding(n_drugs, 32)
        self.drug_proj = nn.Linear(32, d_model // 4)
        # row features: h_proj(d) + drug(d/4) + [y_known, y_val, is_query] + base_logit(1)
        in_dim = d_model + d_model // 4 + 3 + 1
        self.inp = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, nlayers)
        self.out = nn.Linear(d_model, 1)
        nn.init.zeros_(self.out.weight)  # start exactly at zero-shot
        nn.init.zeros_(self.out.bias)

    def forward(self, H, logits, Ymask, Yval, is_query, drug_idx, pad_mask, n_ctx):
        """H:(B,N,h) embeddings per row; logits:(B,N) base logit per row;
        Ymask/Yval:(B,N) label known / value; is_query:(B,N); drug_idx:(B,N) long;
        pad_mask:(B,N) True=pad; n_ctx:(B,) number of context rows.
        Returns (B,N) correction logits (meaningful only on query rows)."""
        z = torch.cat([self.h_proj(H), self.drug_proj(self.drug_emb(drug_idx)),
                       torch.stack([Ymask, Yval, is_query], -1), logits.unsqueeze(-1)], -1)
        z = self.inp(z)
        B, N, _ = z.shape
        dev = z.device
        # attention mask: row i may attend j if j is context (not query) or j == i
        isq = is_query.bool()  # (B,N)
        j_is_ctx = ~isq
        allow = j_is_ctx.unsqueeze(1).expand(B, N, N).clone()
        eye = torch.eye(N, dtype=torch.bool, device=dev).unsqueeze(0)
        allow |= eye
        # padded keys cannot be attended
        allow &= ~pad_mask.unsqueeze(1)
        attn_mask = torch.zeros(B, N, N, device=dev)
        attn_mask[~allow] = float("-inf")
        # TransformerEncoder expects (N,N) or (B*heads,N,N); expand per head
        nh = self.enc.layers[0].self_attn.num_heads
        attn_mask = attn_mask.repeat_interleave(nh, dim=0)
        src_key_padding = pad_mask
        z = self.enc(z, mask=attn_mask, src_key_padding_mask=src_key_padding)
        return self.out(z).squeeze(-1)


def rows_to_tensors(Htab, Ltab, ep, max_rows=None, rng=None):
    """Convert episode rows to padded tensors. Returns dict of numpy arrays."""
    ctx, qry = ep["ctx"], ep["qry"]
    rows = ctx + qry
    n = len(rows)
    h = np.stack([Htab[i] for (i, j, y) in rows]).astype(np.float32)
    lg = np.array([Ltab[i, j] for (i, j, y) in rows], dtype=np.float32)
    dj = np.array([j for (i, j, y) in rows], dtype=np.int64)
    ym = np.array([0.0] * len(ctx) + [0.0] * len(qry), dtype=np.float32)
    yv = np.array([y for (i, j, y) in ctx] + [0.0] * len(qry), dtype=np.float32)
    for r in range(len(ctx)):
        ym[r] = 1.0
    isq = np.array([0.0] * len(ctx) + [1.0] * len(qry), dtype=np.float32)
    labels = np.array([y for (i, j, y) in qry], dtype=np.float32)
    return {"h": h, "lg": lg, "dj": dj, "ym": ym, "yv": yv, "isq": isq,
            "n_ctx": len(ctx), "n_qry": len(qry), "labels": labels}


class SynthEpisodeSampler:
    """Semi-synthetic episodes: real spectra/embeddings, ecologically resampled labels.

    Per episode:
      - clone mixture weights ~ Dirichlet(alpha)  (hospital-specific clone composition)
      - per-cluster logit shift s_c ~ N(0, sigma) shared across drugs (plasmid/MDR
        ecology) + per-drug jitter s_cj = s_c + drug_noise*eps
      - row label resampled: y ~ Bernoulli(sigmoid(base_logit_ij + s_{c(i),j}))
    Memorizing isolate->label is useless because labels change every episode;
    the only way to reduce loss is to infer cluster shifts from context.
    """

    def __init__(self, H, logits, Y, cc, rng_seed=0, min_cluster_n=25,
                 alpha=0.5, sigma=1.0, drug_noise=0.3):
        self.H, self.logits, self.Y, self.cc = H, logits, Y, cc
        self.n, self.m = Y.shape
        self.rng = np.random.default_rng(rng_seed)
        self.alpha, self.sigma, self.drug_noise = alpha, sigma, drug_noise
        cl_sizes = np.bincount(cc[cc >= 0], minlength=cc.max() + 1)
        self.clusters = np.where(cl_sizes >= min_cluster_n)[0]
        self.by_cluster = {c: np.where(cc == c)[0] for c in self.clusters}
        self.cid = {c: k for k, c in enumerate(self.clusters)}
        # cluster index per isolate (-1 if ineligible)
        self.cidx = np.array([self.cid.get(c, -1) for c in cc])

    def sample(self, k_ctx, n_query):
        rng = self.rng
        C = len(self.clusters)
        w = rng.dirichlet(np.full(C, self.alpha))
        # sampling weights per isolate from mixture only (labels no longer real;
        # ecology enters through the synthetic shift instead of sampling bias)
        p = np.zeros(self.n)
        for k_, c in enumerate(self.clusters):
            p[self.by_cluster[c]] = w[k_]
        p = p / p.sum()
        need = k_ctx + n_query
        draws = rng.choice(self.n, size=min(need, self.n), replace=False, p=p)
        ctx_iso, qry_iso = draws[:k_ctx], draws[k_ctx:need]
        # episode ecological parameters
        s_c = rng.normal(0, self.sigma, C)
        s_cj = s_c[:, None] + self.drug_noise * rng.normal(0, 1, (C, self.m))  # (C, m)

        def synth_label(i, j):
            ci = self.cidx[i]
            shift = s_cj[ci, j] if ci >= 0 else 0.0
            pij = 1.0 / (1.0 + np.exp(-(self.logits[i, j] + shift)))
            return float(rng.random() < pij)

        crow, qrow = [], []
        for i in ctx_iso:
            for j in range(self.m):
                if not np.isnan(self.Y[i, j]):
                    crow.append((i, j, synth_label(i, j)))
        for i in qry_iso:
            for j in range(self.m):
                if not np.isnan(self.Y[i, j]):
                    qrow.append((i, j, synth_label(i, j)))
        return {"ctx": crow, "qry": qrow, "ctx_iso": ctx_iso, "qry_iso": qry_iso}
