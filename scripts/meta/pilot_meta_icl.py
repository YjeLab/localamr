"""Smoke test: meta-learned in-context adaptation vs zero-shot / prior-only /
cluster-rate baselines, per species.

Meta-train episodes built ONLY from source sites (A2015/16/17).
Evaluation on real target sites with k-isolate panels, mirroring Hours protocol.
"""
import argparse, os, sys, time
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts", "meta"))
from icl_core import EpisodeSampler, SynthEpisodeSampler, ICLModel, rows_to_tensors

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collate(batch):
    N = max(len(b["h"]) for b in batch)
    hdim = batch[0]["h"].shape[1]
    H = np.zeros((len(batch), N, hdim), np.float32)
    LG = np.zeros((len(batch), N), np.float32)
    DJ = np.zeros((len(batch), N), np.int64)
    YM = np.zeros((len(batch), N), np.float32)
    YV = np.zeros((len(batch), N), np.float32)
    ISQ = np.zeros((len(batch), N), np.float32)
    PAD = np.ones((len(batch), N), bool)
    for bi, b in enumerate(batch):
        n = len(b["h"])
        H[bi, :n], LG[bi, :n], DJ[bi, :n] = b["h"], b["lg"], b["dj"]
        YM[bi, :n], YV[bi, :n], ISQ[bi, :n] = b["ym"], b["yv"], b["isq"]
        PAD[bi, :n] = False
    return {k: torch.from_numpy(v).to(DEV) for k, v in
            dict(H=H, LG=LG, DJ=DJ, YM=YM, YV=YV, ISQ=ISQ, PAD=PAD).items()}


def train(model, sampler, steps, bs, kmin, kmax, nq, lr, log_every=1000):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(1, steps + 1):
        batch, labels, nqry = [], [], []
        for _ in range(bs):
            k = int(np.exp(rng.uniform(np.log(kmin), np.log(kmax))))
            ep = sampler.sample(k, nq)
            if len(ep["ctx"]) < 10 or len(ep["qry"]) < 5:
                continue
            r = rows_to_tensors(sampler.H, sampler.logits, ep)
            batch.append(r)
            labels.append(torch.from_numpy(r["labels"]).to(DEV))
        if not batch:
            continue
        c = collate(batch)
        corr = model(c["H"], c["LG"], c["YM"], c["YV"], c["ISQ"], c["DJ"], c["PAD"], None)
        total = c["LG"] + corr
        loss = 0.0
        nacc = 0
        for bi, r in enumerate(batch):
            q0 = r["n_ctx"]
            q1 = q0 + r["n_qry"]
            logits_q = total[bi, q0:q1]
            loss = loss + nn.functional.binary_cross_entropy_with_logits(logits_q, labels[bi])
            nacc += 1
        loss = loss / max(nacc, 1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0:
            print(f"  step {step}/{steps} loss {loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    return model


def eval_target(model, H, logits, Y, cc, test_mask, drugs, ks, seeds):
    """Evaluate on real target-site isolates. test_mask: bool over isolates of this site.
    Returns list of dicts per k/seed/drug for zero/prior/cluster/icl."""
    rng_master = np.random.default_rng(123)
    rows_out = []
    idx_all = np.where(test_mask)[0]
    m = Y.shape[1]
    for k in ks:
        for seed in seeds:
            rng = np.random.default_rng(1000 * k + seed)
            # stratified-ish: random context isolates, rest test (>=20 test per drug)
            if len(idx_all) < k + 40:
                continue
            perm = rng.permutation(idx_all)
            ctx_iso, test_iso = perm[:k], perm[k:]
            # context rows
            crow = []
            for i in ctx_iso:
                for j in range(m):
                    if not np.isnan(Y[i, j]):
                        crow.append((int(i), int(j), float(Y[i, j])))
            if len(crow) < 5:
                continue
            for j, drug in enumerate(drugs):
                qidx = [int(i) for i in test_iso if not np.isnan(Y[i, j])]
                if len(qidx) < 30:
                    continue
                ytrue = np.array([Y[i, j] for i in qidx])
                if ytrue.sum() in (0, len(ytrue)):
                    continue
                # zero
                z = logits[qidx, j]
                auroc_zero = roc_auc_score(ytrue, z)
                # prior-only
                pri = np.mean([y for (i, jj, y) in crow if jj == j]) if any(jj == j for (_, jj, _) in crow) else 0.5
                auroc_prior = np.nan  # constant per drug: no ranking power; recorded as rate
                # cluster-rate baseline: per-cluster resistant fraction in context, smoothed
                num, den = {}, {}
                glob = pri
                for (i, jj, y) in crow:
                    if jj != j:
                        continue
                    c = cc[i]
                    num[c] = num.get(c, 0.0) + y
                    den[c] = den.get(c, 0) + 1
                alpha = 8.0
                def crate(i):
                    c = cc[i]
                    if c in den:
                        return (num[c] + alpha * glob) / (den[c] + alpha)
                    return glob
                zc = np.array([crate(i) for i in qidx])
                auroc_clu = roc_auc_score(ytrue, zc) if len(np.unique(zc)) > 1 else 0.5
                # meta-ICL
                qrow = [(i, j, 0.0) for i in qidx]
                ep = {"ctx": crow, "qry": qrow}
                r = rows_to_tensors(H, logits, ep)
                c = collate([r])
                with torch.no_grad():
                    corr = model(c["H"], c["LG"], c["YM"], c["YV"], c["ISQ"], c["DJ"], c["PAD"], None)
                total = (c["LG"] + corr)[0, r["n_ctx"]:r["n_ctx"] + r["n_qry"]].cpu().numpy()
                auroc_icl = roc_auc_score(ytrue, total)
                rows_out.append(dict(k=k, seed=seed, drug=drug, n_test=len(qidx),
                                     auroc_zero=auroc_zero, auroc_clu=auroc_clu,
                                     auroc_icl=auroc_icl, prior_ctx=float(pri)))
    return rows_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", default="Escherichia_coli")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--kmin", type=int, default=8)
    ap.add_argument("--kmax", type=int, default=128)
    ap.add_argument("--nq", type=int, default=32)
    ap.add_argument("--eval-ks", type=int, nargs="+", default=[10, 25, 50, 200])
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--sampler", choices=["real","synth"], default="synth")
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--drug-noise", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    z = np.load(os.path.join(ROOT, "results", "meta", f"meta_{args.species}.npz"), allow_pickle=True)
    H, logits, Y, cc = z["H"], z["logits"], z["Y"], z["cc"]
    site = z["site"].astype(str)
    drugs = [str(d) for d in z["drugs"]]
    print(f"{args.species}: n={len(site)} drugs={drugs}", flush=True)

    src_mask = np.isin(site, ["A2015", "A2016", "A2017"])
    print(f"source pool {src_mask.sum()} isolates", flush=True)
    if args.sampler == "synth":
        sampler = SynthEpisodeSampler(H[src_mask], logits[src_mask], Y[src_mask], cc[src_mask], rng_seed=0, alpha=args.alpha, sigma=args.sigma, drug_noise=args.drug_noise)
    else:
        sampler = EpisodeSampler(H[src_mask], logits[src_mask], Y[src_mask], cc[src_mask], rng_seed=0)
    print(f"eligible clusters: {len(sampler.clusters)}", flush=True)

    model = ICLModel(H.shape[1], Y.shape[1], args.d_model, 8, args.layers).to(DEV)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e3:.0f}k", flush=True)
    model = train(model, sampler, args.steps, args.bs, args.kmin, args.kmax, args.nq, args.lr)
    model.eval()

    all_rows = []
    for tsite in ["A2018", "B2018", "C2018", "D2018"]:
        tm = site == tsite
        if tm.sum() < 100:
            continue
        rows = eval_target(model, H, logits, Y, cc, tm, drugs, args.eval_ks, args.eval_seeds)
        for r in rows:
            r["site"] = tsite
        all_rows.extend(rows)
        print(f"{tsite}: {len(rows)} eval rows", flush=True)

    import pandas as pd
    df = pd.DataFrame(all_rows)
    out = args.out or os.path.join(ROOT, "results", "meta", f"icl_{args.species}_{args.tag}.csv")
    df.to_csv(out, index=False)
    # quick summary
    for (site_, k), g in df.groupby(["site", "k"]):
        print(f"{site_} k={k}: zero {g.auroc_zero.mean():.3f} | cluster-rate {g.auroc_clu.mean():.3f} | ICL {g.auroc_icl.mean():.3f}", flush=True)
    print("wrote", out, flush=True)
    # save model
    torch.save({"state_dict": model.state_dict(), "species": args.species, "args": vars(args)},
               os.path.join(ROOT, "results", "meta", f"icl_{args.species}_{args.tag}.pt"))


if __name__ == "__main__":
    main()
