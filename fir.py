"""Stage 2: lag-resolved black-box lens (multichannel FIR system identification), scored against the
per-lag backprop lens of CoolingTheLens.

    python fir.py --pilot     # 16 passages per fold, 2 layers
    python fir.py             # 2048 passages per fold, all 12 layers (2 layers per data pass)

z_t = h_{L,t} (last block output, pre-norm) regressed on r_t = [x_t, x_{t-1}, ..., x_{t-4}, m_t] at layer l,
m_t = mean(x_s, 1 <= s <= t-5).  t in [16, 143].  Features standardised with a first-batch shift/scale.
Variants from the same moments: lag0 = first d features, lags = first 5d, full = all 6d.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bbl import passages, MQC2  # noqa: E402,F401
from mq.model_io import load, parts, out_tensor  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
T, T0, K = 144, 16, 5                     # lags 0..4, plus the older-mean block
LAYERS = [0, 1, 2, 3, 4, 6, 9, 13, 17, 21, 24, 26]
ALPHAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
GT = os.path.join(HERE, "..", "CoolingTheLens", "runs")
VARIANTS = {"lag0": 1, "lags": K, "full": K + 1}     # number of d-blocks


def regressors(X):
    """X: (B, T, d) float -> (B*(T-T0), 6d) and the matching t indices."""
    B, Tn, d = X.shape
    S = torch.zeros(B, Tn, d, device=X.device)
    S[:, 1:] = X[:, 1:].cumsum(1)                                # S[:, j] = sum_{s=1}^{j} x_s
    blocks = [X[:, T0 - tau:Tn - tau] for tau in range(K)]      # x_{t-tau}, t in [T0, Tn)
    t = torch.arange(T0, Tn, device=X.device)
    blocks.append(S[:, t - K] / (t - K).float()[None, :, None])  # mean of x_1 .. x_{t-5}
    return torch.cat(blocks, -1).reshape(-1, (K + 1) * d)


class Acc:
    def __init__(self, D, d, dev):
        self.RR = torch.zeros(D, D, device=dev)
        self.ZR = torch.zeros(d, D, device=dev)
        self.sr = torch.zeros(D, device=dev)
        self.sz = torch.zeros(d, device=dev)
        self.zz = torch.zeros((), device=dev)
        self.n = 0

    def add(self, R, Z):
        self.RR.addmm_(R.T, R)
        self.ZR.addmm_(Z.T, R)
        self.sr += R.sum(0)
        self.sz += Z.sum(0)
        self.zz += (Z * Z).sum()
        self.n += R.shape[0]

    def cpu(self):
        for k in ("RR", "ZR", "sr", "sz", "zz"):
            setattr(self, k, getattr(self, k).cpu())
        return self

    def moments(self, D_use, dev):
        n = self.n
        mr, mz = self.sr[:D_use].to(dev).double() / n, self.sz.to(dev).double() / n
        S = self.RR[:D_use, :D_use].to(dev).double() / n - torch.outer(mr, mr)
        C = self.ZR[:, :D_use].to(dev).double() / n - torch.outer(mz, mr)
        czz = float(self.zz.double() / n - (mz * mz).sum())
        return S, C, czz


def ridge(S, C, alpha):
    D = S.shape[0]
    lam = alpha * torch.diagonal(S).sum() / D
    A = S + lam * torch.eye(D, device=S.device, dtype=S.dtype)
    L = torch.linalg.cholesky(A)
    return torch.cholesky_solve(C.T.contiguous(), L).T            # (d, D)


def mcos(A, B):
    c = (A * B).sum(-1) / (A.norm(dim=-1) * B.norm(dim=-1) + 1e-12)
    return float(c.median())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--per_fold", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--per_pass", type=int, default=2)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    per_fold = 16 if a.pilot else a.per_fold
    layers_run = [9, 26] if a.pilot else LAYERS
    out = os.path.join(HERE, "fir_pilot" if a.pilot else "fir")
    os.makedirs(out, exist_ok=True)
    dev = "cuda"

    gt = torch.load(os.path.join(GT, "lens_normal.pt"))
    meta = json.load(open(os.path.join(GT, "meta.json")))
    assert meta["layers"] == LAYERS
    G, GA, n_ctx, nA = gt["tot"], gt["A"], gt["n"], gt["nA"]
    GB = G - GA

    model, tok = load(MODEL, dev, "bfloat16")
    _, _, _, norm, head = parts(model)
    U = (head.weight[meta["token_ids"]].float() * norm.weight.float()[None]).to(dev)   # (256, d)
    d = model.config.hidden_size
    D = (K + 1) * d
    P = passages(tok, 2 * per_fold)
    folds = [P[0:2 * per_fold:2], P[1:2 * per_fold:2]]
    results = json.load(open(os.path.join(out, "results.json"))) if os.path.exists(os.path.join(out, "results.json")) else {}

    todo = [l for l in layers_run if str(l) not in results]
    for g0 in range(0, len(todo), a.per_pass):
        group = todo[g0:g0 + a.per_pass]
        if model is None:
            model, tok = load(MODEL, dev, "bfloat16")
        base, layers, emb, _, _ = parts(model)
        outs = []
        hooks = [lay.register_forward_hook(lambda m, i, o: outs.append(out_tensor(o))) for lay in layers]
        accs = {l: [Acc(D, d, dev), Acc(D, d, dev)] for l in group}
        shift = {}
        t0 = time.time()
        for f in range(2):
            for i in range(0, len(folds[f]), a.batch):
                ids = torch.tensor(folds[f][i:i + a.batch], device=dev)
                outs.clear()
                with torch.no_grad():
                    e = emb(ids)
                    base(inputs_embeds=e, use_cache=False)
                hs = [e] + outs[:-1]
                Z = outs[-1][:, T0:].float().reshape(-1, d)
                for l in group:
                    R = regressors(hs[l].float())
                    if l not in shift:
                        shift[l] = (R.mean(0), R.std(0).clamp_min(1e-6), Z.mean(0))
                    mu, sd, mz = shift[l]
                    accs[l][f].add((R - mu) / sd, Z - mz)
                if (i // a.batch) % 64 == 0:
                    print(f"layers {group} fold {f} passage {i}/{len(folds[f])}  {time.time()-t0:.0f}s", flush=True)
        for h in hooks:
            h.remove()
        accs = {l: [x.cpu() for x in v] for l, v in accs.items()}
        del model, base, layers, emb, outs, hs, Z, R
        model = None
        torch.cuda.empty_cache()

        for l in group:
            k = LAYERS.index(l)
            mu, sd, _ = shift[l]
            sd = sd.double()
            res = {}
            for vname, nb in VARIANTS.items():
                Du = nb * d
                cv = {}
                for al in ALPHAS:
                    errs = []
                    for f in range(2):
                        S, C, _ = accs[l][f].moments(Du, dev)
                        W = ridge(S, C, al)
                        del S, C
                        S2, C2, czz2 = accs[l][1 - f].moments(Du, dev)
                        mse = czz2 - 2 * float((W * C2).sum()) + float(((W @ S2) * W).sum())
                        errs.append(1 - mse / czz2)
                        del S2, C2, W
                    cv[al] = float(np.mean(errs))
                best = max(ALPHAS, key=lambda x: cv[x])
                SA, CA, _ = accs[l][0].moments(Du, dev)
                SB, CB, _ = accs[l][1].moments(Du, dev)
                S, C = (SA + SB) / 2, (CA + CB) / 2
                del SA, SB, CA, CB
                W = ridge(S, C, best) / sd[None, :Du]                       # back to raw x coordinates
                F = (U.double() @ W).float().reshape(len(U), nb, d)         # (words, blocks, d)
                f0 = F[:, 0]
                g0 = G[k, 0].to(dev) / n_ctx
                r = {"alpha": best, "cv_r2": cv[best], "r2_by_alpha": cv,
                     "bin0": mcos(f0, g0), "scale0": float((f0.norm(dim=1) / g0.norm(dim=1)).median())}
                if nb >= K:
                    f1, f24 = F[:, 1], F[:, 2:5].sum(1)
                    g1, g24 = G[k, 1].to(dev) / n_ctx, G[k, 2].to(dev) / n_ctx
                    r.update(bin1=mcos(f1, g1), bin24=mcos(f24, g24),
                             scale1=float((f1.norm(dim=1) / g1.norm(dim=1)).median()))
                if vname == "full":
                    # ridge floor: same ridge, standardised coordinates, linear target built from ground truth
                    gw = torch.zeros(len(U), D, dtype=torch.float64, device=dev)
                    gw[:, :d] = G[k, 0].to(dev).double() / n_ctx
                    gw[:, d:2 * d] = G[k, 1].to(dev).double() / n_ctx
                    for tau in (2, 3, 4):
                        gw[:, tau * d:(tau + 1) * d] = G[k, 2].to(dev).double() / n_ctx / 3
                    gs = gw * sd[None]                                       # coefficients on standardised features
                    Wf = ridge(S, gs @ S, best) / sd[None]
                    r["floor_bin0"] = mcos(Wf[:, :d].float(), gw[:, :d].float())
                    r["floor_bin1"] = mcos(Wf[:, d:2 * d].float(), gw[:, d:2 * d].float())
                    r["floor_bin24"] = mcos(Wf[:, 2 * d:5 * d].reshape(len(U), 3, d).sum(1).float(),
                                            gw[:, 2 * d:5 * d].reshape(len(U), 3, d).sum(1).float())
                    del gw, gs, Wf
                    torch.save(F.half().cpu(), os.path.join(out, f"F_layer{l}.pt"))
                del S, C, W, F
                torch.cuda.empty_cache()
                res[vname] = r
            res["ceiling_bin0"] = mcos(GA[k, 0], GB[k, 0])
            res["ceiling_bin1"] = mcos(GA[k, 1], GB[k, 1])
            res["ceiling_bin24"] = mcos(GA[k, 2], GB[k, 2])
            results[str(l)] = res
            fu = res["full"]
            print(f"layer {l:2d}  bin0 lag0 {res['lag0']['bin0']:.3f} lags {res['lags']['bin0']:.3f} "
                  f"full {fu['bin0']:.3f} (floor {fu['floor_bin0']:.3f}, ceil {res['ceiling_bin0']:.3f}) "
                  f"scale {res['lag0']['scale0']:.2f}->{fu['scale0']:.2f} | bin1 {fu['bin1']:.3f} "
                  f"(floor {fu['floor_bin1']:.3f}, ceil {res['ceiling_bin1']:.3f}) | bin2-4 {fu['bin24']:.3f} "
                  f"(ceil {res['ceiling_bin24']:.3f}) | cv R2 {fu['cv_r2']:.3f} a {fu['alpha']:g}", flush=True)
            json.dump(results, open(os.path.join(out, "results.json"), "w"), indent=1)
        del accs
    print("done", flush=True)


if __name__ == "__main__":
    main()
