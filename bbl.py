"""Black-box lens: the J-lens estimated from forward passes only, by regression (system identification).

    python bbl.py --pilot      # 32 passages per fold, plumbing + timing
    python bbl.py              # full run: 2048 passages per fold
    python analyse.py          # scores PREDICTIONS.md

Stats are accumulated per fold on the GPU in fp32 with a fixed shift (first batch mean) to avoid cancellation:
    XX_l = sum (x - s_l)(x - s_l)^T,  YX_l = sum (y - s_y)(x - s_l)^T,  plus sums and sum |y - s_y|^2.
x = h_{l,p}: input of block l (l = 0 is the embedding), p in [16, 143].
y = sum_{p' >= p} h_{L,p'}, h_L = output of the last block before the final norm (as in mq.jlens).
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MQC2 = os.path.join(HERE, "..", "MathematicalQualiaClaude2")
sys.path.insert(0, MQC2)
from mq.model_io import load, parts, out_tensor  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
T, SKIP = 144, 16
ALPHAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def passages(tok, n, seed=0):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    paras = [t.strip() for t in ds["text"] if len(t.strip()) >= 1000 and not t.strip().startswith("=")]
    rng = random.Random(seed)
    rng.shuffle(paras)
    out = []
    for p in paras:
        ids = tok.encode(p, add_special_tokens=False)
        if len(ids) >= T:
            out.append(ids[:T])
        if len(out) == n:
            break
    return out


class Acc:
    def __init__(self, L, d, dev):
        z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=dev)
        self.XX, self.YX = z(L, d, d), z(L, d, d)
        self.sx, self.sy, self.yy = z(L, d), z(d), z(())
        self.n = 0

    def add(self, X, Y, shx, shy):
        # X: (L, N, d) shifted fp32, Y: (N, d) shifted fp32
        for l in range(X.shape[0]):
            self.XX[l].addmm_(X[l].T, X[l])
            self.YX[l].addmm_(Y.T, X[l])
        self.sx += X.sum(1)
        self.sy += Y.sum(0)
        self.yy += (Y * Y).sum()
        self.n += Y.shape[0]

    def moments(self):
        """centered covariances (in shifted coords; centering removes the shift)."""
        n = self.n
        mx, my = self.sx / n, self.sy / n
        S = self.XX / n - mx[:, :, None] * mx[:, None, :]
        C = self.YX / n - my[None, :, None] * mx[:, None, :]
        cyy = self.yy / n - (my * my).sum()
        return S, C, cyy, mx, my


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--per_fold", type=int, default=2048)
    ap.add_argument("--heldout", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    per_fold = 32 if a.pilot else a.per_fold
    out = os.path.join(HERE, a.out + ("_pilot" if a.pilot else ""))
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    model, tok = load(MODEL, dev, "bfloat16")
    base, layers, emb, _, _ = parts(model)
    L, d = len(layers), model.config.hidden_size

    t0 = time.time()
    P = passages(tok, 2 * per_fold + a.heldout)
    assert len(P) == 2 * per_fold + a.heldout, len(P)
    print(f"{len(P)} passages tokenised in {time.time()-t0:.0f}s", flush=True)
    folds = [P[0:2 * per_fold:2], P[1:2 * per_fold:2]]
    held = P[2 * per_fold:]

    outs = []
    hooks = [lay.register_forward_hook(lambda m, i, o: outs.append(out_tensor(o))) for lay in layers]

    def run(batch_ids):
        ids = torch.tensor(batch_ids, device=dev)
        outs.clear()
        with torch.no_grad():
            e = emb(ids)
            base(inputs_embeds=e, use_cache=False)
        hs = torch.stack([e] + outs[:-1])          # (L, B, T, d)  input of block l
        hL = outs[-1].float()                      # (B, T, d)
        Y = hL.flip(1).cumsum(1).flip(1)           # suffix sums
        return hs[:, :, SKIP:], Y[:, SKIP:]

    accs, shifts = [], None
    t0 = time.time()
    for f, fp in enumerate(folds):
        acc = Acc(L, d, dev)
        for i in range(0, len(fp), a.batch):
            X, Y = run(fp[i:i + a.batch])
            X = X.reshape(L, -1, d).float()
            Y = Y.reshape(-1, d)
            if shifts is None:
                shifts = (X.mean(1, keepdim=True), Y.mean(0, keepdim=True))
            acc.add(X - shifts[0], Y - shifts[1], *shifts)
            if (i // a.batch) % 32 == 0:
                print(f"fold {f} passage {i}/{len(fp)}  {time.time()-t0:.0f}s", flush=True)
        accs.append(acc)
    print(f"accumulation done in {time.time()-t0:.0f}s", flush=True)

    # kurtosis of h_l on fold-A sample (descriptive)
    X, _ = run(folds[0][:a.batch])
    X = X.reshape(L, -1, d).float()
    Xc = X - X.mean(1, keepdim=True)
    kurt = ((Xc ** 4).mean(1) / (Xc ** 2).mean(1).clamp_min(1e-12) ** 2 - 3).median(1).values.cpu().tolist()

    # held-out activations for the readout test
    g = torch.Generator().manual_seed(1)
    H = []
    for i in range(0, len(held), a.batch):
        X, _ = run(held[i:i + a.batch])               # (L, B, T-SKIP, d)
        for b in range(X.shape[1]):
            pos = torch.randperm(T - SKIP, generator=g)[:32]
            H.append(X[:, b, pos].float().cpu())
    H = torch.cat(H, 1)                                # (L, 1024, d)
    torch.save(H.bfloat16(), os.path.join(out, "heldout_h.pt"))
    for h in hooks:
        h.remove()
    del model, base, layers, emb, outs
    torch.cuda.empty_cache()

    # ridge fits: eigh per layer per fold, cross-fold choice of alpha
    mom = [acc.moments() for acc in accs]
    n_per_fold = [acc.n for acc in accs]
    del accs, acc
    torch.cuda.empty_cache()
    res = {"alphas": ALPHAS, "n_per_fold": n_per_fold, "kurtosis_median": kurt, "layers": []}
    W_full, W_A, W_B, C_full, S_full = [], [], [], [], []
    t0 = time.time()
    cyys = [float(m[2]) for m in mom]
    for l in range(L):
        fits, SC = [], []
        for f in range(2):
            S, C = mom[f][0][l].double(), mom[f][1][l].double()
            SC.append((S, C))
            lam, Q = torch.linalg.eigh(S)
            fits.append((lam.clamp_min(0), Q, C))
        r2 = {}
        for al in ALPHAS:
            errs = []
            for f in range(2):
                lam, Q, C = fits[f]
                lamb = al * lam.sum() / d
                W = ((C @ Q) / (lam + lamb)[None]) @ Q.T
                S2, C2 = SC[1 - f]
                cyy2 = cyys[1 - f]
                mse = cyy2 - 2 * (W * C2).sum() + ((W @ S2) * W).sum()
                errs.append(float(1 - mse / cyy2))
            r2[al] = float(np.mean(errs))
        best = max(ALPHAS, key=lambda al: r2[al])
        Ws = []
        for f in range(2):
            lam, Q, C = fits[f]
            Ws.append(((C @ Q) / (lam + best * lam.sum() / d)[None]) @ Q.T)
        # full fit = pooled moments (equal fold sizes -> average of covariances, ignoring between-fold mean shift)
        S = (mom[0][0][l] + mom[1][0][l]).double() / 2
        C = (mom[0][1][l] + mom[1][1][l]).double() / 2
        lam, Q = torch.linalg.eigh(S)
        lam = lam.clamp_min(0)
        Wf = ((C @ Q) / (lam + best * lam.sum() / d)[None]) @ Q.T
        W_full.append(Wf.float().cpu()); W_A.append(Ws[0].float().cpu()); W_B.append(Ws[1].float().cpu()); C_full.append(C.float().cpu())
        S_full.append(S.float().cpu())
        cond = float(lam.max() / lam.clamp_min(1e-30).min())
        res["layers"].append({"layer": l, "r2_by_alpha": r2, "alpha": best, "r2": r2[best], "cond": cond})
        print(f"layer {l:2d}  alpha {best:g}  cross-fold R2 {r2[best]:.3f}   ({time.time()-t0:.0f}s)", flush=True)
    torch.save({"W": torch.stack(W_full), "WA": torch.stack(W_A), "WB": torch.stack(W_B),
                "C": torch.stack(C_full), "S": torch.stack(S_full)}, os.path.join(out, "regression_lens.pt"))
    json.dump(res, open(os.path.join(out, "fit.json"), "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
