"""Stage 4: steer with the forward-only regression lens W (same-position, whitened), the missing link between
stage 2 (W recovers J in late layers) and stage 3 (unwhitened COV steers badly).

    python wsteer.py --fit_only     # fit W, print diagnostics, save steer_w/W.pt
    python wsteer.py                # fit (or load) W, then steer the 24 test words at layers 14 and 20

W_l = Cov(h_{L,t}, h_{l,t}) (Sigma_l + lambda I)^{-1}, t >= 16, ridge alpha by cross-fold prediction error
(2 x 1024 WikiText train passages). Direction for word w: u_w W_l, minus the mean over 2000 reference words, unit
norm. Steering protocol identical to steer.py (same words, prompts, alphas, decoding, scores); J / COV / RND are
taken from the stage-3 run (steer/generations.json), which used the same deterministic greedy setup.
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
import steer as st  # noqa: E402
from bbl import passages  # noqa: E402
from mq.model_io import load, parts, out_tensor, pick_words  # noqa: E402

LAYERS = [14, 20]
ALPHAS_RIDGE = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
T0 = 16


@torch.no_grad()
def moments(model, tok, per_fold, dev, batch=8):
    base, layers, emb, _, _ = parts(model)
    d = model.config.hidden_size
    P = passages(tok, 2 * per_fold)
    folds = [P[0::2], P[1::2]]
    outs = []
    hk = [lay.register_forward_hook(lambda m, i, o: outs.append(out_tensor(o))) for lay in layers]
    acc = []
    shift = None
    for f in range(2):
        a = {l: dict(XX=torch.zeros(d, d, device=dev), ZX=torch.zeros(d, d, device=dev),
                     sx=torch.zeros(d, device=dev)) for l in LAYERS}
        sz, zz, n = torch.zeros(d, device=dev), 0.0, 0
        for i in range(0, len(folds[f]), batch):
            ids = torch.tensor(folds[f][i:i + batch], device=dev)
            outs.clear()
            e = emb(ids)
            base(inputs_embeds=e, use_cache=False)
            hs = [e] + outs[:-1]
            Z = outs[-1][:, T0:].float().reshape(-1, d)
            Xs = {l: hs[l][:, T0:].float().reshape(-1, d) for l in LAYERS}
            if shift is None:
                shift = ({l: Xs[l].mean(0) for l in LAYERS}, Z.mean(0))
            Z = Z - shift[1]
            for l in LAYERS:
                X = Xs[l] - shift[0][l]
                a[l]["XX"].addmm_(X.T, X)
                a[l]["ZX"].addmm_(Z.T, X)
                a[l]["sx"] += X.sum(0)
            sz += Z.sum(0)
            zz += float((Z * Z).sum())
            n += Z.shape[0]
        for l in LAYERS:
            mx, mz = a[l]["sx"] / n, sz / n
            a[l] = dict(S=(a[l]["XX"] / n - torch.outer(mx, mx)).double(),
                        C=(a[l]["ZX"] / n - torch.outer(mz, mx)).double(),
                        czz=zz / n - float((mz * mz).sum()))
        acc.append(a)
    for h in hk:
        h.remove()
    return acc


def ridge(S, C, al):
    d = S.shape[0]
    A = S + al * torch.diagonal(S).sum() / d * torch.eye(d, dtype=S.dtype, device=S.device)
    return torch.cholesky_solve(C.T.contiguous(), torch.linalg.cholesky(A)).T


def fit(acc):
    out = {}
    for l in LAYERS:
        cv = {}
        for al in ALPHAS_RIDGE:
            r2 = []
            for f in range(2):
                W = ridge(acc[f][l]["S"], acc[f][l]["C"], al)
                S2, C2, c2 = acc[1 - f][l]["S"], acc[1 - f][l]["C"], acc[1 - f][l]["czz"]
                mse = c2 - 2 * float((W * C2).sum()) + float(((W @ S2) * W).sum())
                r2.append(1 - mse / c2)
            cv[al] = float(np.mean(r2))
        best = max(cv, key=cv.get)
        S = (acc[0][l]["S"] + acc[1][l]["S"]) / 2
        C = (acc[0][l]["C"] + acc[1][l]["C"]) / 2
        out[l] = dict(W=ridge(S, C, best).float().cpu(), C=C.float().cpu(), alpha=best, cv_r2=cv)
        print(f"layer {l}: ridge alpha {best:g}, cross-fold R2 {cv[best]:.3f}", flush=True)
    return out


def word_dirs(model, tok, words, M, n_ref=2000):
    _, _, _, norm, head = parts(model)
    g = norm.weight.float()[None]
    U = (head.weight[st.word_ids(tok, words)].float() * g).cpu()
    ref, _ = pick_words(tok, n_ref)
    Ur = (head.weight[ref].float() * g).cpu()
    D = U @ M - (Ur @ M).mean(0, keepdim=True)
    return D / D.norm(dim=1, keepdim=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit_only", action="store_true")
    ap.add_argument("--per_fold", type=int, default=1024)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    out = os.path.join(HERE, "steer_w")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    model, tok = load(st.MODEL, dev, "bfloat16")
    tok.padding_side = "left"
    wp = os.path.join(out, "W.pt")
    if os.path.exists(wp):
        Wd = torch.load(wp)
    else:
        t0 = time.time()
        Wd = fit(moments(model, tok, a.per_fold, dev))
        torch.save(Wd, wp)
        log(f"fit done in {time.time()-t0:.0f}s: " + ", ".join(f"layer {l} alpha {Wd[l]['alpha']:g} R2 {Wd[l]['cv_r2'][Wd[l]['alpha']]:.3f}" for l in LAYERS))

    J = torch.load(os.path.join(st.MQC2, "runs", "Qwen3-1.7B", "jlens_Qwen3-1.7B_broad_n32.pt")).float()
    words = st.TEST_WORDS
    diag = {}
    for l in LAYERS:
        W, C = Wd[l]["W"], Wd[l]["C"]
        DW = word_dirs(model, tok, words, W)            # u W: W maps h_l -> h_L, so u W lives in h_l space
        DJ = word_dirs(model, tok, words, J[l])
        DC = word_dirs(model, tok, words, C)
        n = len(words)
        diag[l] = dict(
            cos_W_J=float((DW * DJ).sum(1).median()), cos_W_COV=float((DW * DC).sum(1).median()),
            cos_COV_J=float((DC * DJ).sum(1).median()),
            top8_W=float(DW.pow(2).topk(8, dim=1).values.sum(1).median()),
            pairwise_W=float(((DW @ DW.T).sum() - n) / (n * n - n)))
        log(f"layer {l}: " + ", ".join(f"{k} {v:.3f}" for k, v in diag[l].items()))
    json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=1)
    if a.fit_only:
        return

    # steer with W using steer.py's machinery
    st.DIRS = ["W"]
    st.directions = lambda model_, tok_, words_, l, J_, S_, C_, **k: (
        {"W": word_dirs(model_, tok_, words_, Wd[l]["W"])}, None,
        {"top8_share": {"W": diag[l]["top8_W"]}, "mean_pairwise_cos": {"W": diag[l]["pairwise_W"]}})
    summ = json.load(open(os.path.join(HERE, "steer", "summary.json")))
    med = {l: summ[str(l)]["median_norm"] for l in LAYERS}    # same push scale as stage 3
    alphas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    recs = []
    for l in LAYERS:
        r, _ = st.run_layer(model, tok, l, words, alphas, None, None, None, med[l], dev, log)
        recs += r
        json.dump(recs, open(os.path.join(out, "generations.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
