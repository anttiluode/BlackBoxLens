"""Score PREDICTIONS.md: compare the regression lens (runs/regression_lens.pt) with the J-lens.

    python analyse.py [--pilot]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MQC2 = os.path.join(HERE, "..", "MathematicalQualiaClaude2")
sys.path.insert(0, MQC2)
from mq.model_io import load, readout_vectors, pick_words, parts  # noqa: E402

JDIR = os.path.join(MQC2, "runs", "Qwen3-1.7B")


def mcos(A, B):
    c = (A * B).sum(1) / (A.norm(dim=1) * B.norm(dim=1) + 1e-12)
    return float(c.median())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    run = os.path.join(HERE, "runs_pilot" if a.pilot else "runs")
    R = torch.load(os.path.join(run, "regression_lens.pt"))
    fit = json.load(open(os.path.join(run, "fit.json")))
    H = torch.load(os.path.join(run, "heldout_h.pt")).float()
    J = torch.load(os.path.join(JDIR, "jlens_Qwen3-1.7B_broad_n32.pt")).float()
    JA = torch.load(os.path.join(JDIR, "halfA", "jlens_Qwen3-1.7B_halfA.pt")).float()
    JB = torch.load(os.path.join(JDIR, "halfB", "jlens_Qwen3-1.7B_halfB.pt")).float()
    L = J.shape[0]

    model, tok = load("Qwen/Qwen3-1.7B", "cuda", "bfloat16")
    ids, _ = pick_words(tok, 2000)
    U = readout_vectors(model, ids)
    _, _, _, norm, head = parts(model)
    Ufull = (head.weight.float() * norm.weight.float()[None]).to(torch.bfloat16)  # (V, d) on GPU
    del model
    torch.cuda.empty_cache()

    rows = []
    for l in range(L):
        vJ, vW, vC = U @ J[l], U @ R["W"][l], U @ R["C"][l]
        r = dict(layer=l,
                 agree_WJ=mcos(vW, vJ),
                 ceiling_JAJB=mcos(U @ JA[l], U @ JB[l]),
                 split_WAWB=mcos(U @ R["WA"][l], U @ R["WB"][l]),
                 logit_IJ=mcos(U, vJ),
                 pattern_CJ=mcos(vC, vJ),
                 scale_WJ=float((vW.norm(dim=1) / (vJ.norm(dim=1) + 1e-12)).median()),
                 r2=fit["layers"][l]["r2"], alpha=fit["layers"][l]["alpha"],
                 kurtosis=fit["kurtosis_median"][l])
        # ridge-bias floor (Gemini's trap B): same ridge applied to a perfectly linear target y = J h.
        # Cov(J h, h) = J S, so W_syn = J S (S + lam I)^{-1}; any shortfall from 1 is ridge bias alone.
        if "S" in R:
            S = R["S"][l].double()
            lam, Q = torch.linalg.eigh(S)
            lam = lam.clamp_min(0)
            lamb = r["alpha"] * lam.sum() / S.shape[0]
            Wsyn = (((J[l].double() @ S) @ Q) / (lam + lamb)[None]) @ Q.T
            r["ridge_floor"] = mcos(U @ Wsyn.float(), vJ)
            # Haufe pattern of each J-lens vector: S v (descriptive here; the steering test is separate)
            r["haufe_cos_v_Sv"] = mcos(vJ, vJ @ S.float())
        # readout on held-out activations
        h = H[l].cuda()
        top = {}
        for name, M in [("J", J[l]), ("W", R["W"][l]), ("I", None), ("JA", JA[l]), ("JB", JB[l])]:
            z = h if M is None else h @ M.cuda().T
            z = z / z.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
            lg = z.to(torch.bfloat16) @ Ufull.T
            top[name] = lg.float().topk(10, dim=1).indices.cpu()
        def t1(x, y):
            return float((top[x][:, 0] == top[y][:, 0]).float().mean())
        def t10(x, y):
            return float(np.mean([len(set(p.tolist()) & set(q.tolist())) / 10 for p, q in zip(top[x], top[y])]))
        r.update(top1_WJ=t1("W", "J"), top1_IJ=t1("I", "J"), top1_JAJB=t1("JA", "JB"),
                 top10_WJ=t10("W", "J"), top10_IJ=t10("I", "J"), top10_JAJB=t10("JA", "JB"))
        rows.append(r)
        print(f"l{l:2d} agree W~J {r['agree_WJ']:.3f} (ceil {r['ceiling_JAJB']:.3f}, W split {r['split_WAWB']:.3f}, "
              f"logit {r['logit_IJ']:.3f}, unwhitened {r['pattern_CJ']:.3f}) scale {r['scale_WJ']:.2f} "
              f"R2 {r['r2']:.3f} a {r['alpha']:g} ridge-floor {r.get('ridge_floor', float('nan')):.3f} | top1 W~J {r['top1_WJ']:.2f} I~J {r['top1_IJ']:.2f} "
              f"JA~JB {r['top1_JAJB']:.2f}", flush=True)

    g = lambda k, ls: [rows[l][k] for l in ls]
    P1 = float(np.mean(g("agree_WJ", range(21, 28))))
    P2 = sum(rows[l]["agree_WJ"] > rows[l]["logit_IJ"] for l in range(1, 14))
    P3 = sum(r["agree_WJ"] > r["pattern_CJ"] for r in rows)
    P4a = float(np.mean(g("top1_WJ", range(14, 28))))
    P4b = (float(np.mean(g("top1_WJ", range(1, 14)))), float(np.mean(g("top1_IJ", range(1, 14)))))
    verdict = {
        "P1 mean agree(W,J) layers 21-27 >= 0.90": [P1, P1 >= 0.90],
        "P2 W beats logit lens at >= 11/13 of layers 1-13": [P2, P2 >= 11],
        "P3 W beats unwhitened C at >= 20/28 layers": [P3, P3 >= 20],
        "P4 top1(W,J) mean layers 14-27 >= 0.50 and layers 1-13 above logit lens": [
            [P4a, *P4b], P4a >= 0.50 and P4b[0] > P4b[1]],
    }
    for k, v in verdict.items():
        print(k, "->", v)
    json.dump({"rows": rows, "verdict": verdict}, open(os.path.join(run, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
