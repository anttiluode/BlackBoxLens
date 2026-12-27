"""Three-way steering on live Qwen3-1.7B, equal L2 norm:
  J    v = u J_l                       (J-lens vector, Gurnee et al. baseline)
  HJ   Sigma_l v                       (Haufe pattern of the J-lens vector)
  COV  u Cov(h_{L,t}, h_{l,t})         (Sigma (W^T u) with W the same-position regression: no backprop, no inverse)
  RND  random gaussian                  (control)
Push = alpha * median|h_l| * unit direction, added at the input of block l at every position, greedy decoding.

    python steer.py --pilot      # calibration words only, wide alpha grid
    python steer.py              # test words, alpha grid fixed in PREDICTIONS.md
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
from mq.model_io import load, parts, out_tensor, replace_out  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
T0 = 16
PROMPTS = ["Yesterday I went for a walk and", "The best thing about my job is that",
           "Here is a short story. Once upon a time,", "My favourite memory from childhood is",
           "The news this morning said that", "When I think about the future, I"]
TEST_WORDS = ["ocean", "music", "dog", "fire", "gold", "moon", "coffee", "rain", "horse", "castle", "snow",
              "garden", "train", "guitar", "forest", "bread", "ship", "chess", "apple", "robot", "winter",
              "flower", "mountain", "cat"]
CALIB_WORDS = ["river", "bird", "sun", "book"]
DIRS = ["J", "HJ", "COV", "RND"]
NEW = 32


def word_ids(tok, words):
    out = []
    for w in words:
        ids = tok.encode(" " + w, add_special_tokens=False)
        assert len(ids) == 1, (w, ids)
        out.append(ids[0])
    return out


@torch.no_grad()
def same_position_cov(model, tok, layers_l, n_pass, dev, batch=8):
    """Cov(h_{L,t}, h_{l,t}) for t >= T0 (d x d per layer), and median |h_l| (non-sink positions)."""
    base, layers, emb, _, _ = parts(model)
    d = model.config.hidden_size
    P = passages(tok, n_pass)
    outs = []
    hk = [lay.register_forward_hook(lambda m, i, o: outs.append(out_tensor(o))) for lay in layers]
    ZX = {l: torch.zeros(d, d, device=dev) for l in layers_l}
    sx = {l: torch.zeros(d, device=dev) for l in layers_l}
    sz, n, norms = torch.zeros(d, device=dev), 0, {l: [] for l in layers_l}
    for i in range(0, len(P), batch):
        ids = torch.tensor(P[i:i + batch], device=dev)
        outs.clear()
        e = emb(ids)
        base(inputs_embeds=e, use_cache=False)
        hs = [e] + outs[:-1]
        Z = outs[-1][:, T0:].float().reshape(-1, d)
        for l in layers_l:
            X = hs[l][:, T0:].float().reshape(-1, d)
            ZX[l].addmm_(Z.T, X)
            sx[l] += X.sum(0)
            norms[l].append(X.norm(dim=1).cpu())
        sz += Z.sum(0)
        n += Z.shape[0]
    for h in hk:
        h.remove()
    C = {l: (ZX[l] / n - torch.outer(sz / n, sx[l] / n)).cpu() for l in layers_l}
    med = {l: float(torch.cat(norms[l]).median()) for l in layers_l}
    return C, med


def directions(model, tok, words, l, J, S, C, seed=0, n_ref=2000):
    """Each method's word directions minus that method's mean over a 2000-word reference vocabulary (the
    shared 'say a noun' component, pairwise cos 0.84-0.94 in the pilot), then unit norm."""
    from mq.model_io import pick_words
    _, _, _, norm, head = parts(model)
    ids = word_ids(tok, words)
    ref, _ = pick_words(tok, n_ref)
    g = norm.weight.float()[None]
    U = (head.weight[ids].float() * g).cpu()
    Ur = (head.weight[ref].float() * g).cpu()
    meth = {"J": lambda X: X @ J[l], "HJ": lambda X: (X @ J[l]) @ S[l], "COV": lambda X: X @ C[l]}
    D = {k: f(U) - f(Ur).mean(0, keepdim=True) for k, f in meth.items()}
    gen = torch.Generator().manual_seed(seed + l)
    D["RND"] = torch.randn(len(words), U.shape[1], generator=gen)
    D = {k: x / x.norm(dim=1, keepdim=True) for k, x in D.items()}
    top8 = {k: float((x.pow(2).topk(8, dim=1).values.sum(1)).median()) for k, x in D.items()}
    n = len(words)
    pcos = {k: float(((x @ x.T).sum() - n) / (n * n - n)) for k, x in D.items()}
    return D, ids, {"top8_share": top8, "mean_pairwise_cos": pcos}


class Steer:
    def __init__(self, model, l):
        self.add = None
        self.h = parts(model)[1][l - 1].register_forward_hook(self.hook)

    def hook(self, m, i, o):
        if self.add is None:
            return o
        h = out_tensor(o)
        return replace_out(o, h + self.add[:, None, :].to(h.dtype))

    def remove(self):
        self.h.remove()


@torch.no_grad()
def generate(model, tok, steer, prompts, adds, dev):
    """prompts: list of str (B), adds: (B, d) or None. Returns list of continuations (token id lists)."""
    enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
    steer.add = None if adds is None else adds.to(dev)
    out = model.generate(**enc, max_new_tokens=NEW, do_sample=False, repetition_penalty=1.3,
                         pad_token_id=tok.pad_token_id)
    steer.add = None
    return [o[enc["input_ids"].shape[1]:].tolist() for o in out]


@torch.no_grad()
def nll(model, tok, prompts, conts, dev):
    """Mean per-token NLL of each continuation under the UNSTEERED model."""
    res = []
    for p, c in zip(prompts, conts):
        pi = tok.encode(p, add_special_tokens=False)
        c = [t for t in c if t != tok.pad_token_id] or [tok.pad_token_id]
        x = torch.tensor([pi + c], device=dev)
        lp = torch.log_softmax(model(x).logits[0, len(pi) - 1:-1].float(), -1)
        res.append(float(-lp.gather(1, torch.tensor(c, device=dev)[:, None]).mean()))
    return res


TOPIC_SUFFIX = "\n\nOne word for the topic of this text:"


@torch.no_grad()
def topic_hits(model, tok, prompts, conts_txt, targets, cand_words, dev, batch=24):
    """Semantic hit, judged by the UNSTEERED model: after prompt + continuation + TOPIC_SUFFIX, is the target
    word the most likely next token among the candidate words?  Chance = 1 / len(cand_words)."""
    cids = torch.tensor(word_ids(tok, cand_words), device=dev)
    pad_side = tok.padding_side
    tok.padding_side = "left"
    out = []
    for i in range(0, len(prompts), batch):
        texts = [p + c + TOPIC_SUFFIX for p, c in zip(prompts[i:i + batch], conts_txt[i:i + batch])]
        enc = tok(texts, return_tensors="pt", padding=True).to(dev)
        lg = model(**enc).logits[:, -1].float()[:, cids]
        out += [cand_words[j] for j in lg.argmax(1).tolist()]
    tok.padding_side = pad_side
    return [o == t for o, t in zip(out, targets)]


def distinct(c):
    return len(set(c)) / max(1, len(c))


def run_layer(model, tok, l, words, alphas, J, S, C, med, dev, log, wpb=4):
    D, ids, top8 = directions(model, tok, words, l, J, S, C)
    log(f"layer {l}: median |h| {med:.1f}; top-8-coordinate share of |dir|^2: "
        + ", ".join(f"{k} {v:.3f}" for k, v in top8["top8_share"].items())
        + "; mean pairwise cos between words: "
        + ", ".join(f"{k} {v:.3f}" for k, v in top8["mean_pairwise_cos"].items()))
    steer = Steer(model, l)
    recs = []
    base_conts = generate(model, tok, steer, PROMPTS, None, dev)
    base_nll = nll(model, tok, PROMPTS, base_conts, dev)
    base_txt = [tok.decode(c, skip_special_tokens=True) for c in base_conts]
    log(f"  baseline: distinct {np.median([distinct(c) for c in base_conts]):.2f}, "
        f"hits for any test word {sum(w in t.lower() for w in words for t in base_txt)}")
    t0 = time.time()
    try:
        for dname in DIRS:
            for a in alphas:
                for w0 in range(0, len(words), wpb):
                    ws = list(range(w0, min(len(words), w0 + wpb)))
                    prompts = [p for _ in ws for p in PROMPTS]
                    adds = torch.cat([D[dname][i][None].expand(len(PROMPTS), -1) for i in ws]) * a * med
                    conts = generate(model, tok, steer, prompts, adds, dev)
                    nl = nll(model, tok, prompts, conts, dev)
                    txts = [tok.decode(c, skip_special_tokens=True) for c in conts]
                    tgts = [words[ws[k // len(PROMPTS)]] for k in range(len(conts))]
                    th = topic_hits(model, tok, prompts, txts, tgts, words, dev)
                    for k, (c, x) in enumerate(zip(conts, nl)):
                        wi, pi = ws[k // len(PROMPTS)], k % len(PROMPTS)
                        txt = txts[k]
                        recs.append(dict(layer=l, dir=dname, alpha=a, word=words[wi], prompt=pi,
                                         hit=words[wi] in txt.lower(), topic=th[k], nll=x, dnll=x - base_nll[pi],
                                         distinct=distinct(c), text=txt))
                r = [x for x in recs if x["dir"] == dname and x["alpha"] == a]
                log(f"  {dname:3s} alpha {a:<5g} hit {np.mean([x['hit'] for x in r]):.2f}  "
                    f"topic {np.mean([x['topic'] for x in r]):.2f}  "
                    f"dNLL {np.median([x['dnll'] for x in r]):+.2f}  distinct {np.median([x['distinct'] for x in r]):.2f}  "
                    f"({time.time()-t0:.0f}s)")
    finally:
        steer.remove()
    return recs, dict(base_nll=base_nll, base_text=base_txt, top8=top8, median_norm=med)


def score(recs, dnll_max=1.0, distinct_min=0.5):
    """Per direction: coherent = dNLL <= 1 nat & distinct >= 0.5.
    lexical success = exact word & coherent; semantic success = topic hit & coherent. Best over alpha, each."""
    out = {}
    for d in DIRS:
        by_a = {}
        for a in sorted({x["alpha"] for x in recs}):
            r = [x for x in recs if x["dir"] == d and x["alpha"] == a]
            if r:
                coh = [x["dnll"] <= dnll_max and x["distinct"] >= distinct_min for x in r]
                by_a[a] = dict(lexical=float(np.mean([x["hit"] and c for x, c in zip(r, coh)])),
                               semantic=float(np.mean([x.get("topic", False) and c for x, c in zip(r, coh)])),
                               implicit=float(np.mean([x.get("topic", False) and not x["hit"] and c
                                                       for x, c in zip(r, coh)])),
                               implicit_cond=float(np.mean([x.get("topic", False) for x, c in zip(r, coh)
                                                            if c and not x["hit"]] or [0.0])),
                               hit=float(np.mean([x["hit"] for x in r])),
                               topic=float(np.mean([x.get("topic", False) for x in r])),
                               coherent=float(np.mean(coh)),
                               dnll=float(np.median([x["dnll"] for x in r])),
                               distinct=float(np.median([x["distinct"] for x in r])))
        out[d] = {"by_alpha": by_a}
        for m in ("lexical", "semantic", "implicit"):
            best = max(by_a, key=lambda a: by_a[a][m])
            out[d][f"best_{m}"] = by_a[best][m]
            out[d][f"best_{m}_alpha"] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--layers", default="14,20")
    ap.add_argument("--alphas", default="0.05,0.1,0.2,0.3,0.5,0.75,1")
    ap.add_argument("--cov_passages", type=int, default=512)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    out = os.path.join(HERE, "steer_pilot" if a.pilot else "steer")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    layers_l = [int(x) for x in a.layers.split(",")]
    alphas = [float(x) for x in a.alphas.split(",")]
    words = CALIB_WORDS if a.pilot else TEST_WORDS
    model, tok = load(MODEL, dev, "bfloat16")
    tok.padding_side = "left"
    J = torch.load(os.path.join(MQC2, "runs", "Qwen3-1.7B", "jlens_Qwen3-1.7B_broad_n32.pt")).float()
    S = torch.load(os.path.join(HERE, "runs", "regression_lens.pt"))["S"]
    log(f"steer {time.strftime('%Y-%m-%d %H:%M')} layers {layers_l} alphas {alphas} words {len(words)}")
    C, med = same_position_cov(model, tok, layers_l, 32 if a.pilot else a.cov_passages, dev)
    Cfull = {l: C[l] for l in layers_l}
    allrecs, info = [], {}
    for l in layers_l:
        recs, inf = run_layer(model, tok, l, words, alphas, J, S, Cfull, med[l], dev, log)
        allrecs += recs
        info[l] = inf
        sc = score(recs)
        info[l]["score"] = sc
        log(f"layer {l} best coherent success  lexical: "
            + ", ".join(f"{d} {sc[d]['best_lexical']:.3f} (a {sc[d]['best_lexical_alpha']:g})" for d in DIRS)
            + "  | semantic: "
            + ", ".join(f"{d} {sc[d]['best_semantic']:.3f} (a {sc[d]['best_semantic_alpha']:g})" for d in DIRS))
        json.dump(info, open(os.path.join(out, "summary.json"), "w"), indent=1)
        json.dump(allrecs, open(os.path.join(out, "generations.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
