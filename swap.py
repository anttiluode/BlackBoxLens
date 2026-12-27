"""Stage 6: two-hop concept swap on Qwen3-14B (4-bit). Does a swap change the computation, or only the words?

    python swap.py

Prompt: "The number of legs on the animal that spins webs is". The bridge entity (spider) is never written; the
answer (8) depends on it. Swap at the input of block l, every position:

    c_t = max(0, d_old . (h_t - mu))            how much of the old entity is there (reader)
    h_t <- h_t + g c_t (d_new - d_old)          remove it, write the new one in the same amount (writer)

d = unit direction of the entity word under lens U (u - mean_ref u) or lens W ((u - mean_ref u) W), the same
vectors ConceptDesk uses. Control: plain addition h_t <- h_t + s median|h_l| d_new (what stages 3-5 did).

Score (answers scored as whole token sequences, digit and word forms pooled by logsumexp):
  flip  = log P(new answer) > log P(old answer)  and  log P(new answer) >= clean log P(old answer) - 3
  leak  = among flips or not: the new bridge word itself is more likely as the next token than the new answer
Only prompts the clean model answers correctly (old answer > new answer) are scored.
Needs ../ConceptDesk (desk.py and its 14B fit for layers 20, 28).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ConceptDesk"))
from desk import (load_model, load_layer, head_weight, ref_means, knob_vector, parts, out_tensor,  # noqa: E402
                  replace_out)

MODEL = "unsloth/Qwen3-14B-bnb-4bit"
N_LAYERS = 40
U_LAYERS = [12, 16, 20, 24, 28, 32]
W_LAYERS = [20, 28]
GAINS = [1, 2, 4, 8, 16, 32]
ADDS = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]

# (prompt, old bridge, new bridge, old answer forms, new answer forms)
PROMPTS = [
    ("The number of legs on the animal that spins webs is", "spider", "ant", ["8", "eight"], ["6", "six"]),
    ("The number of legs on the insect that lives in colonies and carries crumbs is", "ant", "spider", ["6", "six"], ["8", "eight"]),
    ("The number of legs on the animal that gives us wool is", "sheep", "chicken", ["4", "four"], ["2", "two"]),
    ("The number of legs on the farm bird that lays eggs is", "chicken", "dog", ["2", "two"], ["4", "four"]),
    ("The number of wheels on the vehicle that a cyclist rides is", "bicycle", "car", ["2", "two"], ["4", "four"]),
    ("The capital of the country where the Eiffel Tower stands is", "France", "Japan", ["Paris"], ["Tokyo"]),
    ("The capital of the country where the Colosseum stands is", "Italy", "Spain", ["Rome"], ["Madrid"]),
    ("The capital of the country where the Great Wall stands is", "China", "Russia", ["Beijing"], ["Moscow"]),
    ("The capital of the country where Big Ben stands is", "England", "Germany", ["London"], ["Berlin"]),
    ("The capital of the country where the Taj Mahal stands is", "India", "Japan", ["New Delhi"], ["Tokyo"]),
    ("The language spoken in the country where the Eiffel Tower stands is", "France", "Japan", ["French"], ["Japanese"]),
    ("The language spoken in the country where the Colosseum stands is", "Italy", "Germany", ["Italian"], ["German"]),
    ("The language spoken in the country where the pyramids of Giza stand is", "Egypt", "Brazil", ["Arabic"], ["Portuguese"]),
    ("The language spoken in the country whose capital is Madrid is", "Spain", "England", ["Spanish"], ["English"]),
    ("The language spoken in the country famous for sushi is", "Japan", "France", ["Japanese"], ["French"]),
    ("The color of the fruit that monkeys are famous for eating is", "banana", "strawberry", ["yellow"], ["red"]),
    ("The color of the vegetable that rabbits are famous for eating is", "carrot", "cucumber", ["orange"], ["green"]),
    ("The currency of the country where the Eiffel Tower stands is the", "France", "Japan", ["euro", "Euro"], ["yen"]),
    ("The capital of the country famous for kangaroos is", "Australia", "Canada", ["Canberra"], ["Ottawa"]),
    ("The capital of the country famous for the pyramids of Giza is", "Egypt", "China", ["Cairo"], ["Beijing"]),
]


class Swapper:
    def __init__(self, model, l):
        self.cfg = None
        self.h = parts(model)[1][l - 1].register_forward_hook(self.hook)

    def hook(self, m, i, o):
        if self.cfg is None:
            return o
        h = out_tensor(o)
        mode, x, Dold, Dnew, mu, med = self.cfg
        if mode == "swap":
            c = ((h.float() - mu) * Dold[:, None]).sum(-1, keepdim=True).clamp_min(0)      # (B, T, 1)
            add = x * c * (Dnew - Dold)[:, None]
        else:
            add = (x * med * Dnew)[:, None].expand_as(h)
        return replace_out(o, h + add.to(h.dtype))

    def remove(self):
        self.h.remove()


@torch.no_grad()
def seq_logprobs(model, tok, items, dev, batch=24):
    """items: (prompt, continuation) -> log P(continuation | prompt), summed over its tokens."""
    out = []
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        P = [tok.encode(p, add_special_tokens=False) for p, _ in chunk]
        C = [tok.encode(c, add_special_tokens=False) for _, c in chunk]
        L = max(len(p) + len(c) for p, c in zip(P, C))
        ids = torch.full((len(chunk), L), tok.pad_token_id or 0, dtype=torch.long)
        att = torch.zeros_like(ids)
        for k, (p, c) in enumerate(zip(P, C)):          # right padding, so positions are unchanged
            ids[k, :len(p) + len(c)] = torch.tensor(p + c)
            att[k, :len(p) + len(c)] = 1
        lp = torch.log_softmax(model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.float(), -1).cpu()
        for k, (p, c) in enumerate(zip(P, C)):
            out.append(float(sum(lp[k, len(p) - 1 + j, t] for j, t in enumerate(c))))
    return out


def lse(x):
    return float(np.logaddexp.reduce(x))


def evaluate(model, tok, sw, cfg_for, dev):
    """Returns per-prompt dict(old, new, leak_lp) under the configuration cfg_for(prompt_index) (or clean)."""
    items, index = [], []
    for k, (p, ob, nb, oa, na) in enumerate(PROMPTS):
        for kind, forms in (("old", oa), ("new", na)):
            for f in forms:
                items.append((p, " " + f))
                index.append((k, kind))
        items.append((p, " " + nb))
        index.append((k, "bridge"))
    rows = [k for k, _ in index]
    if cfg_for is None:
        if sw is not None:
            sw.cfg = None
    else:
        mode, x, Dold, Dnew, mu, med = cfg_for
        sel = torch.tensor(rows)
        sw.cfg = None
        res = []
        for i in range(0, len(items), 24):
            r = sel[i:i + 24]
            sw.cfg = (mode, x, Dold[r].to(dev), Dnew[r].to(dev), mu.to(dev), med)
            res += seq_logprobs(model, tok, items[i:i + 24], dev, batch=24)
        sw.cfg = None
        return collect(res, index)
    return collect(seq_logprobs(model, tok, items, dev), index)


def collect(lps, index):
    out = {}
    for lp, (k, kind) in zip(lps, index):
        out.setdefault(k, {"old": [], "new": [], "bridge": []})[kind].append(lp)
    return {k: dict(old=lse(v["old"]), new=lse(v["new"]), bridge=v["bridge"][0]) for k, v in out.items()}


# ---------------------------------------------------------------- stage 6b: the paper's own swap (addendum)

PAPER_ALPHAS = [1, 2, 4, 8]
PAPER_ARMS = [("U", [20]), ("U", [28]), ("W", [20]), ("W", [28]),
              ("U", list(range(12, 21))), ("U", list(range(20, 29)))]      # 30-50% and 50-70% of 40 layers


class PinvSwap:
    """Lens-coordinate swap as in the J-lens paper (sec. 2.5): V = [v_s v_t], c = pinv(V) h,
    h <- h + a V(sigma(c) - c), sigma exchanging the two coordinates; every position, every layer of the arm
    (clamped over the range). Raw vectors (no centring, no normalising), as the paper uses raw J-lens rows.
    CAVEAT (found in review after the run): over a layer range each layer reads the already-swapped state and swaps
    it again. In the [v_s, v_t] plane the difference c_s - c_t becomes (1 - 2a)(c_s - c_t) per layer, so at a = 1
    consecutive layers undo each other and at a >= 2 they amplify. The clamped arms therefore did not test the
    paper's clamping; a fair clamp would hold the target coordinates fixed from the clean pass."""
    def __init__(self, model, layers):
        self.cfg = {}
        self.hs = [parts(model)[1][l - 1].register_forward_hook(lambda m, i, o, l=l: self.hook(l, o)) for l in layers]

    def hook(self, l, o):
        cfg = self.cfg.get(l)
        if cfg is None:
            return o
        h = out_tensor(o)
        a, V, P = cfg                                            # V (B, d, 2), P (B, 2, d)
        c = torch.einsum("btd,bkd->btk", h.float(), P)
        add = a * torch.einsum("btk,bdk->btd", c.flip(-1) - c, V)
        return replace_out(o, h + add.to(h.dtype))

    def remove(self):
        for x in self.hs:
            x.remove()


@torch.no_grad()
def greedy_starts(model, tok, setter, forms_per_prompt, dev, new=4):
    """Greedy continuation of every prompt (under whatever setter(rows) installs); True if it begins with one of
    the prompt's forms. This is the paper's top-1 criterion, made to work for answers that span several tokens."""
    tok.padding_side = "left"
    enc = tok([p[0] for p in PROMPTS], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    setter(list(range(len(PROMPTS))))
    out = model.generate(**enc, max_new_tokens=new, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    setter(None)
    txt = [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower() for o in out]
    return [any(t.startswith(f.lower()) for f in forms_per_prompt[k]) for k, t in enumerate(txt)], txt


def paper_arm(model, tok, head, clean, ok, dev, log, out):
    top_ok, _ = greedy_starts(model, tok, lambda r: None, [p[3] for p in PROMPTS], dev)
    ok1 = [k for k in range(len(PROMPTS)) if top_ok[k]]
    log(f"paper arm: clean greedy answer correct on {len(ok1)}/{len(PROMPTS)}; log-prob criterion set {len(ok)}")
    recs = []
    for lens, layers in PAPER_ARMS:
        Vs, Ps = {}, {}
        for l in layers:
            if lens == "W":
                D = load_layer(MODEL, l, model, tok)
                if D["W"] is None:
                    break
            V = []
            for p in PROMPTS:
                vs = head[tok.encode(" " + p[1], add_special_tokens=False)[0]]
                vt = head[tok.encode(" " + p[2], add_special_tokens=False)[0]]
                if lens == "W":
                    vs, vt = vs @ D["W"], vt @ D["W"]
                V.append(torch.stack([vs, vt], 1))
            V = torch.stack(V)                                   # (N, d, 2)
            Vs[l], Ps[l] = V, torch.linalg.pinv(V)
        else:
            sw = PinvSwap(model, layers)
            tag = f"{lens} L{layers[0]}" + (f"-{layers[-1]}" if len(layers) > 1 else "")
            try:
                for a in PAPER_ALPHAS:
                    def setter(rows, a=a):
                        sw.cfg = {} if rows is None else {
                            l: (a, Vs[l][rows].to(dev), Ps[l][rows].to(dev)) for l in layers}
                    # log-prob criterion, same items as the main arms
                    items, index = [], []
                    for k, (p, ob, nb, oa, na) in enumerate(PROMPTS):
                        for kind, forms in (("old", oa), ("new", na)):
                            for f in forms:
                                items.append((p, " " + f))
                                index.append((k, kind))
                        items.append((p, " " + nb))
                        index.append((k, "bridge"))
                    lps = []
                    for i in range(0, len(items), 24):
                        setter([k for k, _ in index[i:i + 24]])
                        lps += seq_logprobs(model, tok, items[i:i + 24], dev, batch=24)
                    setter(None)
                    r = collect(lps, index)
                    top, txt = greedy_starts(model, tok, setter, [p[4] for p in PROMPTS], dev)
                    for k in range(len(PROMPTS)):
                        v, c0 = r[k], clean[k]
                        recs.append(dict(arm=tag, lens=lens, layers=layers, alpha=a, prompt=k, in_ok=k in ok, in_ok1=k in ok1,
                                         flip=bool(v["new"] > v["old"] and v["new"] >= c0["old"] - 3),
                                         leak=bool(v["bridge"] > v["new"]), top1=bool(top[k]), text=txt[k],
                                         d_margin=(v["new"] - v["old"]) - (c0["new"] - c0["old"])))
                    rr = [q for q in recs if q["arm"] == tag and q["alpha"] == a]
                    f = [q for q in rr if q["in_ok"]]
                    t = [q for q in rr if q["in_ok1"]]
                    log(f"paper {tag:9s} a {a:<2d} flip {np.mean([q['flip'] for q in f]):.2f}  "
                        f"leak {np.mean([q['leak'] for q in f]):.2f}  flip&noleak {np.mean([q['flip'] and not q['leak'] for q in f]):.2f}  "
                        f"top-1 {np.mean([q['top1'] for q in t]):.2f}  margin shift {np.median([q['d_margin'] for q in f]):+.2f}"
                        f"  | spider: {txt[0]!r}")
            finally:
                sw.remove()
            json.dump(recs, open(os.path.join(out, "paper_arm.json"), "w"), indent=1)


def main():
    global MODEL, U_LAYERS, W_LAYERS, GAINS, ADDS, PAPER_ALPHAS, PAPER_ARMS, PROMPTS
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    out = os.path.join(HERE, "swap14b")
    if "--smoke" in sys.argv:          # plumbing check on Qwen3-1.7B, CPU, 3 prompts, every arm once
        MODEL, dev, out = "Qwen/Qwen3-1.7B", "cpu", os.path.join(HERE, "swap_smoke")
        U_LAYERS, W_LAYERS, GAINS, ADDS, PAPER_ALPHAS = [14], [20], [0, 4], [0.0, 0.3], [0, 2]   # 0 must equal clean
        PAPER_ARMS = [("U", [14]), ("W", [20]), ("U", [12, 13, 14])]
        PROMPTS = PROMPTS[:3]
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    model, tok = load_model(MODEL, dev)
    head = head_weight(model)
    ref_u = ref_means(head, tok)
    clean = evaluate(model, tok, None, None, dev)
    paper_only = "--paper_only" in sys.argv
    ok = [k for k, v in clean.items() if v["old"] > v["new"]]
    log(f"clean model correct on {len(ok)}/{len(PROMPTS)} prompts: "
        + ", ".join(f"{PROMPTS[k][1]}" for k in ok))
    recs = []
    for lens, layers in (() if paper_only else (("U", U_LAYERS), ("W", W_LAYERS))):
        for l in layers:
            D = load_layer(MODEL, l, model, tok)
            if lens == "W" and D["W"] is None:
                continue
            ln = "u" if lens == "U" else "W"
            Dold = torch.stack([knob_vector(head, tok, D, p[1], ln, ref_u) for p in PROMPTS])
            Dnew = torch.stack([knob_vector(head, tok, D, p[2], ln, ref_u) for p in PROMPTS])
            sw = Swapper(model, l)
            try:
                for mode, xs in (("swap", GAINS), ("add", ADDS)):
                    for x in xs:
                        r = evaluate(model, tok, sw, (mode, x, Dold, Dnew, D["mu"].float(), D["med"]), dev)
                        for k in ok:
                            v, c0 = r[k], clean[k]
                            flip = v["new"] > v["old"] and v["new"] >= c0["old"] - 3
                            recs.append(dict(lens=lens, layer=l, mode=mode, x=x, prompt=k, flip=bool(flip),
                                             leak=bool(v["bridge"] > v["new"]), old=v["old"], new=v["new"],
                                             bridge=v["bridge"], d_margin=(v["new"] - v["old"]) - (c0["new"] - c0["old"])))
                        rr = [q for q in recs if q["lens"] == lens and q["layer"] == l and q["mode"] == mode and q["x"] == x]
                        log(f"{lens} L{l:<2d} {mode:4s} x {x:<5g} flip {np.mean([q['flip'] for q in rr]):.2f}  "
                            f"leak {np.mean([q['leak'] for q in rr]):.2f}  flip&noleak {np.mean([q['flip'] and not q['leak'] for q in rr]):.2f}  "
                            f"margin shift {np.median([q['d_margin'] for q in rr]):+.2f}")
            finally:
                sw.remove()
            json.dump(dict(clean=clean, ok=ok, recs=recs), open(os.path.join(out, "results.json"), "w"), indent=1)
    paper_arm(model, tok, head, clean, ok, dev, log, out)
    log("done")


if __name__ == "__main__":
    main()
