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


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    out = os.path.join(HERE, "swap14b")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    model, tok = load_model(MODEL)
    head = head_weight(model)
    ref_u = ref_means(head, tok)
    clean = evaluate(model, tok, None, None, dev)
    ok = [k for k, v in clean.items() if v["old"] > v["new"]]
    log(f"clean model correct on {len(ok)}/{len(PROMPTS)} prompts: "
        + ", ".join(f"{PROMPTS[k][1]}" for k in ok))
    recs = []
    for lens, layers in (("U", U_LAYERS), ("W", W_LAYERS)):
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
    log("done")


if __name__ == "__main__":
    main()
