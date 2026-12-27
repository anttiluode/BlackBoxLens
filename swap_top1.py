"""Post-hoc check after stage 6 (not registered): the paper's top-1 criterion (greedy continuation starts with
a new-answer form) for the registered swap at its best settings, so S5 compares like with like."""
import json, os, sys
import torch
sys.argv.append("--noop")
import swap as S
from swap import PROMPTS, MODEL, Swapper, greedy_starts
from desk import load_model, load_layer, head_weight, ref_means, knob_vector

SETTINGS = [("U", 16, "swap", 16), ("U", 16, "swap", 32), ("U", 20, "swap", 16), ("U", 20, "swap", 32),
            ("U", 24, "swap", 8), ("U", 24, "swap", 16), ("U", 28, "swap", 4), ("U", 28, "swap", 8),
            ("W", 20, "swap", 16), ("W", 20, "swap", 32), ("W", 28, "swap", 4), ("W", 28, "swap", 8),
            ("U", 20, "add", 0.75), ("U", 24, "add", 0.5), ("W", 28, "add", 0.3)]
dev = "cuda"
model, tok = load_model(MODEL)
head = head_weight(model); ref_u = ref_means(head, tok)
ok1, _ = greedy_starts(model, tok, lambda r: None, [p[3] for p in PROMPTS], dev)
idx = [k for k in range(len(PROMPTS)) if ok1[k]]
out = []
for lens, l, mode, x in SETTINGS:
    D = load_layer(MODEL, l, model, tok)
    ln = "u" if lens == "U" else "W"
    Dold = torch.stack([knob_vector(head, tok, D, p[1], ln, ref_u) for p in PROMPTS])
    Dnew = torch.stack([knob_vector(head, tok, D, p[2], ln, ref_u) for p in PROMPTS])
    sw = Swapper(model, l)
    def setter(rows):
        sw.cfg = None if rows is None else (mode, x, Dold[rows].to(dev), Dnew[rows].to(dev), D["mu"].float().to(dev), D["med"])
    top, txt = greedy_starts(model, tok, setter, [p[4] for p in PROMPTS], dev)
    leak = [txt[k].startswith(PROMPTS[k][2].lower()) for k in range(len(PROMPTS))]
    sw.remove()
    r = dict(lens=lens, layer=l, mode=mode, x=x, top1=sum(top[k] for k in idx) / len(idx),
             top1_noleak=sum(top[k] and not leak[k] for k in idx) / len(idx), texts=txt)
    out.append(r)
    print(f"{lens} L{l} {mode} x {x:<5g} top-1 {r['top1']:.2f}  | " + " / ".join(f"{PROMPTS[k][1]}->{txt[k][:14]!r}" for k in (0, 5, 15)), flush=True)
json.dump(dict(n=len(idx), rows=out), open(os.path.join("swap14b", "top1_posthoc.json"), "w"), indent=1)
