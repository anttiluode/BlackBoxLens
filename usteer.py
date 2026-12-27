"""Stage 5: the zero-cost baseline. Steer with the plain unembedding u (M = I, the logit-lens vector).

    python usteer.py

Direction for word w: u_w minus the mean over 2000 reference words, unit norm. Protocol identical to steer.py /
wsteer.py (words, prompts, alphas, push scale, decoding, scores). Scores for J / W / HJ / COV / RND are the
stage-3 and stage-4 runs.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import steer as st  # noqa: E402
import wsteer as ws  # noqa: E402
from mq.model_io import load, parts  # noqa: E402

LAYERS = [14, 20]


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    out = os.path.join(HERE, "steer_u")
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "a", encoding="utf-8")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    model, tok = load(st.MODEL, dev, "bfloat16")
    tok.padding_side = "left"
    d = model.config.hidden_size
    I = torch.eye(d)
    Wd = torch.load(os.path.join(HERE, "steer_w", "W.pt"))
    J = torch.load(os.path.join(st.MQC2, "runs", "Qwen3-1.7B", "jlens_Qwen3-1.7B_broad_n32.pt")).float()
    words = st.TEST_WORDS
    diag = {}
    for l in LAYERS:
        DU = ws.word_dirs(model, tok, words, I)
        DJ = ws.word_dirs(model, tok, words, J[l])
        DW = ws.word_dirs(model, tok, words, Wd[l]["W"])
        n = len(words)
        diag[l] = dict(cos_U_J=float((DU * DJ).sum(1).median()), cos_U_W=float((DU * DW).sum(1).median()),
                       top8_U=float(DU.pow(2).topk(8, dim=1).values.sum(1).median()),
                       pairwise_U=float(((DU @ DU.T).sum() - n) / (n * n - n)))
        log(f"layer {l}: " + ", ".join(f"{k} {v:.3f}" for k, v in diag[l].items()))
    json.dump(diag, open(os.path.join(out, "diagnostics.json"), "w"), indent=1)

    st.DIRS = ["U"]
    st.directions = lambda model_, tok_, words_, l, J_, S_, C_, **k: (
        {"U": ws.word_dirs(model_, tok_, words_, I)}, None,
        {"top8_share": {"U": diag[l]["top8_U"]}, "mean_pairwise_cos": {"U": diag[l]["pairwise_U"]}})
    summ = json.load(open(os.path.join(HERE, "steer", "summary.json")))
    alphas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
    recs, scores = [], {}
    for l in LAYERS:
        r, _ = st.run_layer(model, tok, l, words, alphas, None, None, None, summ[str(l)]["median_norm"], dev, log)
        recs += r
        scores[l] = st.score(r)
        json.dump(recs, open(os.path.join(out, "generations.json"), "w"), indent=1)
        json.dump(scores, open(os.path.join(out, "scores.json"), "w"), indent=1)
        s = scores[l]["U"]
        log(f"layer {l} U best: lexical {s['best_lexical']:.3f} (a {s['best_lexical_alpha']:g}), "
            f"semantic {s['best_semantic']:.3f}, implicit {s['best_implicit']:.3f}")
    log("done")


if __name__ == "__main__":
    main()
