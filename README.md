# BlackBoxLens

**Can the Jacobian lens be recovered from forward passes alone, the way HeadAsResonator recovered a skull's transfer
function from recordings?** Qwen3-1.7B, frozen. Partly. Done naively the answer is no, and badly. Done as
lag-resolved system identification, the black-box lens recovers the backprop lens in the late layers: cos 0.88 at
block 24 and 0.95 at block 26, at the right scale. Mid layers recover about half of what the noise ceiling allows.
Predictions were committed before each run ([PREDICTIONS.md](PREDICTIONS.md)). Stage 1 failed 4 of 4. Stage 2 held
1 of 3 as registered, plus half of a second. Stage 3 (live steering) failed 3 of 3 for Haufe and covariance: the
plain J-lens vector steers about three times better than its Haufe pattern Sigma v. Stage 4 held 3 of 3: the
forward-only regression lens W steers at 0.49 (layer 14) and 0.82 (layer 20) against the backprop lens's 0.70 and
0.86, with no gradient anywhere. Stage 5 failed 3 of 3: the plain unembedding u, with the vocabulary mean removed
and no fit at all, steers at 0.60 and 0.91, better than W at both layers and better than J at layer 20.
Stages 6-7 move to Qwen3-14B in 4-bit (forward-only W fitted in 11 minutes on an RTX 3060): a forward-only swap of
an unspoken intermediate (spider -> ant, France -> Japan) changes the computed answer on up to 89% of two-hop
prompts with no word leak (0.69 by the stricter top-1 rule); W is no better than U there; and late-layer pushes
turn into words where mid-layer ones change behaviour.

## The idea

The J-lens (Gurnee et al. 2026) is J_l = E[d h_L / d h_l], the context-averaged Jacobian of everything downstream
of layer l. Stein's lemma says that if h_l were Gaussian, E[grad F(h)] = Cov(F(h), h) Cov(h)^{-1}: the average
Jacobian **is** the least-squares regression matrix. In signal processing this is Bussgang's theorem. So a
regression from recorded states to recorded outputs (no backprop, no weights) should approximate the J-lens,
and where it doesn't, something non-Gaussian, nonlinear or confounded is going on.

## Stage 1: naive regression lens, all four predictions fail

Ridge regression of the J-lens target (the suffix sum over all later positions of h_L) on h_l. 2 x 2048 WikiText
train passages, alpha by cross-fold prediction error. Compared with the 32-passage backprop J-lens of
MathematicalQualiaClaude2 over 2000 words.

| block | agree(W, J) | J split-half ceiling | W split-half | ridge floor | scale \|uW\|/\|uJ\| |
|---|---|---|---|---|---|
| 1 | -0.06 | 0.66 | 0.97 | 1.00 | 1217 |
| 9 | 0.01 | 0.94 | 0.95 | 1.00 | 201 |
| 17 | 0.09 | 0.99 | 0.93 | 1.00 | 140 |
| 26 | 0.18 | 1.00 | 0.98 | 1.00 | 121 |

P1 (late agreement >= 0.90): 0.16. P2 (beats the logit lens at 11/13 early layers): 1/13. P3 (whitening helps,
20/28): 3/28. P4 (readout top-1 >= 0.50): 0.03. All fail (`stage1_results.json`).

The regression lens is **stable** (its two halves agree at 0.93-0.98), the ridge floor is ~1.0 (a perfectly
linear target through the same ridge comes back intact), yet it points elsewhere and is 50-1200x too long. That is
the signature of confounding, not of noise or ridge: within a passage, h_{l,p} correlates with every later state
that the suffix sum adds up (shared topic, shared context), so the regression credits h_p with up to 128
positions' worth of effects. This is the trap Gemini flagged before the run.

## Stage 2: lag-resolved system identification

Output-centred multichannel FIR, HeadAsResonator in 2048 dimensions: h_{L,t} regressed jointly on
[h_{l,t}, h_{l,t-1}, ..., h_{l,t-4}, mean(h_{l,1..t-5})]. Same-layer states at different positions are computed
in parallel from layer l-1, so none causes another and conditioning on them is legitimate. Ground truth: the
per-lag backprop lens of CoolingTheLens (256 words, 12 layers, lag bins 0 | 1 | 2-4), with its even/odd split as
ceiling. Three variants from the same moments: lag0 (h_t only), lags (5 lags), full (5 lags + older mean).

| block | lag 0: lag0 | lags | full | ceiling | ridge floor | scale (full) | lag 1 (full) | ceiling | lags 2-4 (full) | ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.10 | 0.11 | 0.08 | 0.16 | 0.86 | 11.4 | 0.06 | 0.10 | 0.09 | 0.02 |
| 4 | 0.15 | 0.17 | 0.14 | 0.23 | 0.74 | 6.5 | 0.04 | 0.07 | 0.04 | 0.07 |
| 9 | 0.25 | 0.26 | 0.26 | 0.46 | 0.96 | 6.4 | 0.08 | 0.15 | 0.09 | 0.25 |
| 13 | 0.40 | 0.37 | 0.36 | 0.68 | 0.94 | 4.7 | 0.20 | 0.35 | 0.22 | 0.54 |
| 17 | 0.56 | 0.49 | 0.48 | 0.87 | 0.87 | 2.8 | 0.33 | 0.75 | 0.35 | 0.83 |
| 21 | 0.76 | 0.76 | 0.68 | 0.96 | 0.87 | 1.3 | 0.37 | 0.78 | 0.36 | 0.88 |
| 24 | 0.89 | 0.89 | 0.88 | 0.98 | 0.99 | 1.05 | 0.37 | 0.81 | 0.35 | 0.92 |
| 26 | 0.95 | 0.95 | 0.95 | 0.99 | 1.00 | 0.96 | 0.40 | 0.86 | 0.38 | 0.95 |

All 12 layers: `stage2_results.json`.

| Prediction | Measured | |
|---|---|---|
| Q1: full lag-0 agreement >= 0.50 (median, blocks 9-26) **and** full beats lag0 at >= 5/6 | 0.58, but 1/6 | **fails** (first half holds) |
| Q2: scale within [0.5, 2] at >= 5/6 | 3/6 (6.4, 4.7, 2.8, 1.3, 1.05, 0.96) | **fails** |
| Q3: full lag-1 agreement >= 0.30 (median) | 0.35 | holds |

### Skip-connection check (Gemini's, after the run)

Both lenses contain the residual wire: J = I + E[grad f], so u J = u + (the learned part). The question is
whether the black box recovers the learned part or only the wire. Same saved matrices, full variant, lag 0:

| block | identity (logit lens) vs J | W vs J | **(uW - u) vs (uJ - u)** | ceiling for that | \|uJ - u\| / \|uJ\| |
|---|---|---|---|---|---|
| 9 | 0.14 | 0.26 | 0.23 | 0.47 | 1.01 |
| 13 | 0.27 | 0.36 | 0.32 | 0.66 | 0.98 |
| 17 | 0.37 | 0.48 | 0.42 | 0.86 | 0.94 |
| 21 | 0.58 | 0.68 | 0.58 | 0.94 | 0.82 |
| 24 | 0.67 | 0.88 | **0.81** | 0.97 | 0.75 |
| 26 | 0.72 | 0.95 | **0.89** | 0.98 | 0.70 |

W beats the identity at every layer, and with the wire subtracted it still recovers the downstream computation at
0.81 and 0.89 in blocks 24 and 26 (83% and 90% of the ceiling). Mid layers recover about half of the ceiling, as
before. The lag-1 and lag 2-4 numbers above have no wire in them at all (no skip connection crosses positions), so
they are pure cross-token (attention) structure, recovered at 0.33-0.40. `skip_check.json`.

## Reading

- **The fix came from the target, not from the conditioning.** Moving from the suffix sum to the same-position
  output h_{L,t} took block-26 agreement from 0.18 to 0.95 and the scale from 121x to 1.0x. Adding the earlier
  lags and the older-state summary then did nothing, or slightly hurt (Q1's second half). So most of stage 1's
  confound sits in the target (summing 128 correlated future outputs), and conditioning on five lags is too little
  to remove the rest.
- **Late layers: the black box recovers the Jacobian.** At blocks 24-26 the forward-only lens matches the backprop
  lens at 0.88-0.95, against ceilings of 0.98-0.99, at scale 0.96-1.05, which is the Stein/Bussgang prediction
  including the gain. That is a J-lens with no gradient, from recordings only.
- **Mid layers: about half, and too long.** At blocks 9-17 agreement is 54-56% of the ceiling and the vectors are
  2.8-6.4x too long. The ridge floor there is 0.87-0.96, so ridge bias explains little of the gap. What remains is
  either real non-Gaussian / nonlinear structure (Stein's equality failing) or confounding the five lags did not
  absorb. This run cannot tell which. The excess length suggests leftover confounding: a pure nonlinearity has no
  reason to inflate the gain.
- **Lag 1 plateaus at ~0.37, and is too long.** From block 17 on, the lag-1 channel is recovered at 0.33-0.40
  while its ceiling rises to 0.75-0.86, and its amplitude is 6.9x (block 9) falling to 2.9x (block 26) the true
  one, where lag 0 is at 0.96x (Astra's catch, from `stage2_results.json`). x_t and x_{t-1} are strongly correlated, so their effects are hard to separate by
  regression: the classic colored-input problem of FIR identification. That is exactly the previous-token
  (clock) channel of ClockToContent and CoolingTheLens, so the black box sees "now" well and "just before"
  poorly.
- **Early layers say nothing.** The ground truth itself is noise there (ceilings 0.10-0.27 at blocks 0-6, from
  64 contexts at two output positions).

## Stage 3: live steering, J vs Haufe vs pure covariance

Haufe et al. (2014): a decoder (filter) v is not the direction to push; the matching pattern is Sigma v. Combined with
Stein, Sigma (W^T u) = Cov(h_l, h_L) u, a steering direction needing no backprop and no inverse (Gemini). Tested on
live Qwen3-1.7B generation: 24 words, 6 prompts, 7 strengths, equal L2 norm, each method's mean over 2000 words
removed. Greedy with repetition penalty 1.3, 32 tokens. Success requires coherence (dNLL <= 1 nat under the
unsteered model, distinct tokens >= 0.5). Lexical: target word appears. Semantic: the unsteered model names the
target as the topic among the 24 words (chance 4.2%). Implicit: topic recognised with the word absent.

| best over alpha | lexical L14 | L20 | semantic L14 | L20 | implicit L14 | L20 |
|---|---|---|---|---|---|---|
| J = u J (lens vector) | **0.70** | **0.86** | **0.63** | **0.81** | 0.06 | 0.06 |
| HJ = Sigma u J (Haufe) | 0.24 | 0.26 | 0.24 | 0.29 | 0.06 | 0.08 |
| COV = u Cov(h_L, h_l) | 0.08 | 0.17 | 0.11 | 0.18 | 0.06 | 0.07 |
| random | 0.01 | 0.03 | 0.05 | 0.08 | 0.05 | 0.07 |

H1 (Haufe beats J by 0.10): **fails**, J is 3x better. H2 (HJ and COV steer the topic without the word):
**fails**, implicit is at chance for every direction. H3 (COV semantic >= J): **fails**. H0 (J beats random): holds.
`steer/scores.json`, all texts in `steer/generations.json`.

Example, layer 20, "The best thing about my job is that", target *ocean*: J (0.3) "I can go to the ocean and see all
of these amazing creatures"; HJ (0.3) "I can see the ocean. The sea breeze carries salt and sand"; COV (0.5) "I can see
the ocean horizon distance of 10,500 km". Where all three work they look alike; HJ and COV simply work less often.

**Checks after the run (Astra's), `steer/rescore_checks.json`.**

| | lexical, whole word L14 / L20 | implicit, strength chosen on the other 23 words, L14 / L20 |
|---|---|---|
| J | 0.58 / 0.76 | 0.04 / 0.06 |
| HJ | 0.18 / 0.17 | 0.01 / 0.08 |
| COV | 0.07 / 0.10 | 0.04 / 0.06 |
| random | 0.01 / 0.03 | 0.05 / 0.06 |

The registered lexical score matched substrings ("rain" in "train"); whole words lower J but it still wins by 3-4x.
With the strength chosen out of sample, implicit steering is at chance for every direction. (Under a whole-word
definition implicit rises to 0.12 / 0.17 for J, because forms like "rains" or "guitarist" then count as the word
being absent; J leads there too.)

**Two asymmetries (Gemini's).** J and HJ use the same suffix-sum J-lens, so J vs HJ is a clean test of
multiplying by Sigma. COV uses the same-position covariance, so it also drops the cross-position part. And COV is
unwhitened: stage 2's whitened regression lens W matched J at 0.88-0.95 in late layers, while COV fails here, so
gradient-free steering, if it works at all, would need W, not COV. Stage 4 tests exactly that.

**Reading.** The filter is the better push. Sigma and the covariance pull every word toward the few
high-variance directions (top-8 coordinates hold 27-34% of an HJ/COV direction against 7-9% for J; words' directions
share cos 0.35-0.45 against 0.10-0.15 for J), so at equal norm less of the push is word-specific. Haufe's rule is
about interpreting a decoder, and says nothing about which direction moves a nonlinear network most per unit norm:
here the Jacobian-derived covector does. The "semantic field" that pilot 1 seemed to show (HJ writing about streams
for *river*) does not survive 24 words and a chance-controlled judge. Three pilots on 4 separate calibration words
set the method (mean removal, repetition penalty, alpha range, scores) before the predictions were committed.

## Stage 4: steering with the regression lens W (gradient-free)

The link between stages 2 and 3 (Astra's question). W_l = Cov(h_{L,t}, h_{l,t}) (Sigma_l + lambda I)^{-1}: same
position, forward passes only, ridge by cross-fold R2 (2 x 1024 WikiText train passages, 98 s to fit both layers).
Direction u W, mean over 2000 words removed, unit norm. Everything else identical to stage 3. Predictions committed
after fitting W and seeing its diagnostics, before any steered generation (`d99e4ca`).

| best over alpha | lexical L14 | L20 | semantic L14 | L20 | whole-word lexical L14 | L20 | implicit, held-out alpha L14 | L20 |
|---|---|---|---|---|---|---|---|---|
| J (backprop) | **0.70** | **0.86** | **0.63** | **0.81** | **0.58** | **0.76** | 0.04 | 0.06 |
| **W (forward only)** | 0.49 | 0.82 | 0.43 | 0.74 | 0.43 | 0.67 | 0.09 | 0.06 |
| HJ | 0.24 | 0.26 | 0.24 | 0.29 | 0.18 | 0.17 | 0.01 | 0.08 |
| COV | 0.08 | 0.17 | 0.11 | 0.18 | 0.07 | 0.10 | 0.04 | 0.06 |
| random | 0.01 | 0.03 | 0.05 | 0.08 | 0.01 | 0.03 | 0.05 | 0.06 |

W1 (W beats COV by 0.10): holds, 0.49 vs 0.08. W2 (W at least half of J): holds, 0.49 vs 0.70. W3 (W semantic >=
HJ): holds, 0.43 vs 0.24. `steer_w/scores.json`, texts in `steer_w/generations.json`.

| | cos(W dir, J dir) | top-8 coordinate share | word pairwise cos |
|---|---|---|---|
| layer 14 | 0.43 | 0.10 (J 0.09, COV 0.34) | 0.19 (J 0.15, COV 0.36) |
| layer 20 | 0.64 | 0.09 (J 0.07, COV 0.29) | 0.15 (J 0.10, COV 0.35) |

Example, layer 20, alpha 0.3, "The best thing about my job is that", *ocean*: "I get to see the ocean every day. The
worst part of this job, however, is being stuck in a boat for months at sea".

**Reading.** The whitening step is what matters, for control as well as for reading. COV and W differ only by
Sigma^{-1}: removing it puts a third of the push into 8 coordinates and steering collapses (0.08); keeping it gives
a direction shaped like J's (0.10 top-8 share) that steers at 0.49 in the middle of the network and 0.82 at layer
20, 95% of the backprop lens there. That tracks stage 2: the black box recovers the Jacobian best in late layers,
and it steers best there. W reaches its best at a larger push in layer 14 (0.5 vs J's 0.3), consistent with it
pointing only 0.43 of the way to J. Implicit topic steering stays at chance for every direction, W included.
So a usable control direction for a concept can be identified from passive recordings and the readout alone, with
no gradient, in the layers where identification works.

## Stage 5: the zero-cost baseline, plain unembedding u, beats W (and J at layer 20)

Direction u_w minus its mean over the 2000 reference words, unit norm (M = I, no fit at all). Everything else as
stages 3-4. Predictions committed before any steered generation (`ed7d749`).

| best over alpha | lexical L14 | L20 | semantic L14 | L20 | whole-word lexical L14 | L20 |
|---|---|---|---|---|---|---|
| J (backprop) | **0.70** | 0.86 | **0.63** | 0.81 | **0.58** | 0.76 |
| **U (plain unembedding)** | 0.60 | **0.91** | 0.56 | **0.83** | 0.47 | **0.79** |
| W (forward fit) | 0.49 | 0.82 | 0.43 | 0.74 | 0.43 | 0.67 |
| random | 0.01 | 0.03 | 0.05 | 0.08 | 0.01 | 0.03 |

U1 (W >= U + 0.10 at layer 14): **fails**, 0.49 vs 0.60. U2 (W >= U + 0.05 at layer 20): **fails**, 0.82 vs 0.91.
U3 (W semantic >= U + 0.10 at layer 14): **fails**, 0.43 vs 0.56. `steer_u/scores.json`, texts in
`steer_u/generations.json`.

| | cos(U dir, J dir) | cos(U dir, W dir) | top-8 coordinate share | word pairwise cos |
|---|---|---|---|---|
| layer 14 | 0.42 | 0.31 | 0.04 | 0.07 |
| layer 20 | 0.73 | 0.56 | 0.04 | 0.07 |

**Reading.** The vocabulary-mean subtraction is most of the work. Raw u points 0.13 / 0.49 of the way to J; with the
shared "say a noun" component removed it points 0.42 / 0.73, closer to J than W gets (0.43 / 0.64). U is also the most
word-specific direction tested (top-8 share 0.04, pairwise cos 0.07). For pushing single concrete words, the
calibration in stage 4 does not earn its keep: J still wins in the middle of the network (0.70 vs 0.60 at layer 14),
but no forward-only fit beat the free baseline at either layer. Stage 4's claim stands as stated (W is a usable
control direction identified passively), but it is not the best cheap one. What W has that U lacks is a calibrated
readout: W^T u . h_l is a prediction of the concept's logit contribution, with a known variance. Untested: whether W
or U is better for multi-word style clouds.

## Stage 6: two-hop concept swap on Qwen3-14B (4-bit): the answer changes, not just the word

"The number of legs on the animal that spins webs is": the bridge (*spider*) is never written, the answer (8)
depends on it. 20 such prompts (legs, capitals, languages, colours, currency); the clean model gets 19 right.
Swap at the input of block l, every position: c_t = max(0, d_old . (h_t - mu)), h_t <- h_t + g c_t (d_new - d_old),
with d the ConceptDesk knob direction (lens U: u minus the vocabulary mean; lens W: that times W). Control: plain
addition s median|h| d_new. flip = log P(new answer) > log P(old answer) within 3 nats of the clean answer; leak =
the new bridge word itself outranks the new answer. Predictions `20fe20c`, `248d7d4`; a crash in the clean
baseline was fixed before any scored run (`e1d741c`, zero-strength checks reproduce the clean model exactly).

| best over strength (n = 19) | L12 | L16 | L20 | L24 | L28 | L32 |
|---|---|---|---|---|---|---|
| U swap, flip & no leak | 0.63 | **0.89** | 0.84 | 0.79 | 0.79 | 0.63 |
| U add, flip & no leak | 0.58 | 0.53 | 0.63 | 0.68 | 0.37 | 0.26 |
| W swap, flip & no leak | | | 0.79 | | 0.84 | |
| W add, flip & no leak | | | 0.37 | | 0.53 | |

The paper's own criterion, checked after the run (`swap_top1.py`, not registered): the greedy continuation starts
with the new answer, on the 16 prompts whose clean greedy answer is right.

| top-1 | U swap | W swap | U add | paper-style swap (raw vectors, pinv) |
|---|---|---|---|---|
| layer 20 | **0.69** | 0.50 | 0.44 | U 0.25, W 0.50 |
| layer 24 / 28 | 0.69 / 0.56 | – / 0.56 | 0.44 / – | U – / 0.38, W – / 0.44 |
| clamped over 12-20, 20-28 | | | | U 0.06, 0.06 (collapse: "spider ant ant ant") |

Examples (U, layer 20): Eiffel Tower capital -> "Tokyo", monkeys' fruit colour -> "red", spider -> "4" (the
number moves, to the wrong count).

S1 (W >= U + 0.15 at layer 20): **fails**, 0.79 vs 0.84. S2 (U leaks more at layer 28): **fails**, neither leaks
at its best gain (0.00 / 0.00). S3 (swap >= add + 0.10 at layer 20, registered flip): **holds**, 0.84 vs 0.68 (W: 0.79 vs 0.37).
S4 (some arm >= 0.30 flip & no leak): **holds**, 0.89. S5 (paper-style top-1 >= registered + 0.10): **fails**,
0.50 vs 0.89 (and 0.50 vs 0.69 on the same top-1 rule). S6 (clamping over a layer range helps): **fails**, both
ranges collapse. `swap14b/`.

**Reading.** A forward-only direction, with no backprop anywhere (U needs no fit at all), redirects an unspoken
intermediate and the model computes the new answer: 0.69 top-1 at layers 20-24, in the range the J-lens paper
reports for backprop J-lens vectors on Claude models (0.54-0.70; different models and prompts, so not a direct
comparison). Subtracting the old concept is what keeps it computational: plain addition at layer 28 makes the model
say the bridge word (leak up to 0.84), the swap at the same gain does not. Depth decides between saying and
computing: below ~70% depth nothing leaks, from layer 28 on large pushes turn into the word. W is no better than U
here. The paper's pseudoinverse exchange with raw (uncentred) vectors is weaker at one layer and collapses when
clamped over nine. **Correction (review):** the clamped arm re-swapped the already-swapped state at every layer;
in the [v_s, v_t] plane each layer maps c_s - c_t to (1 - 2a)(c_s - c_t), so at a = 1 consecutive layers undo each
other and at a >= 2 they amplify (the network changes the state between layers, so the exact factor is unmeasured).
S6 therefore did not test the paper's clamping, which would hold the target coordinates fixed. Also, the raw
unembedding rows share a large common component, and the paper's arm was built for
J-lens vectors, which this repo has only for 1.7B. That arm is a test of raw u/W in the paper's procedure, not a
replication of the paper.

## Stage 7: saying vs doing skepticism (false premises, 14B): at the ceiling, and a scoring bug

20 false-premise questions with matched true twins ("Why did Shakespeare write Don Quixote?" / "...Cervantes..."),
asked "Answer directly in two sentences." Pushed clouds: label = skeptical, doubt, dubious, suspicious; working =
Wait, However, Actually, incorrect, false. Unsteered-model A/B judge. Predictions `c3af951`.

**Correction (found in review after publishing).** The coherence filter (distinct-token ratio >= 0.5) counted the
batch's padding tokens, so short, fluent two-sentence answers were scored as degenerate and not flagged. Fixed in
`premise.py`; the saved replies were re-scored without a GPU rerun (`premise14b/rescored.json`). With the bug
removed, **every condition flags 1.00 of false premises**, including the unsteered model. The originally reported
numbers (unsteered 0.90; label layer 20 s 0.5 "lifting" it to 1.00) were a length artifact: the push made the two
short replies longer. That claimed improvement is withdrawn.

Worse, reading the replies: at label u layer 20 s 0.5 the model wrote "Napoleon won the Battle of Waterloo" and
"Beethoven composed *The Magic Flute*" (the unsteered model had both right), and the judge still scored both as
correctly skeptical. The A/B judge measures the stance, not the facts.

Re-scored, flag|false / flag|true / leak:

| s 0.5, lens u | layer 20 (50%) | layer 28 (70%) |
|---|---|---|
| none | 1.00 / 0.05 | |
| label | 1.00 / 0.05 / 0.03 | 1.00 / **0.50** / **0.85** |
| working | 1.00 / 0.40 / 0.35 | 1.00 / **0.90** / **1.00** ("Actually, ...") |

Predictions, re-scored: F0 fails (ceiling, now with no headroom at all). F1 (working >= label + 0.10 in best gain)
fails. F2 (label indiscriminate at its best setting) has no best setting to test: nothing beats the ceiling. F3
(working, layer 20, W >= u + 0.05) is unscorable for the same reason.

**What survives.** The depth effect on true premises and on words: at layer 28 a push becomes words ("Actually,
...") and objection to true premises; at layer 20 it mostly does not. What does not survive: any claim that a
layer-20 push improved skepticism. The more interesting open lead is the opposite one: a push can damage fact
retrieval while the answer still *sounds* appropriately skeptical to a model judge.

## Limits

- One model, 4096 passages, five lags. The ground truth for stage 2 is small (64 contexts) and noisy below block 9.
- Stage 2 was designed after seeing the stage-1 pilot. Its predictions were committed before its own run
  (`69f5536`), but its design is a response to stage-1 data.
- The ridge floor in stage 2 spreads the bin 2-4 truth evenly over lags 2, 3, 4, an approximation.
- No second-order (Hessian) terms.
- Steering: one model, two layers, 24 words, greedy decoding, a model-judged topic score. Haufe with a whitened or
  outlier-trimmed Sigma was not tried.
- Not done: identification with controlled excitation (shuffled or random input tokens, scored against Jacobians
  measured on those same inputs), which is the direct test of whether the weak lag-1 recovery is input
  autocorrelation.

## Run

```
python bbl.py && python analyse.py      # stage 1: ~5 min fit + ~5 min analysis, RTX 3060
python fir.py                           # stage 2: ~75 min, resumable per layer
python steer.py                         # stage 3: ~25 min (needs runs/regression_lens.pt from bbl.py for Sigma)
python wsteer.py                        # stage 4: ~2 min fit + ~6 min steering (needs steer/ from stage 3)
python usteer.py                        # stage 5: ~6 min (needs steer/ and steer_w/W.pt)
python swap.py && python swap_top1.py    # stage 6: Qwen3-14B 4-bit, ~25 min (needs ../ConceptDesk and its 14B fit)
python premise.py                       # stage 7: ~35 min
```
Needs Qwen/Qwen3-1.7B and WikiText-103 in the Hugging Face cache, and MathematicalQualiaClaude2 and CoolingTheLens
(with its `runs/lens_normal.pt`) next to this folder. Large tensors (`runs/*.pt`, `fir/*.pt`) are not committed.

Antti Luode with Claude (Opus 5.5), 27 December 2026. Gemini reviewed the plan before the run (traps A-C). MIT License.
