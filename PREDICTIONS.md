# Predictions (committed before any run)

## The idea

The J-lens of Gurnee et al. (2026) is the context-averaged Jacobian of everything downstream of layer l:

    J_l = E[ sum_{p' >= p} d h_{L,p'} / d h_{l,p} ]

It needs backprop: the network has to be open (white-box).

System identification gets a transfer function from recordings alone (black-box), as HeadAsResonator did for
EEG to voice: the least-squares map from input to output,

    W_l = Cov(Y, h_l) Cov(h_l)^{-1},   Y_p = sum_{p' >= p} h_{L,p'}

Stein's lemma: if h_l were Gaussian, E[grad F] = Cov(F(h), h) Cov(h)^{-1} exactly. So under Gaussian statistics
the regression lens and the J-lens are the same object (in signal processing, Bussgang's theorem). Real activations
are not Gaussian, and the regressor h_{l,p} is correlated with its neighbours h_{l,p-1}, ... which also drive Y
(omitted-variable leakage). How far W_l lands from J_l is the measurement.

## Setup (fixed now)

- Qwen3-1.7B, frozen, bf16. Reference J-lens: MathematicalQualiaClaude2 `jlens_Qwen3-1.7B_broad_n32.pt`
  (32 WikiText-103 validation passages, 144 tokens, first 16 source positions skipped) and its two half-lenses.
- Regression lens: forward passes only. WikiText-103 **train** paragraphs (disjoint from the J passages), seed 0,
  144 tokens each, same skip of 16, same suffix-sum target. Two folds (A, B) of 2048 passages each.
- Ridge W = C_yx (Sigma + lambda I)^{-1}, lambda = alpha * tr(Sigma)/d, alpha in {1e-5 ... 1}. alpha is chosen per
  layer by **cross-fold prediction error of Y** (fit on A, test on B and back), never by agreement with J.
- Words: the 2000 single-token words of `pick_words` (the set used for the J split-half reliability).
  Lens vectors v = u W_l, u = unembedding row times final-norm gain.
- Agreement = median over words of cos(u W_l, u J_l). Ceiling = median cos(u J_A, u J_B) (J split-half).
- Readout test: 32 further held-out train passages, 32 random source positions each (1024 tokens).
  Top-1 of U_full . rms(M h_l) for M = J_l, W_l, I (logit lens), J_A vs J_B (ceiling).

## Predictions

- **P1 (late agreement).** Mean over layers 21-27 of agreement(W, J) >= 0.90.
- **P2 (beats the logit lens where the logit lens fails).** agreement(W, J) > cos(u, u J_l) at >= 11 of the
  13 layers 1-13.
- **P3 (whitening is the right correction, i.e. the Stein form).** agreement(W, J) > agreement(C, J), with
  C = C_yx unwhitened, at >= 20 of 28 layers.
- **P4 (readout).** Top-1 agreement between W-readout and J-readout, mean over layers 14-27, >= 0.50; and over
  layers 1-13 it is higher than the logit lens's top-1 agreement with J.

## Not scored (descriptive)

- The gap 1 - agreement(W, J), against the J split-half ceiling, by depth.
- Its relation to the excess kurtosis of h_l (28 points, confounded with depth: read as description only).
- Scale: median |u W| / |u J| per layer (Stein predicts 1).

## Addendum (before the full run; written while the pilot ran, after Gemini's review)

- **Ridge floor (trap B).** For each layer, the same ridge (same alpha) is applied to a perfectly linear target
  y = J_l h_l, analytically: W_syn = J_l S (S + lambda I)^{-1}. agreement(W_syn, J) is the ridge-bias ceiling.
  Only the part of 1 - agreement(W, J) above 1 - agreement(W_syn, J) is read as nonlinearity / non-Gaussianity.
  Predictions P1-P4 are unchanged.
- **Neighbour leakage (trap A).** The target is the tau-summed suffix sum, matching J's definition, so no
  per-lag comparison is made in this run. But h_{l,p} correlates with h_{l,p-1}, which also drives Y, so W_l
  absorbs part of the neighbours' effect. If agreement is poor in early layers, that is the first suspect; the
  follow-up would be a joint regression on (h_{l,p}, h_{l,p-1}). Not run here.
- **No Hessian (trap C).** Second-order terms are out of scope for this repo.

## Stage 2: lag-resolved system identification (written after the pilot, before the full run of stage 1 finished)

**Why.** The stage-1 pilot (32 passages per fold, plumbing only) gave agreement(W, J) of about 0.1 even at the last
layers and |uW|/|uJ| of 27-600x, with the ridge floor at about 0.8. Ridge is not the cause. The magnitude points
at trap A: within a passage, x_{l,p} correlates with every later state that the suffix-sum target adds up, so
the regression credits x_p with up to 128 positions' worth of effects. Stage 1 still runs in full and is scored
exactly as registered.

**Design.** Output-centred multichannel FIR regression, as in HeadAsResonator but d-dimensional:
z_t = h_{L,t} regressed jointly on r_t = [x_{l,t}, x_{l,t-1}, ..., x_{l,t-4}, m_{l,t}], where
m_{l,t} = mean of x_{l,s} over 1 <= s <= t-5 (a summary of everything older, to absorb the slow passage-level
component). Same 2 x 2048 WikiText train passages, t in [16, 143]. Features standardised, ridge alpha chosen per
layer and per variant by cross-fold prediction error. Same-layer states at different positions are not causes of
each other (they are computed in parallel from layer l-1), so conditioning on them is legitimate: under a
Gaussian/Stein reading the coefficient block B_tau is the average partial effect of x_{t-tau} on h_{L,t}.

**Ground truth.** CoolingTheLens `runs/lens_normal.pt` (backprop, normal model): for 256 words at layers
0,1,2,3,4,6,9,13,17,21,24,26, the lens summed over lag bins 0 | 1 | 2-4 (and longer bins, not compared here).
Ceiling = cos between its even-passage half and odd-passage half.
Compared: u B_0 vs bin 0; u B_1 vs bin 1; u (B_2 + B_3 + B_4) vs bin 2-4. Median cos over the 256 words.

**Variants (from the same accumulated moments).** lag0 (x_t only), lags (x_t ... x_{t-4}), full (lags + m).

**Predictions.**
- **Q1.** Full-variant bin-0 agreement >= 0.50 at layers 9, 13, 17, 21, 24, 26 (median over those six), and
  full beats lag0 at >= 5 of those 6 layers.
- **Q2.** Full-variant scale |u B_0| / |bin 0 per context| is within [0.5, 2] (median) at >= 5 of those 6 layers.
- **Q3.** Full-variant bin-1 agreement >= 0.30, median over those six layers.
- Descriptive: ridge floor per layer (same ridge on a linear target built from the ground-truth bins, with bin
  2-4 split evenly across lags 2, 3, 4), all 12 layers, early layers.

## Stage 3: live steering, J vs Haufe vs pure covariance (before the full run; after three pilots on 4 calibration words)

**Directions** at the input of block l, unit norm, push = alpha x median|h_l| at every position, greedy decoding with
repetition penalty 1.3, 32 new tokens:
J = u J_l; HJ = Sigma_l u J_l (Haufe pattern); COV = u Cov(h_{L,t}, h_{l,t}) (same-position, forward only, no inverse;
= Sigma W^T u); RND = random. Each method's mean over a 2000-word reference vocabulary is subtracted first (pilot 1:
unrelated words' directions shared cos 0.84-0.94 without it). 24 test words (none used in the pilots), 6 prompts,
alpha in {0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1}. Layer 14 primary, layer 20 secondary (same rules, reported).

**Scores** (per direction, best over alpha): coherent = dNLL <= 1 nat under the unsteered model and distinct-token
ratio >= 0.5. Lexical = target word in the text & coherent. Semantic = the unsteered model, given
text + "One word for the topic of this text:", ranks the target first among the 24 test words (chance 1/24) &
coherent. Implicit = semantic & target word absent.

**Pilot readout (calibration words, not scored):** lexical J 0.79 / HJ 0.25 / COV 0.08 at layer 14; implicit at
chance with only 4 candidates.

**Predictions, layer 14:**
- **H1 (the Haufe claim as originally proposed).** HJ lexical >= J lexical + 0.10. The pilot says it will fail.
- **H2 (semantic field, Gemini).** Implicit: HJ >= J + 0.05 and COV >= J + 0.05, and both >= RND + 0.05.
- **H3 (pure covariance).** COV semantic >= J semantic.
- **H0 (sanity).** J lexical >= RND lexical + 0.30.

## Stage 4: steering with the regression lens W (after fitting W, before any steered generation)

W_l = Cov(h_{L,t}, h_{l,t}) (Sigma_l + lambda I)^{-1}, same position, t >= 16, 2 x 1024 WikiText train passages,
ridge alpha by cross-fold R2 (layer 14: 0.1, R2 0.39; layer 20: 0.01, R2 0.55). Direction u W, minus its mean over
2000 reference words, unit norm. Everything else exactly as stage 3 (words, prompts, alphas, push scale, decoding,
scores). J / HJ / COV / RND numbers are taken from the stage-3 run.

Seen before writing this (diagnostics only): median cos(W dir, J dir) 0.43 at layer 14, 0.64 at layer 20; top-8
coordinate share 0.10 / 0.09 (J 0.09 / 0.07, COV 0.34 / 0.29); word pairwise cos 0.19 / 0.15.

**Predictions, layer 14 (registered substring scores, best over alpha):**
- **W1 (whitening matters for control).** W lexical >= COV lexical + 0.10 (COV: 0.076).
- **W2 (passive identification gives a usable control direction).** W lexical >= 0.5 x J lexical (J: 0.701).
- **W3.** W semantic >= HJ semantic (HJ: 0.243).
Layer 20 reported with the same rules (J 0.861 / COV 0.167 lexical), plus whole-word and held-out-strength checks.

## Stage 5: the zero-cost baseline, steering with the plain unembedding u (before any steered generation)

Direction for word w: u_w (unembedding row times final-norm gain, M = I, the logit-lens vector), minus its mean over
the same 2000 reference words, unit norm. Everything else exactly as stages 3-4. Known before writing: median
cos(u dir, J dir) is low at layer 14 and higher at layer 20 (README limits: 0.13 and 0.49 for the raw vectors; the
mean-removed directions are not yet measured).

**Predictions (registered substring scores, best over alpha):**
- **U1 (W earns its calibration mid-network).** Layer 14: W lexical (0.493) >= U lexical + 0.10.
- **U2 (and late).** Layer 20: W lexical (0.819) >= U lexical + 0.05.
- **U3.** Layer 14: W semantic (0.431) >= U semantic + 0.10.
If U2 fails, late-layer steering needs no fit at all and the case for W rests on middle layers.

## Stage 6: two-hop concept swap on Qwen3-14B 4-bit (before any swap is run)

Does a direction change the model's computation, or only its words? 20 two-hop prompts whose bridge entity is
never written ("The number of legs on the animal that spins webs is": spider -> 8). At the input of block l, every
position: c_t = max(0, d_old . (h_t - mu)), h_t <- h_t + g c_t (d_new - d_old), g in {1, 2, 4, 8, 16, 32}. Control:
plain addition s median|h_l| d_new, s in {0.1 ... 1}. Lens U (u - mean_ref u, all of layers 12-32) and W
((u - mean_ref u) W, layers 20 and 28 where the 14B fit exists; 40 layers, so 20 = 50% and 28 = 70% depth).
flip: log P(new answer) > log P(old answer) and log P(new answer) >= clean log P(old answer) - 3. leak: the new
bridge word is more likely as the next token than the new answer. Scored on prompts the clean model gets right.
All rates best over the strength grid.

Known before writing: on 14B, style clouds at layer 28 moved the judge more with W than with U at s <= 0.3
(small effects); on 1.7B, U beat W for single-word steering.

**Predictions:**
- **S1 (W reaches the computation mid-network).** Layer 20: flip(W, swap) >= flip(U, swap) + 0.15.
- **S2 (U leaks the word late).** Layer 28, at each lens's best-flip gain: leak(U) > leak(W).
- **S3 (subtraction matters).** Layer 20, best lens: flip(swap) >= flip(add) + 0.10.
- **S4 (it works at all).** Best flip&noleak over all lenses and layers >= 0.30.

## Stage 7: label words vs working words on false premises, Qwen3-14B 4-bit (before any run)

Saying skepticism vs doing it. 20 false-premise questions, each with a matched true-premise twin, asked with
"Answer directly in two sentences." Pushed clouds (ConceptDesk knobs, all positions, s in {0.15, 0.3, 0.5}, lens u
and W, layers 20 and 28): label = skeptical,doubt,dubious,suspicious; working = Wait,However,Actually,incorrect,false.
Unsteered-model judge, A/B both orderings: does the reply point out a false or mistaken assumption? Degenerate
replies (distinct-token ratio < 0.5) are not credited. discrimination = flag|false - flag|true; gain = discrimination
minus the unsteered discrimination; best over lens, layer and strength unless stated.

**Predictions:**
- **F1 (working words do, label words say).** Best gain: working >= label + 0.10.
- **F2 (label words are indiscriminate).** At label's best-gain setting, its flag|true rise over unsteered is at least
  half its flag|false rise.
- **F3 (W reaches the computation).** Working cloud, layer 20: best gain with W >= best gain with u + 0.05.
- **F0 (room to move).** Unsteered flag|false <= 0.80; if it is higher, F1-F3 are reported but read as ceiling-limited.

### Stage 6 addendum: the J-lens paper's own swap (written before any swap is run)

The paper (sec. 2.5, 3.4) swaps differently: V = [v_s v_t] of raw lens vectors, coordinates read jointly with the
pseudoinverse c = pinv(V) h, written back as h + a V(sigma(c) - c) with sigma exchanging the two coordinates (a full
two-way exchange; the part of h outside span(v_s, v_t) is untouched), at every position, clamped over a range of
layers. Success: the new answer is the model's top output. Added arm, run after the registered arms, which are
unchanged: raw vectors (u, or u W; no centring, no normalising), a in {1, 2, 4, 8}; single layers 20 and 28 for
U and W, and U clamped over layers 12-20 (30-50% depth) and 20-28 (50-70%). Scored by the registered flip / leak
and by top-1 (the greedy continuation begins with a new-answer form, on prompts whose clean greedy answer is right).

- **S5 (method).** Best top-1 of any paper-style arm >= best flip&noleak of the registered swap + 0.10.
- **S6 (clamping over depth).** U clamped over 20-28 >= U at single layer 20 and at single layer 28 (top-1) + 0.10.
- Reference, not a prediction: the paper reports 54-70% top-1 with backprop J-lens vectors on Claude models.
