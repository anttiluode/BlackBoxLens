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
