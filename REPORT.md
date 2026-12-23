# Uplift Modeling on the Criteo Incrementality Dataset

**Findings report** · T-learner baseline, Qini evaluation, a decile diagnostic
that contradicts the headline metric, and a neural network comparison.

For setup and how to run the code, see [README.md](README.md).

---

## Summary

A T-learner built on Criteo's 14M-row randomized ad experiment scores an **AUUC
of 1,275 against 72 for random targeting** — a result that looks strong enough
to stop at.

The decile diagnostic shows it should not be trusted as an uplift ranking.
Roughly 70% of all measured incremental conversions sit in the top decile, the
middle eight deciles contribute almost nothing, and the **bottom decile — where
the model is most confident the ads are harmful — is the second-best performing
group in reality**. The model is separating users who might convert at all from
users who essentially never do. That is conversion propensity, not
incrementality, and the two coincide here only because the relative treatment
effect happens to be roughly constant across the population.

Clipping extreme probabilities raised AUUC to 1,362 and shrank the bottom-decile
inversion, but did not improve the decile ordering (section 4).

The practical consequence: a targeting rule built on this model's ordering
would be beaten by one that simply targets its top *and bottom* deciles.

A neural network (TARNet) on the same test set scored an **AUUC of 1,858** and
largely removed the inversion (section 4). This is a single run.

---

## 1. Why uplift modeling

A conventional response model ranks users by `P(convert)`. Spending against
that ranking wastes budget on people who would have converted with no ad at
all. Uplift modeling estimates the causal effect per user instead:

```
uplift(x) = P(convert | x, treated) − P(convert | x, control)
```

Only the incremental share of conversions is attributable to spend, so this is
the quantity that determines marginal return on ad budget. It is estimable here
only because Criteo ran a genuine randomized holdout rather than an
observational comparison.

### What the ranking is worth

Targeting value comes from concentration: if incremental conversions are spread
evenly across users, no ranking helps, and if they concentrate, a good ranking
captures most of them from a fraction of the spend.

Holding cost per user targeted at *c*, cost per incremental conversion is:

```
cost per incremental conversion = (users targeted × c) / incremental conversions
```

| Policy | Users targeted | Cost per incremental conversion |
| --- | --- | --- |
| Top 10% by predicted uplift | 419,387 | 167·*c* |
| Everyone | 4,193,878 | 1,172·*c* |

So the top-decile rule is about **7× more efficient per incremental
conversion** than blanket targeting. That number is real. Section 4 explains
why it is also not evidence that the model ranks uplift well.

---

## 2. Data and experimental design

[Criteo Uplift Prediction v2.1](https://huggingface.co/datasets/criteo/criteo-uplift)
— 13,979,592 rows from randomized incrementality tests, where a random group
was withheld from ad exposure.

| Field | Role |
| --- | --- |
| `f0`–`f11` | Anonymized user features |
| `treatment` | 1 = eligible for ads (85%), 0 = randomized holdout (15%) |
| `visit` | Outcome — 4.70% base rate |
| `conversion` | Outcome — 0.29% base rate (modeled here) |
| `exposure` | Whether an ad was actually seen — **excluded** |

**Two leakage controls.** `exposure` is realized after treatment assignment and
is downstream of the outcome process; including it as a feature inflates every
metric. And v2.1 is used rather than the original release, which had a separate
leak allowing features to identify the advertiser — advertisers differed in
incrementality, so models trained on it looked better than they were.

**Randomization holds.** Standardized mean differences between treated and
control land under 0.05 on all twelve features (max |SMD| = 0.0488), well
inside the conventional 0.1 threshold. With 14M rows, differences this small
can still be statistically significant while being practically irrelevant. The
groups are comparable, so a simple difference in means is a valid causal
estimate.

### Average treatment effect

| Outcome | Treated | Control | Absolute | Relative |
| --- | --- | --- | --- | --- |
| `visit` | 4.854% | 3.820% | +1.034 pp | +27.1% |
| `conversion` | 0.309% | 0.194% | **+0.115 pp** | **+59.4%** |

Both p < 0.001. The tension that defines this problem is in that last row: a
**large relative** effect on a **tiny absolute** base. Ads nearly double the
conversion rate, but the rate itself is 0.29%, so per-user effects are
measured against enormous noise.

---

## 3. Method

**Split.** 70/30, stratified on `treatment × outcome` so both halves preserve
the treatment ratio and the positive rate. 9,785,714 train / 4,193,878 test.

**Estimator — T-learner.** Two LightGBM classifiers, one fit on treated rows
and one on control, with predicted uplift as the difference of their predicted
probabilities. Chosen as the baseline because it is the most transparent uplift
estimator: when it fails, the failure is attributable to one of the two models.

**Evaluation — Qini curve and AUUC.** Standard classification metrics are
invalid for uplift, because the per-user ground truth is unobservable: no user
is both treated and controlled. The Qini curve sidesteps this by comparing
cumulative treated and control conversions as the population is targeted
best-first.

One implementation note worth recording. The textbook Qini scales cumulative
control conversions by a *running* treated/control ratio, which is unstable
across the first few thousand rows where the control count is near zero and
produced visible artifacts in early runs. This implementation scales by the
**global** ratio instead. Both converge to the same endpoint; the running
variant is retained behind `ratio="running"` for comparison. The two differ by
under 12% in AUUC here (1,128 running vs 1,275 global), so the choice does not
drive the conclusions.

---

## 4. Results

| Metric | Value |
| --- | --- |
| T-learner AUUC | 1,275.4 |
| Random-targeting AUUC | 72.4 |
| Total incremental conversions (test) | 4,105 |

Taken alone, that is a 17× improvement over random and a clean portfolio
result. The decile table is where it comes apart.

### Decile diagnostic

Actual treated-minus-control gap measured inside each decile of *predicted*
uplift. A well-ordered model steps down monotonically from decile 0 to 9.

| Decile | Mean predicted | Treated rate | Control rate | Actual uplift | Incremental |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | +0.01167 | 2.145% | 1.452% | **+0.693 pp** | 2,510 |
| 1 | +0.00064 | 0.173% | 0.096% | +0.077 pp | 274 |
| 2 | +0.00015 | 0.062% | 0.033% | +0.029 pp | 103 |
| 3 | +0.00008 | 0.024% | 0.025% | −0.001 pp | −4 |
| 4 | +0.00006 | 0.016% | 0.011% | +0.005 pp | 18 |
| 5 | +0.00004 | 0.009% | 0.003% | +0.006 pp | 22 |
| 6 | +0.00004 | 0.007% | 0.003% | +0.004 pp | 15 |
| 7 | +0.00003 | 0.006% | 0.005% | +0.001 pp | 4 |
| 8 | +0.00002 | 0.011% | 0.005% | +0.007 pp | 23 |
| 9 | **−0.00268** | 0.604% | 0.431% | **+0.172 pp** | **614** |

### Three problems

**The bottom decile is inverted.** Decile 9 holds the users the model is most
confident the ads *harm* — mean predicted uplift −0.0027. It delivers 614
incremental conversions, more than deciles 1 through 8 combined.

**The signal lives at both extremes.** Deciles 0 and 9 together account for
3,124 incremental conversions, **87% of the decile-measured total**, sitting at
opposite ends of the predicted score. Deciles 1–8 contribute 455 between them.

**The middle is a propensity split, not an uplift ranking.** Look at the
control-rate column. Deciles 0 and 9 sit at 1.45% and 0.43%, both far above the
0.29% population base rate. Deciles 1–8 sit between 0.003% and 0.025%, far
below it. The model has learned to identify users with any meaningful
conversion probability — and within that group, the *sign* of its uplift
prediction is unreliable.

This is consistent with the prediction distribution. The interquartile range of
predicted uplift is 0.00003 to 0.00014, a band narrower than the noise floor at
a 0.29% base rate, while the extremes run from −0.779 to +0.709 — values seven
times the entire population ATE, on an outcome whose true average effect is
0.115 pp.

### What this does to targeting

Cumulative incremental conversions as the targeted fraction grows, derived from
the decile table:

| Policy | Users | Cumulative incremental | Share of total | Lift vs random |
| --- | ---: | ---: | ---: | ---: |
| Top 10% | 419,387 | 2,510 | 70.1% | 7.01× |
| Top 20% | 838,775 | 2,784 | 77.8% | 3.89× |
| Top 30% | 1,258,163 | 2,887 | 80.7% | 2.69× |
| Top 50% | 2,096,939 | 2,901 | 81.1% | 1.62× |
| Top 90% | 3,774,490 | 2,965 | 82.8% | 0.92× |
| Everyone | 4,193,878 | 3,579 | 100% | 1.00× |

Two things stand out. Going from the top 10% to the top 50% adds 1.7 million
users and 391 incremental conversions — the model has nothing useful to say
about the middle of its own ranking. And lift falls *below* 1.0 at the top 90%,
meaning the model's ordering is worse than random once decile 9 is excluded:
**targeting the top and bottom deciles together (3,124) beats targeting the top
two (2,784).**

> **Reconciliation note.** These cumulative figures sum to 3,579 against the
> Qini curve's 4,105 endpoint, a 12.8% gap. The two use different
> normalizations: the decile table scales each decile by its own treated/control
> ratio, the Qini curve by the global ratio. The relative comparisons above are
> unaffected; the absolute totals should not be mixed between the two.

### Probable cause

The control model trains on 15% of rows against a 0.29% base rate — roughly
1,900 positive examples across the entire control arm. A sparse leaf can land
on a probability near 0 or near 1 on almost no evidence. Differencing two such
probabilities converts that noise into a confident-looking uplift of ±0.7.

### Clipping experiment (notebook section 9)

Both models' probabilities were winsorized to their [0.1, 99.9] percentile band,
then re-scored with the same Qini and decile code. This changed the score of
10,301 test rows (0.25%).

| Metric | Baseline | Clipped |
| --- | ---: | ---: |
| AUUC | 1,275.4 | 1,361.6 |
| Decile 0 actual uplift | 0.693 pp | 0.705 pp |
| Decile 9 actual uplift | 0.172 pp | 0.148 pp |
| Incremental conversions, decile 0 | 2,510 | 2,552 |
| Incremental conversions, decile 9 | 614 | 527 |
| Rank correlation, decile vs actual uplift (ideal −1) | −0.25 | −0.25 |

**The result is mixed.** The bottom-decile inversion shrank and AUUC rose about
7%, but the decile ordering did not improve, and decile 9 is still the second-best
decile. Extreme probabilities explain part of the problem, not all of it.
The differences are small and have no confidence intervals. Stronger clipping
levels (1% and 5%) have not been tried.

### Neural network comparison (notebook section 10)

A TARNet in PyTorch: two shared layers of 128 units, then one 64-unit head per
treatment arm, with each row training only the head for its own arm. Features
were standardized using training rows only. It was fit on 8,807,143 rows, with
978,571 more held out of the training set for early stopping (best validation
loss at epoch 10, stopped after 13). The test set is the same one used above.

| Metric | LightGBM T-learner | TARNet |
| --- | ---: | ---: |
| AUUC | 1,275.4 | **1,858.0** |
| Decile 0 actual uplift | 0.693 pp | 0.826 pp |
| Decile 9 actual uplift | 0.172 pp | 0.003 pp |
| Incremental conversions, decile 0 | 2,510 | 2,991 |
| Incremental conversions, decile 9 | 614 | 11 |
| Rank correlation, decile vs actual uplift (ideal −1) | −0.25 | −0.84 |

**The bottom-decile inversion is essentially gone.** The top decile captures
about 19% more incremental conversions than the T-learner's, and decile 9 falls
from second best to near zero. The ordering is much closer to monotonic, though
small wobbles remain among the low deciles, where counts are tiny.

A plausible reason is that the shared layers learn from both arms, so the small
control arm no longer has to learn its own representation. This was not tested
directly. The top decile still has a high control conversion rate (1.84%), so
the ranking still overlaps heavily with conversion propensity.

This is one split and one seed with no confidence intervals, and the LightGBM
baseline was not tuned. It shows that TARNet beat *this* T-learner, not that
neural networks beat gradient boosting in general.

---

## 5. Limitations

- **Rare-outcome variance.** At 0.29%, each decile rests on roughly 57,000–64,000
  control rows carrying a few hundred conversions. Differences between adjacent
  deciles are not individually significant.
- **No confidence bands.** The Qini curve has no bootstrap intervals yet. Until
  it does, none of these figures should be quoted as precise.
- **Single split, single seed.** One 70/30 split at `random_state=42`. No
  cross-validation and no seed sensitivity check.
- **No hyperparameter search.** LightGBM and TARNet both use hand-set values.
  LightGBM's are identical for both arms. The control model, training on a sixth of the data, plausibly
  needs different regularization than the treated model.
- **Conversion only.** The denser `visit` outcome has not been modeled.
- **Dataset-specific.** Criteo's 85/15 split and feature anonymization are not
  representative of an arbitrary advertiser's data.

---

## 6. Next steps

In order of expected payoff:

1. **Rerun on `visit`** — 4.70% base rate instead of 0.29%, roughly sixteen
   times the positives. Most of the instability above is small-sample noise in
   the control model. One-line change: `OUTCOME = "visit"`.
2. **Class transformation** — build `z = y·w + (1−y)(1−w)`, fit a *single*
   model, recover uplift as `2·P(z=1) − 1`. Avoids differencing two fragile
   probabilities, which is precisely the failure mode identified above.
3. **Bootstrap the Qini curve** — confidence bands, so the decile comparisons
   can be interpreted rather than eyeballed.
4. **Stress-test the TARNet result** — several seeds, and a tuned LightGBM
   baseline. DragonNet is a possible follow-up.

---

## Reproducing

Every figure in this report comes from `Criteo_Neural_Network_Training.ipynb`,
run top to bottom on the full 13,979,592-row dataset with `random_state=42`.
Section numbers in the text refer to that notebook. TARNet was trained on an
Apple GPU (MPS), so its figures may differ slightly between runs and machines. The generated
`uplift_dashboard.html` presents the same results interactively.

## License and citation

Dataset released by Criteo under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) —
non-commercial use only. Not redistributed in this repository; the notebook
downloads it at runtime.

> Diemert, E., Betlei, A., Renaudin, C., & Amini, M. (2018).
> *A Large Scale Benchmark for Uplift Modeling.* AdKDD & TargetAd Workshop, KDD 2018.
