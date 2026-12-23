# Criteo Uplift Modeling

Predicting **who converts *because of* an ad**, rather than who was going to
convert anyway — on Criteo's 14M-row randomized incrementality dataset.

The headline result is deliberately not the headline. A T-learner scores an
AUUC of 1,275 against 72 for random targeting, which looks excellent. The
decile diagnostic in section 6 shows that number is mostly one decile, and that
the model's ranking is **inverted at the bottom**. Working out why is the
substance of the project.

A neural network (TARNet, section 10) then scored an AUUC of 1,858 on the same
test set and largely removed that inversion.

**Full findings:** [REPORT.md](REPORT.md)

---

## The question

Standard response models rank users by `P(convert)`. That wastes budget on
people who would have converted with no ad at all. Uplift modeling instead
estimates the *causal* effect per user:

```
uplift(x) = P(convert | x, treated) − P(convert | x, control)
```

This is only estimable because Criteo ran a genuine randomized holdout: 15% of
users were withheld from ad exposure. Section 2 verifies that randomization
held before anything is modeled.

## Data

[Criteo Uplift Prediction v2.1](https://huggingface.co/datasets/criteo/criteo-uplift)
— 13,979,592 rows, 16 columns, ~300 MB gzipped. Downloaded at runtime; nothing
is committed to this repo.

| Column | Meaning |
| --- | --- |
| `f0`–`f11` | Anonymized user features |
| `treatment` | 1 = eligible to see ads (85%), 0 = randomized holdout (15%) |
| `visit` | Outcome — site visit (4.70% base rate) |
| `conversion` | Outcome — conversion (0.29% base rate) |
| `exposure` | Whether an ad was actually seen — **never used as a feature** |

`exposure` is excluded on purpose. It is realized *after* treatment assignment
and is a consequence of the outcome process, so including it leaks the answer
and inflates every metric. Use v2.1, not the original release, which had a
separate leak that let features identify the advertiser.

## Repo contents

| File | Role |
| --- | --- |
| `Criteo_Neural_Network_Training.ipynb` | The full pipeline, sections 1–10 |
| `uplift_dashboard.py` | Builds a standalone HTML dashboard from the results |
| `uplift_dashboard.html` | Generated output — open in any browser |

## Running it

**Locally** (recommended). Start the kernel in this folder and run top to
bottom; every section depends only on the ones above it.

```bash
pip install numpy pandas scipy scikit-learn lightgbm matplotlib torch
jupyter lab Criteo_Neural_Network_Training.ipynb
```

On macOS, LightGBM also needs `brew install libomp`.

Loading all 14M rows peaks around 4 GB during the CSV parse. On a 16 GB machine
that is fine; below that, pass `nrows=2_000_000` to `read_csv` in section 1.

**On Colab.** Upload the notebook, put `uplift_dashboard.py` in Google Drive
under `MyDrive/criteo neural network training/`, and run. The bootstrap cell in
section 8 detects Colab and mounts Drive on its own.

## How the pipeline works

**1 — Load.** Pulls the gzipped CSV straight from Hugging Face. Confirms shape
and the absence of missing values.

**2 — Randomization check.** Standardized mean differences between treated and
control on every feature. All twelve land under 0.05, well inside the
conventional 0.1 threshold, so the groups are comparable and a simple
difference in means is a valid causal estimate.

**3 — Average treatment effect.** The population-level answer, before any
modeling:

| Outcome | Treated | Control | Absolute lift | Relative lift |
| --- | --- | --- | --- | --- |
| `visit` | 4.854% | 3.820% | +1.034 pp | +27.1% |
| `conversion` | 0.309% | 0.194% | **+0.115 pp** | **+59.4%** |

Both are significant at p < 0.001. The relative lift is large; the absolute
effect is tiny. That gap is what makes the rest of the problem hard.

**4 — Split and T-learner.** A 70/30 split stratified on `treatment × outcome`
so both halves keep the same treatment ratio and positive rate. Then two
LightGBM classifiers — one fit on treated rows, one on control — with predicted
uplift as the difference of their probabilities.

**5 — Evaluation.** Qini curve and AUUC. One implementation detail worth
flagging: the textbook Qini divides cumulative control conversions by a
*running* treated/control ratio, which is unstable across the first few
thousand rows where the control count is near zero. The default here scales by
the **global** ratio instead. Both land on the same endpoint and
`ratio="running"` reproduces the textbook version for comparison.

**6 — Decile diagnostic.** The actual treated-minus-control gap inside each
decile of predicted uplift. This is the section that matters — see below.

**7 — Visualizations.** Inline Qini curve, decile bars, score distribution.

**8 — Dashboard export.** Writes a self-contained HTML file with KPIs, the
Qini curve with a hover readout, the decile table, and a targeting-policy
table. No external dependencies; works offline and on GitHub Pages.

**9 — Clipping experiment.** Tests whether winsorizing the two models'
probabilities before differencing repairs the ranking.

## Results, and the problem with them

Test set: 4,193,878 rows, 4,105 incremental conversions in total.

| Metric | Value |
| --- | --- |
| T-learner AUUC | 1,275.4 |
| Random-targeting AUUC | 72.4 |

The decile table is where it falls apart:

| Decile | Mean predicted | Actual uplift | Incremental conversions |
| --- | --- | --- | --- |
| 0 | +0.0117 | **+0.693 pp** | 2,510 |
| 1 | +0.0006 | +0.077 pp | 274 |
| 2 | +0.0002 | +0.029 pp | 103 |
| 3 | +0.0001 | −0.001 pp | −4 |
| 4–8 | ~0.00004 | ~+0.005 pp | 82 combined |
| 9 | **−0.0027** | **+0.172 pp** | **614** |

Three things are wrong here.

**The bottom decile is inverted.** Decile 9 holds the users the model is most
confident the ads *harm*. It is the second-best performing decile in reality,
delivering 614 incremental conversions.

**Most of the signal is in two opposite extremes.** Deciles 0 and 9 together
account for 3,124 of 4,105 incremental conversions — 76% — sitting at opposite
ends of the predicted score. A naive "target the top and bottom deciles" rule
would beat the model's own ordering.

**The middle is a propensity split, not an uplift ranking.** Deciles 0 and 9
have control rates of 1.45% and 0.43%, both far above the 0.29% base rate.
Deciles 1–8 sit at 0.003%–0.025%, far below it. The model is cleanly separating
"users who might convert at all" from "users who essentially never do" — and
within the might-convert group, the *sign* of its uplift prediction is
unreliable.

So the AUUC of 1,275 is real but misleading. It is almost entirely decile 0,
and the curve's shape hides the inversion underneath.

### The likely cause

The control model trains on 15% of rows against a 0.29% base rate — roughly
1,900 positive examples. A sparse leaf can land on a probability near 0 or
near 1 on almost no evidence. Differencing two such probabilities turns that
noise into a confident-looking uplift of +0.71 or −0.78, on an outcome whose
true average effect is 0.115 pp. Section 9 tests this by clipping both models
to their [0.1, 99.9] percentile band and re-scoring. The result was mixed: AUUC
rose from 1,275 to 1,362 and decile 9's actual uplift fell from 0.172 to
0.148 pp, but the decile ordering did not improve.

## Neural network comparison

**10 — TARNet.** Shared layers feed two outcome heads, one per treatment arm,
written in PyTorch. Same test set and Qini code as above.

| Metric | LightGBM T-learner | TARNet |
| --- | ---: | ---: |
| AUUC | 1,275.4 | **1,858.0** |
| Decile 0 actual uplift | 0.693 pp | 0.826 pp |
| Decile 9 actual uplift | 0.172 pp | 0.003 pp |
| Incremental conversions, decile 0 | 2,510 | 2,991 |
| Incremental conversions, decile 9 | 614 | 11 |
| Rank correlation, decile vs actual uplift (ideal −1) | −0.25 | −0.84 |

This is one split and one seed with no confidence intervals, and the LightGBM
baseline was not tuned. It shows that TARNet beat *this* T-learner, not that
neural networks beat gradient boosting in general.

## Next steps

- **Rerun on `visit`** (4.70% base rate instead of 0.29%). Most of this is
  small-sample noise; sixteen times the positives should settle much of it.
  One-line change: `OUTCOME = "visit"` in section 4.
- **Class transformation.** Build `z = y·w + (1−y)(1−w)`, fit a *single* model
  to it, and recover uplift as `2·P(z=1) − 1`. Avoids differencing two fragile
  probabilities, which is precisely the failure mode above.
- **Bootstrap the Qini curve.** With conversion this rare, the curve needs
  confidence bands before any of these numbers should be quoted as precise.
- **Stress-test the TARNet result.** Several seeds and a tuned LightGBM
  baseline, then possibly DragonNet.

## License and citation

Dataset released by Criteo under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) —
non-commercial use only.

> Diemert, E., Betlei, A., Renaudin, C., & Amini, M. (2018).
> *A Large Scale Benchmark for Uplift Modeling.* AdKDD & TargetAd Workshop, KDD 2018.
