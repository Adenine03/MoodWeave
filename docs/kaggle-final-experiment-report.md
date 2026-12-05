# MoodWeave Kaggle Final Experiment Report

- **Status:** Completed
- **Protocol:** `moodweave-context3-v1`
- **Evaluation date:** 2026-12-05
- **Primary metric:** Hit Rate@10
- **Secondary metric:** NDCG@10

## Executive summary

The frozen final comparison evaluated two HistGradientBoosting recommenders,
E1 and E2, on the same 511-user, externally locked, user-disjoint cohort and
the same 589-track candidate catalog. Each user contributed three context
tracks; every other observed track in that shared catalog was a binary
held-out target. Each user had 586 eligible recommendation candidates.

E2, which adds an audio-profile representation of a listener's training
history to E1, had higher macro-averaged values on all four top-10 metrics.
The paired user-bootstrap intervals for the predeclared primary and secondary
metrics were above zero on this cohort. This is evidence for the frozen
comparison on this particular holdout, not proof of temporal or
source-independent generalization.

The run manifest records successful v2 input-integrity verification and
separate final-lock verification, with 511 locked users and zero matched-track
count mismatches. The evaluator saved aggregate metrics and the run manifest,
but no final user IDs, assignments, per-user metrics, or trained models.

## Preserved aggregate results

Values below are rounded to four decimal places. The full-precision aggregate
tables and manifest are preserved alongside this report:

- [Final aggregate metrics](../data/processed/kaggle_experiments/final_evaluation_v1/final_metrics.csv)
- [Paired bootstrap summary](../data/processed/kaggle_experiments/final_evaluation_v1/paired_bootstrap_summary.csv)
- [Run manifest](../data/processed/kaggle_experiments/final_evaluation_v1/manifest.json)

| Metric | E1 | E2 | E2 - E1 | Paired 95% bootstrap CI |
|---|---:|---:|---:|---:|
| Precision@10 | 0.0548 | 0.0583 | +0.0035 | [+0.0016, +0.0055] |
| Recall@10 | 0.4778 | 0.5046 | +0.0267 | [+0.0111, +0.0434] |
| Hit Rate@10 | 0.5088 | 0.5342 | +0.0254 | [+0.0078, +0.0431] |
| NDCG@10 | 0.4252 | 0.4463 | +0.0211 | [+0.0111, +0.0317] |

The primary result is a +0.0254 absolute difference in Hit Rate@10 for E2
versus E1. The secondary NDCG@10 difference is +0.0211. Both paired 95%
percentile-bootstrap intervals exclude zero. The intervals quantify
user-sampling uncertainty under this protocol; they do not account for
dataset-shift, label, or model-selection uncertainty.

## Dataset provenance and integrity

The evaluation joins four locally prepared sources:

1. Kaggle Music Info metadata, including a Kaggle-track-to-Spotify-ID mapping,
   artist/genre metadata, year, duration, and numeric audio attributes.
2. Kaggle User Listening History, containing user, track, and play-count
   observations. The source contains no event timestamps.
3. MoodWeave visible-user data, used to exclude existing MoodWeave users from
   the final Kaggle population and to enforce population separation.
4. The MoodWeave music catalog, used with Music Info to form the shared
   candidate catalog.

| Source or prepared population | Aggregate scale / role |
|---|---|
| Kaggle Music Info | 50,683 source rows, canonicalized to 50,674 Spotify IDs after collapsing nine aliases. |
| Kaggle User Listening History | 9,711,301 interaction rows; no event timestamps are available. |
| Context3 training interactions | 6,319,084 rows: 6,212,708 Kaggle rows plus 106,376 aggregated MoodWeave-visible rows. |
| Context3 supervised training episodes | 4,080 eligible existing MoodWeave users; 6,879 positive and 6,879 sampled pseudo-negative examples. |
| Context3 development | 1,000 additional eligible existing MoodWeave users, selected separately from training episodes. |
| Final locked population | 511 new Kaggle users, disjoint from training, development, and existing visible-user populations. |

The shared catalog is the intersection of the canonical Spotify IDs in the
two catalogs: **589 tracks**. Its recorded SHA-256 digest is
`9261e355b76af695267332a52ee7b4cd108b04bc2ae93fd185eaea90c8bc1da0`.

The final-input integrity sidecar uses schema
`moodweave-context3-final-integrity-v2`. It covers 15 prepared artifacts and
four non-lock runtime inputs. The external final cohort lock is deliberately
not hashed into that sidecar: it has a separate verification step. The
successful run manifest records both integrity and lock statuses separately
as verified. No lock contents or user identifiers are included in this
report.

## Cohorts: development, training, and final populations

The context3 preparation selected **1,000 development users** from the
eligible existing MoodWeave-user population. The remaining **4,080 eligible
users** supplied the context3 supervised training episodes. The final test
population is different: **511 new Kaggle users**, excluded from the training,
development, and existing visible-user populations, and verified against the
external lock. Each final user had at least four distinct tracks in the
shared catalog.

The model-fitting examples contain **6,879 observed positive pairs** and
**6,879 sampled unobserved pseudo-negative pairs**. Training-only interaction
aggregates and item popularity are kept separate from the final users. The
final users are not part of E1/E2 model fitting, feature-history construction,
or training-only popularity.

These context3 counts should not be conflated with the earlier Kaggle cohort
comparison, which used a 2,364-user development cohort and a different
two-context/one-target protocol. The 1,000-user context3 development cohort
and this 511-user final cohort use the three-context protocol described here.

## Recommendation task and assignment protocol

For each final user:

1. Collect distinct observed tracks mapped into the 589-track shared catalog.
2. Select exactly three context tracks using the canonical deterministic
   context3 hash assignment with seed 42.
3. Treat all remaining observed shared-catalog tracks as binary held-out
   targets.
4. Rank all shared-catalog tracks except the three contexts. This produces
   589 - 3 = **586 candidates per user**.

The final eligibility threshold is four distinct shared-catalog tracks. A
user below that threshold is excluded rather than causing collection to fail.
The reconstructed eligible cohort must contain exactly 511 users and agree
with the external lock in both membership and matched-track counts.

Targets are not used in feature construction or ranking. They are consulted
only after each model's candidate ranking is fixed, for metric calculation.

## E1 and E2 feature definitions

Both experiments use the same prepared context3 training examples,
preprocessing, estimator family, seed, candidate-generation logic, and
ranking pipeline.

### E1: Audio features

E1 contains:

- The 12 numeric catalog audio attributes: danceability, energy, key,
  loudness, mode, speechiness, acousticness, instrumentalness, liveness,
  valence, tempo, and time signature.
- Catalog year and duration.
- Two context-history shares: artist play share and genre play share.

That is 16 model inputs: 14 item-level numeric attributes and two
history-derived shares.

### E2: Audio features plus user preferences

E2 uses every E1 feature and adds, for each of the 12 audio attributes:

- The user's play-count-weighted mean audio profile from the three context
  tracks.
- The absolute difference between the candidate's attribute and that
  context-profile mean.

E2 therefore adds 24 inputs to E1 (40 inputs total). These profile features
represent observed context, not a held-out target or a user's explicit rating.

### Shared preprocessing and model configuration

The comparison uses a median `SimpleImputer` followed by
`HistGradientBoostingClassifier` with `max_iter=100`, `max_leaf_nodes=15`,
`min_samples_leaf=30`, `learning_rate=0.08`, and `random_state=42`. The same
factory is used by the development comparison and final runner. E1 and E2
receive separate estimator instances but identical estimator configuration.
Positive-class scores are used to order candidates; they are ranking scores,
not calibrated probabilities of listening.

## Metrics and interpretation

Metrics are calculated per user at a cutoff of 10 and then averaged over the
511 final users:

- **Precision@10:** relevant held-out tracks in the top 10 divided by 10.
- **Recall@10:** relevant held-out tracks in the top 10 divided by the user's
  total number of held-out targets.
- **Hit Rate@10:** 1 if the top 10 contains at least one target, otherwise 0;
  the reported value is its mean across users.
- **NDCG@10:** binary-relevance discounted cumulative gain, normalized by the
  ideal ranking for that user's target set. A relevant track ranked higher
  contributes more than one ranked lower.

Because users may have multiple held-out targets, the evaluation does not
reduce each user to a single target. All remaining observed shared-catalog
tracks are relevant for that user.

## Paired user-level bootstrap

For each metric, the runner first forms one E1 value and one E2 value for
every user, then computes that user's paired difference, E2 minus E1. It
draws **10,000 bootstrap samples**, each sampling 511 users with replacement.
The same sampled user indices are applied to the paired differences, which
preserves the within-user comparison. The observed mean difference and the
2.5th/97.5th percentiles of bootstrap mean differences form the reported
estimate and percentile 95% confidence interval. The bootstrap seed is 42.

This is a user-level paired procedure, not an item-level bootstrap: the
independent sampling unit is the user. Positive intervals for Hit Rate@10 and
NDCG@10 support a higher E2 mean on this locked cohort, but should not be
presented as proof that E2 will perform better on other populations.

## Limitations and responsible interpretation

- **No temporal evaluation:** the listening-history source has no timestamps,
  so this is not a past-to-future recommendation test.
- **Implicit feedback:** an observed listen is treated as a positive target;
  an unobserved track is not necessarily disliked. Training pseudo-negatives
  are sampled unobserved items, not confirmed negative preferences.
- **Candidate restriction:** results apply to the fixed 589-track shared
  catalog, not the full music universe or the smaller application demo pool.
- **Related source lineage:** user-disjointness prevents known-user overlap,
  but does not make the Kaggle and MoodWeave sources an independent-source
  replication.
- **Finite holdout:** 511 users provide a useful locked comparison, not a
  guarantee of generalization to every listener or catalog.
- **No retained user-level outputs or models:** the run intentionally saves
  only aggregate metrics and a privacy-safe manifest. Trained E1/E2 models,
  user assignments, and per-user predictions are not saved.
- **No post-hoc tuning:** the final cohort has now been consumed for this
  comparison. Do not use these results to change E1/E2 and then describe a
  rerun on the same users as an untouched final test.

## Reproducibility and code map

- Cohort support rule and disjoint partitions:
  [`partition_users`](../src/kaggle_cohorts.py#L20).
- Context3 source preparation and deterministic assignment:
  [`assign_contexts_and_targets`](../src/kaggle_context3_prep.py#L83) and
  [`prepare_context3_artifacts`](../src/kaggle_context3_prep.py#L287).
- Feature lists and shared model pipeline:
  [`E1_FEATURES` / `E2_FEATURES`](../src/kaggle_experiments.py#L46),
  [`build_context_feature_rows`](../src/kaggle_experiments.py#L816), and
  [`_make_hgb_pipeline`](../src/kaggle_experiments.py#L978).
- Final cohort reconstruction, context/target construction, candidate
  ranking, and metric calculation:
  [`_collect_final_track_plays`](../src/kaggle_final_evaluation.py#L208),
  [`assign_final_contexts_and_targets`](../src/kaggle_final_evaluation.py#L145),
  [`multi_target_ranking_metrics`](../src/kaggle_final_evaluation.py#L177),
  and [`run_final_evaluation`](../src/kaggle_final_evaluation.py#L496).
- Paired uncertainty:
  [`_paired_user_bootstrap`](../src/kaggle_final_evaluation.py#L457).
- Synthetic regression coverage:
  [`tests/test_kaggle_final_evaluation.py`](../tests/test_kaggle_final_evaluation.py).
- Human-readable one-time runner:
  [`Notebook 08`](../notebooks/08_kaggle_final_evaluation.ipynb).

## Interview-ready explanation

> I compared two frozen implicit-feedback recommenders on a separately
> verified, user-disjoint holdout of 511 listeners. The common catalog
> contained 589 tracks; each listener received three deterministic context
> tracks, leaving 586 candidates, while all other observed tracks were
> binary held-out targets. E1 used item audio metadata plus artist/genre
> context shares. E2 added the listener's audio-profile means and
> candidate-to-profile differences. Both used the same median-imputation and
> HistGradientBoosting pipeline. E2 was higher on Precision@10, Recall@10,
> Hit Rate@10, and NDCG@10; paired bootstrap intervals for the predeclared
> primary Hit Rate@10 and secondary NDCG@10 differences were above zero.
> I interpret that as evidence on this fixed cohort only, because the data
> have no timestamps, unobserved tracks are not confirmed dislikes, and the
> result is not an independent-source replication. I retained aggregate
> metrics but not user-level predictions or trained final models.
