# Final results on the test sets (Step 9)

All models and thresholds were frozen before the test sets were used: `results/final_config.json`
(2026-11-29 20:00 UTC, with sha256 hashes of every weight file). The test sets were scored once,
on 2026-11-30 from 04:14 UTC onwards (`results/test/runs.jsonl`). Before scoring, each model
re-scored `trans_val` and reproduced its saved validation scores (largest difference 8.4e-05,
tolerance 1e-3). Each threshold keeps 95% of animal frames on `cis_val` and was applied unchanged.

- **Test sets:** `cis_test` has 15,827 images from seen cameras, 1,180 of them empty (7.5%).
  `trans_test` has 23,275 images from 9 unseen cameras, 1,778 of them empty (7.6%).
- **Brackets:** 95% bootstrap confidence intervals from 1,000 resamples of whole bursts.
- **\*** marks a paired difference whose CI excludes 0.
- **Generated tables:**
  - `results/test/summary_tables.md`: every model, subgroup and comparison.
  - `results/test/metrics.csv`, `comparisons_test.csv`, `rq2_gaps.csv`, `criteria_test.json`.

## Headline: the deployed model (MobileNetV3-Small, INT8, first 5 blocks float)

| Decision rule | Split | Animals kept (recall) | Empty frames removed | Frames discarded |
|---|---|---|---|---|
| per frame | cis_test | 94.3% [93.6, 94.9] | 49.2% [44.2, 53.9] | 8.9% |
| per frame | trans_test | 94.2% [93.7, 94.7] | 26.6% [23.6, 29.7] | 7.4% |
| per burst (keep a burst if any frame passes) | cis_test | 95.8% [95.2, 96.3] | 46.4% [41.3, 51.2] | 7.4% |
| per burst (keep a burst if any frame passes) | trans_test | 96.1% [95.6, 96.5] | 23.6% [20.6, 26.7] | 5.4% |

- **Recall target missed narrowly at frame level.** Per frame, the deployed model keeps 94.2–94.3%
  of animal frames, and the upper ends of both CIs are below 95%. The validation threshold sat at
  exactly 95.0% on `cis_val`. That validation set has only 1,244 animal frames, so the 5%
  cut-off point is itself uncertain, and the INT8 model's threshold landed slightly on the
  aggressive side.
- **The any-frame burst rule meets the target on both test sets.** It was defined in the frozen
  rules before testing, and the threshold is unchanged. Recall is 95.8% and 96.1%, all CIs are
  above 95%, and the model still removes 46% of empty frames at seen cameras and 24% at unseen
  ones. Measured per burst, recall is 96.5% and 96.2%.
- **Our recommendation is the burst rule.** That recommendation is made after seeing the test
  results, so the frame-level row above remains the pre-planned primary result.
- **Size and speed (Step 8):** 1.85 MB (0.30× the full-precision file), 4.1 ms per image on a
  laptop CPU at 1 thread, 18.7 ms end to end including image decoding.

**What the share discarded means in practice:** empty frames are only 7.5% of CCT20. At 95%
recall, the 5% of animal frames that are allowed to be lost (about 4.7% of all frames) are as
many as the empty frames themselves. The discard pile therefore contains more animal frames than
empty ones: 836 animals vs 580 empties on `cis_test` per frame, and 618 vs 547 with the burst
rule. On data with many more empty frames, such as wind-triggered cameras, the same recall would
leave a much cleaner discard pile.

## RQ1: transfer-learned CNNs vs the HOG baseline, and motion fusion

| Model | cis_test: recall | cis_test: empty removed | trans_test: recall | trans_test: empty removed | PR-AUC (empty), cis / trans |
|---|---|---|---|---|---|
| HOG + logistic regression | 91.7% | 32.0% [27.6, 36.0] | **76.6%** | 41.1% | 0.217 / 0.114 |
| MobileNetV3, frozen backbone | 95.0% | 46.7% [41.9, 51.4] | 95.6% | 21.5% | 0.399 / 0.259 |
| MobileNetV3, fine-tuned | 94.3% | 47.5% [42.5, 52.3] | 96.2% | 20.9% | 0.400 / 0.256 |
| ResNet-50, fine-tuned | 95.7% | 48.9% [43.9, 53.7] | 95.9% | 24.7% | 0.440 / 0.285 |

- **CNNs beat HOG clearly.**
  - At seen cameras every CNN removes 15–17 pp more empty frames than HOG\* while also keeping
    2.6–4.0 pp more animals\*.
  - At unseen cameras HOG's threshold breaks down: it keeps only 76.6% of animals, so its higher
    empty removal there (41%) is not a usable operating point.
  - Ranking quality (PR-AUC, which does not depend on the threshold) roughly doubles with a CNN
    on both test sets\*.
- **The three CNNs are close.** ResNet-50 has a higher PR-AUC than the frozen-backbone MobileNet
  (+0.04 at seen cameras\*). Its empty-removal advantage is +2.2 pp at seen cameras and +3.1 pp
  at unseen ones, but neither difference is significant. ResNet-50 is 22× slower (218 ms vs 10 ms per image in
  PyTorch on the laptop CPU, Step 8), so the MobileNet is the better trade-off.
- **Motion fusion does not improve the primary metric.**
  - Adding frame-differencing features raises recall (+0.4 to +2.1 pp\*) and PR-AUC
    (+0.03 to +0.08\*).
  - But it removes fewer empty frames at the 95% operating point: −1.4 to −7.8 pp at seen cameras
    and −0.8 to −4.2 pp at unseen ones (significant for 4 of the 6 comparisons).
  - The fused models' thresholds, chosen on validation, turn out too conservative on test. Motion
    mainly helps the animal frames that the CNN already ranks well; it does not help separate
    empty frames, because wind and shadows move in empty frames too.
  - The `has_motion` flag alone (single frame vs burst) changes empty removal by 0 to +1.6 pp.
  - The Step 7 finding holds on test: the CNN alone is the better filter.
- **Motion features alone** (no CNN) are weaker than HOG at seen cameras: 13.7% empty removed at
  88.3% recall.

## RQ2: performance drop at unseen cameras and at night

Gaps for the deployed model; the other CNNs show the same pattern (`rq2_gaps.csv`).

| Comparison | Recall gap | Empty-removed gap | PR-AUC gap |
|---|---|---|---|
| seen − unseen cameras (all frames) | +0.1 pp [−0.7, +0.9] | **+22.5 pp** [16.7, 27.9]\* | +0.14\* |
| seen − unseen, colour frames | +4.0 pp\* | +31.5 pp\* | +0.16\* |
| seen − unseen, IR night frames | −0.5 pp | +14.9 pp\* | +0.10\* |
| colour − IR night (seen cameras) | −7.1 pp\* | **+50.5 pp**\* | +0.35\* |
| colour − IR night (unseen cameras) | −11.6 pp\* | +33.9 pp\* | +0.30\* |

- **Unseen cameras.** Recall holds (94.2% vs 94.3%), so the threshold carries over, but the share
  of empty frames removed is cut almost in half, from 49% to 27%. All CNNs lose 24–27 pp. The
  model has learned part of each seen camera's empty background, and that knowledge does not
  transfer to new scenes.
- **Night.** IR night is the hardest condition by far.
  - Empty removal at night is 19% at seen cameras and only 4.3% at unseen cameras, against 70%
    and 38% for colour frames.
  - Night frames are kept almost always. Their recall is 97–98%, while colour recall is 86–90%.
  - The single threshold therefore spends most of its 5% allowed animal loss on colour daytime
    frames.
  - This matches the EDA warning: 65% of animal frames are IR night images, against 39% of empty
    frames.
- **Both together.** IR night at unseen cameras is the worst cell. The deployed model removes 4%
  of those empty frames, and the full-precision MobileNets 3–3.5%. This was already visible on
  validation, where 0–3 of the 12 night empties at the unseen camera were removed.

## RQ3: INT8 vs full precision

| Pair (INT8 − full precision) | cis_test: empty removed | trans_test: empty removed | Recall change (cis / trans) | PR-AUC change (cis / trans) |
|---|---|---|---|---|
| **MobileNet frozen backbone, first 5 blocks float (deployed)** | +2.5 pp [+1.3, +3.8]\* | +5.1 pp [+3.6, +6.6]\* | −0.7\* / −1.4\* pp | +0.005 / +0.008\* |
| MobileNet fine-tuned, first 5 blocks float | +0.3 pp | −0.7 pp | 0.0 / +0.1 pp | +0.005 / −0.007\* |
| ResNet-50, all layers INT8 | −0.5 pp | +4.0 pp\* | +0.1 / −0.2 pp | −0.012 / +0.003 |
| MobileNet frozen backbone, all layers INT8 | **−42.5 pp**\* | **−21.0 pp**\* | −2.7\* / +1.9\* pp | −0.34\* / −0.21\* |

- **Mixed-precision INT8 loses no ranking quality.** PR-AUC changes by less than 0.01, so the
  ≤ 3 pp loss criterion is met on both test sets.
- **The deployed model's operating point shifts slightly.** Its threshold comes from the INT8
  model's own validation scores. On test it removes 2.5–5.1 pp more empty frames and keeps
  0.7–1.4 pp fewer animals than the full-precision model. That shift is why its frame-level
  recall ends below 95% while the full-precision MobileNet reaches 95.0% / 95.6%.
- **Fully quantised MobileNetV3 collapses on test too**, removing 4% and 0.5% of empty frames.
  Keeping the first 5 blocks (1.6% of the weights) in float is what makes INT8 work. ResNet-50
  quantises fully without loss but is 13× slower than the deployed model.

## Success criteria

| Criterion | Target | Result | Met |
|---|---|---|---|
| Animals kept, frame-level decision | ≥ 95% | 94.3% (cis_test), 94.2% (trans_test) | ✗, narrowly (CI upper ends 94.9% / 94.7%) |
| Animals kept, any-frame burst rule | ≥ 95% | 95.8% (cis_test), 96.1% (trans_test) | ✓ |
| INT8 file size | ≤ ⅓ of full precision | 0.30× (1.85 MB vs 6.09 MB) | ✓ |
| INT8 accuracy loss (empty removed) | ≤ 3 pp | −2.5 pp (cis_test) and −5.1 pp (trans_test): INT8 is better | ✓ |
| CPU latency | < 50 ms per image | 4.1 ms (model), 18.7 ms (end to end) | ✓ |

## Error analysis (deployed model, frozen threshold)

Full tables are in `results/test/error_causes.csv`; galleries are `results/figures/test_errors_*.png`;
the notebook is `notebooks/02_error_analysis.ipynb`. Causes come from existing fields: small box
(< 1% of the image), IR night, dark colour frame, and blur (bottom 10% of training-image
sharpness for the same lighting).

**Missed animals** (836 on cis_test, 1,249 on trans_test):
- Small animals are missed 2–3× as often as larger ones: 11% vs 5% at seen cameras, 15% vs 5%
  at unseen cameras. They make up 12% and 20% of the misses.
- Misses are concentrated in colour daytime frames. IR night frames are 72% of animal frames at
  unseen cameras but only 31% of the misses.
- **Species matters most.** Miss rates per species, both test sets together:
  - squirrels 29.8% (510 of 1,710) and birds 17.5%, mostly in colour daytime frames;
  - bobcats 9.7%;
  - opossums, raccoons and rabbits about 3%, and cars 2.2%.

  Size alone does not explain it. Rabbits have a median box of 1.2% of the image, smaller than
  squirrels' 1.7%, yet only 3.6% of rabbits are missed. Squirrels and birds are daytime species
  (96% and 85% of their frames are in colour), and colour frames are where the model loses its
  recall. Squirrels are not rare in training (1,369 frames).
- In the galleries, the frames tagged "blurred" are mostly animals so close to the lens that they
  fill 86–100% of the frame with motion blur. Dark colour misses come from the two flash cameras;
  6 of those 16 frames show cars.
- A manual look at the review sample of unexplained misses shows small or partly hidden animals
  in vegetation, close-ups out of focus, and a passing truck.

**Empty frames wrongly kept** (600 on cis_test, 1,305 on trans_test):
- IR night dominates: 65% and 45% of these errors. At unseen cameras the model keeps 96% of IR
  night empty frames.
- Other kept empty frames show scenes that look like animals or change between frames: a fogged
  lens (camera 78), branches and vegetation close to the lens, and dark blobs at the frame edge.

## Limitations

- **IR night at unseen cameras is close to unsolved:** about 4% of those empty frames are
  removed.
- **Little data for choosing the threshold.**
  - The threshold comes from `cis_val`, which has 1,244 animal frames.
  - Unseen cameras were represented on validation by a single camera (`trans_val`).
  - Frame-level test recall came out 0.7 pp below the target.
- **Low share of empty frames in CCT20 (7.5%).** At 95% recall, the discard pile holds more
  animal frames than empty ones, so a human check of discarded frames remains advisable.
- **Label definition.** CCT20 has no human class, so frames showing only people are labelled
  empty. Vehicles count as non-empty.
- **Package versions differed between training and test scoring.** The fusion models were saved
  with scikit-learn 1.5.2 and scored on Colab with 1.6.1. Their reproduction check on
  `trans_val` matched to 2e-15.
