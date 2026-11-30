# Day 16 Lab Report — in progress

**Student ID:** 2A202603372  
**Session code:** D16-KFQ7RNPNJJ  
**Seed reported by `L.set_student`:** 1230559369  
**Status:** The requested experiments, final validation run, per-class analysis, seed diagnostic, presentation comparisons, optional robot demo, and Coach test predictions are complete. The Coach supplied unlabeled `X_test.npy`; test accuracy remains unknown because labels were not provided.

## 0. Results

The current `final` run reached **92.51% validation accuracy** and `save_submission` accepted it, creating `submission/model.pt` and `submission/config.json`. The Coach images produced **12,630 rows** in `submission/predictions.csv` (`index,label`, labels 0–42). `runs.csv` has 48 entries, including earlier learner runs and duplicate tags; the latest row is the current `final`. One C row records the assistant's authorized forecast of 90%; two other C rows and the original A/B rows have blank notes. The later experiments have forecasts and reasons recorded; the three seed-diagnostic runs were deliberately not logged.

## 1. Why the starting model learned poorly

The dataset contains 22,770 training and 3,870 validation examples, represented by 1,812 features per image: 1,764 HOG values and 48 colour-grid values. The starting MLP has one 128-unit ReLU hidden layer and 237,611 parameters. In A, training accuracy was 51.63% and validation accuracy was 44.96%, a 6.67 percentage-point gap. The recorded step-zero loss was about 3.75, close to `ln(43) ≈ 3.76`, consistent with near-uniform initial predictions and not suggestive of an obviously broken initial loss. The one-batch diagnostic reduced loss from 3.7586 to 2.0447 without normalization and to 0.0197 with normalization. This supports input scale/optimization as a cause rather than a basic inability of the training code to fit a tiny batch. B changed only normalization from false to true: train accuracy rose to 97.37% and validation accuracy to 88.94%. The feature statistics show different ranges and scales across HOG and colour features. The train–validation gap increased to 8.43 points, and B remained below the submission threshold.

## 2. Experiments

All accuracy values are percentages. Predictions are shown where present in `runs.csv`; the learner supplied GUESS values for the requested F/G/H groups, and assistant forecasts were explicitly identified in notes for assistant-chosen experiments.

| Run | Reference | Change | Predicted val | Actual val | Train | Diagnosis |
|---|---|---|---:|---:|---:|---|
| A | Starting configuration | Baseline | 50 | 44.96 | 51.63 | Underfit; gradients stable. |
| B | A | Normalize false → true | 70 | 88.94 | 97.37 | Stronger fit; stable gradients; gap 8.43. |
| C | B | Momentum 0.0 → 0.9 | 90 | 91.3 | 100.0 | Stable; gap 8.7. |
| D1 | C | LR 0.01 → 0.0001 | 45 | 51.19 | 59.07 | Underfit; gap 7.9. |
| D2 | C | LR 0.01 → 0.001 | 75 | 88.89 | 97.3 | Stable; gap 8.4. |
| D3 | C | LR 0.01 → 0.01 | 88 | 91.34 | 100.0 | Stable; baseline control. |
| D4 | C | LR 0.01 → 0.1 | 60 | 85.68 | 98.13 | Overfit diagnosis; gap 12.45. |
| D5 | C | LR 0.01 → 0.5 | 30 | 16.95 | 20.17 | Diverged; gradient/loss instability. |
| E1 | C | Optimizer SGD | 90 | 91.34 | 100.0 | Stable; reference optimizer. |
| E2 | C | Optimizer SGD → Adam | 90 | 85.48 | 98.27 | Overfit; gap 12.79. |
| E3 | C | Optimizer SGD → AdamW | 90 | 85.48 | 98.27 | Overfit; gap 12.79. |
| E4 | C | Optimizer SGD → RMSProp | 90 | 85.32 | 98.83 | Overfit; gap 13.51; gradient max 171.6 (exploding). |
| F1 | C | Batch size 128 → 32 | 88 | 91.7 | 100.0 | Stable; gap 8.3. |
| F2 | C | Batch size 128 → 64 | 89 | 91.3 | 100.0 | Stable; gap 8.7. |
| F3 | C | Batch size 128 → 128 (control) | 89 | 91.3 | 100.0 | Same configuration as C; stable. |
| F4 | C | Batch size 128 → 256 | 87 | 91.0 | 100.0 | Stable; gap 8.9. |
| F-lr1 | F2 | LR 0.01 → 0.001 | 85 | 90.9 | 99.2 | Stable; gap 8.3. |
| F-lr2 | F2 | LR 0.01 → 0.005 | 88 | 91.4 | 100.0 | Stable; gap 8.6. |
| F-lr3 | F2 | LR 0.01 → 0.01 (control) | 89 | 91.3 | 100.0 | Same configuration as F2; stable. |
| F-lr4 | F2 | LR 0.01 → 0.05 | 75 | 85.2 | 98.4 | Overfit diagnosis; gap 13.3. |
| G1 | C | Hidden (128,) → (64,) | 85 | 90.4 | 100.0 | Stable; gap 9.6. |
| G2 | C | Hidden (128,) → (128,) (control) | 89 | 91.3 | 100.0 | Same configuration as C; stable. |
| G3 | C | Hidden (128,) → (256,) | 90 | 91.6 | 100.0 | Stable; gap 8.4. |
| G4 | C | Hidden (128,) → (512,) | 90 | 91.4 | 100.0 | Stable; gap 8.6. |
| G5 | C | Hidden (128,) → (128, 64) | 88 | 90.3 | 100.0 | Stable; gap 9.7. |
| G6 | C | Hidden (128,) → (128, 128) | 89 | 89.8 | 100.0 | Stable; gap 10.2. |
| G7 | C | Hidden (128,) → (256, 128) | 90 | 91.4 | 100.0 | Stable; gap 8.6. |
| H1 | G3 | Epochs 10 → 5 | 80 | 91.3 | 100.0 | Stable; gap 8.7. |
| H2 | G3 | Epochs 10 → 10 (control) | 89 | 91.6 | 100.0 | Same configuration as G3; stable. |
| H3 | G3 | Epochs 10 → 20 | 91 | 91.7 | 100.0 | Stable; gap 8.3. |
| H4 | G3 | Epochs 10 → 30 | 91 | 91.8 | 100.0 | Stable; gap 8.2. |
| G8 | M base | Six hidden layers of 256, ReLU | 90 | 80.85 | 98.1 | Overfit; gap 17.25. |
| G9 | G8 | Activation ReLU → tanh | 82 | 87.93 | 100.0 | Overfit; gap 12.07. |
| G10 | G8 | Activation ReLU → sigmoid | 65 | 4.7 | 5.6 | Did not learn; vanishing gradients (first/last layer ratio 6.41e-05). |
| I | C | Dropout 0.0 → 0.2 | 90 | 91.4 | 100.0 | Stable; gap 8.6. |
| J | C | Weight decay 0.0 → 0.0001 | 90 | 91.4 | 100.0 | Stable; gap 8.6. |
| K | C | Scheduler None → cosine | 91 | 91.4 | 100.0 | Stable; gap 8.6. |
| L | C | Input noise 0.0 → 0.02 | 90 | 91.3 | 100.0 | Stable; gap 8.7. |
| X | H4 | Dropout 0.0 → 0.2 | 91.5 | 92.50 | 100.0 | Stable; gap 7.5. |
| final (H4) | H4 | Re-run same configuration, `seed_offset=0` | 91.8 | 91.78 | 100.0 | Stable; accepted by `save_submission`; later superseded by X. |
| final (current) | X | Re-run same configuration, `seed_offset=0` | 92.5 | 92.51 | 100.0 | Stable; current checkpoint accepted by `save_submission`. |

Among these runs, X/current final has the highest validation accuracy (92.51%). G10 is the lowest (4.65%) and shows vanishing gradients in the deep sigmoid network. RMSProp has the widest recorded train–validation gap (13.51 points); F-lr4 is close at 13.26 points. The H4 seed diagnostic produced 91.78%, 91.40%, and 92.35% for offsets 0, 1, and 2, a range of 0.95 points; the current submission uses offset 0.

The prediction-error plot shows a mean actual-minus-guess difference of +1.3 points, so forecasts tended to be low. G10 was the largest surprise: forecast 65%, actual 4.65%.

### 2b. Presentation figures

Selected examples are A for underfitting, F-lr4 for overfitting, and G10 for vanishing gradients. The notebook contains the comparison chart and G10 gradient plot.

## 3. Candidate final configuration

The saved final configuration is X: H4 plus dropout 0.2, with normalized inputs, SGD, learning rate 0.01, momentum 0.9, one 256-unit ReLU hidden layer, batch size 128, and 30 epochs (475,179 parameters). Its `final` run used `seed_offset=0`, reached 92.51%, and passed the `save_submission` validation gate.

The three strongest recorded runs are X (92.51%), current `final` (92.51%), and H4 (91.78%). The three weakest are G10 (4.65%, deep sigmoid/vanishing gradients), D at lr 0.5 (16.95%, diverged), and A (44.96%, underfit). Normalization produced the largest clear improvement from A to B; increasing training duration and adding modest dropout then improved validation further.

Final validation accuracy is 92.51% and macro-F1 is 90.73%. The lowest-F1 class is class 40 (Roundabout mandatory): precision 1.00, recall 0.30, F1 0.46. The most common validation confusion is class 37 (Go straight or left) predicted as class 35 (Ahead only), 18 images. STOP (class 14) has precision 1.00 and recall 0.99. These are validation diagnostics, not test results.

The optional two-link robot demo also ran: the MSE-trained network had a median end-effector error of 42 cm and a 95th-percentile error of 112 cm, illustrating the ambiguity of mapping one target to two joint solutions.

## 4. Uncertainty

The three-seed sample is small and does not establish a reliable distribution. G8/G9 output was restored from `runs.csv` after a local output-capture error; their saved gradient plots use per-epoch averages. G10's per-step gradient plot was captured normally. Validation is not test performance, and the remaining test-set accuracy is unknown until the Coach provides the test images.

## 5. If I had 30 more minutes

With more time, compare a small number of regularized variants against H4 with the same seed protocol, then discuss the most persistent class confusions with the Coach.

## Submission checklist

- [x] Final X run reproduced with `seed_offset=0`; `save_submission` confirms validation accuracy > 90%.
- [x] `submission/model.pt` and `submission/config.json` created by `save_submission`.
- [x] Coach-provided unlabeled test images received and predictions generated through `L.make_predictions` (12,630 rows; test accuracy unavailable without labels).
- [x] Per-class validation analysis added.
- [x] Three presentation figures selected and explained; learner reviews the report.
