# Day 16 Lab Report — in progress

**Student ID:** 2A202603372  
**Session code:** D16-KFQ7RNPNJJ  
**Seed reported by `L.set_student`:** 1230559369  
**Status:** Partial draft. Only experiments A and B have recorded runs; later experiments and a qualifying final model are still pending.

## 0. Results

There is no submission model yet. Experiment B reached **88.94% validation accuracy**, below the required threshold of greater than 90%. `runs.csv` currently contains two runs (A and B).

## 1. Why the starting model learned poorly

The dataset contains 22,770 training and 3,870 validation examples, represented by 1,812 features per image: 1,764 HOG values and 48 colour-grid values. The starting MLP has one 128-unit ReLU hidden layer and 237,611 parameters. In A, training accuracy was 51.63% and validation accuracy was 44.96%, a 6.67 percentage-point gap. The notebook's recorded step-zero loss was about 3.75, close to `ln(43) ≈ 3.76`, which is consistent with near-uniform initial predictions and does not suggest an obviously broken initial loss. The one-batch diagnostic showed that the unnormalized setup reduced loss from 3.7586 to 2.0447, while the normalized setup reduced it to 0.0197; this supports input scale/optimization as a cause rather than a basic inability of the training code to fit a tiny batch. B changed only `normalize` from false to true: training accuracy rose to 97.37% and validation accuracy to 88.94%. The recorded feature statistics show different ranges and scales across HOG and colour features. Normalization helped substantially, though the train–validation gap increased to 8.43 points and validation remains below the submission threshold.

## 2. Experiments

| Run | Reference | Change | Predicted val | Actual val | Observation |
|---|---|---|---:|---:|---|
| A | Starting configuration | Baseline: one 128-unit ReLU layer, SGD, lr 0.01, 10 epochs, no normalization | 50% | 44.96% | Underfit; gradients were reported stable. |
| B | A | `normalize`: false → true | 70% | 88.94% | Much stronger fit; stable gradients; 8.43-point train–validation gap. |

Experiments C onward are not yet recorded, so their predictions, results, and diagnoses are intentionally left out.

### 2b. Presentation figures

Not selected yet. Choose three figures from the learner's own completed runs after C onward are recorded.

## 3. Final configuration

Pending. B is not eligible for submission because its validation accuracy is below 90%. Select a configuration using validation results, then make the required `final` run with `seed_offset=0` and save only if validation accuracy exceeds 90%.

## 4. Uncertainty

Only two experiments are recorded, so the effects of momentum, learning rate, optimizer, batch size, architecture, epochs, dropout, and weight decay have not yet been measured here. Validation performance may also vary with the seed; no seed comparison is recorded.

## 5. If I had 30 more minutes

Pending the learner's own predictions and observations from the remaining notebook experiments.

## Submission checklist

- [ ] C–H and any selected tuning runs completed with a prediction recorded before every run.
- [ ] Final configuration exceeds 90% validation accuracy and is reproduced with `seed_offset=0`.
- [ ] `submission/model.pt` and `submission/config.json` created by `save_submission`.
- [ ] Coach-provided test file received and predictions generated through `L.make_predictions`.
- [ ] Per-class analysis added after a qualifying final run.
- [ ] Three presentation figures selected and explained.
- [ ] Report reviewed and completed by the learner.
