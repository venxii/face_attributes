# Final Model Results (For Professor)

## Final Output

Source log: terminal run from `scripts/train_amps.py`

- Test Accuracy: **87.98%**
- Balanced Accuracy: **87.98%**
- Macro F1: **0.8797**
- Test R2: **0.7931**

This is the AMPS-style multitask run with face branch + metadata + likes-per-day pairwise fusion.

---

## Objective-Specific Saved Runs

Logs saved in `outputs/final_results/`:
- `regression_only.log`
- `classification_only.log`
- `multitask_stratified.log`

### 1) Regression-Only
- MSE: **1.0360**
- RMSE: **1.0178**
- R2: **0.7134**
- Accuracy: **49.94%**
- Balanced Accuracy: **50.00%**
- Macro F1: **0.3331**

### 2) Classification-Only
- Accuracy: **88.34%**
- Balanced Accuracy: **88.35%**
- Macro F1: **0.8833**
- MSE: **179.0145** (not meaningful in classification-only objective)
- R2: **-48.5249** (not meaningful in classification-only objective)

### 3) Multitask + Subscriber-Based Stratified Analysis
- Overall multitask test metrics:
  - MSE: **0.6070**
  - RMSE: **0.7791**
  - R2: **0.8321**
  - Accuracy: **86.26%**
  - Balanced Accuracy: **86.26%**
  - Macro F1: **0.8623**

- Stratified table (`subscriber_count` groups):
  - `small`: meta_mse **3.0367**, full_mse **2.1677**, full_accuracy **0.9333**, full_f1 **0.9124**, mse_gain **+0.8689**
  - `medium`: meta_mse **113.3548**, full_mse **93.9831**, full_accuracy **0.8333**, full_f1 **0.6516**, mse_gain **+19.3717**
  - `large`: meta_mse **0.5213**, full_mse **0.7007**, full_accuracy **0.8645**, full_f1 **0.8645**, mse_gain **-0.1794**

- Hypothesis check:
  - `Delta_small > Delta_large` = **True** (`0.8689 > -0.1794`)
