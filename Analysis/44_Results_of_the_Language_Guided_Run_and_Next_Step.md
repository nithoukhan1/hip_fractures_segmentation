# Report 44: results of the language-guided run (MedSigLIP), and the next step

**Date:** 21 December 2026 · **Step:** 72
**Your message (10:02):** the two runs `A3_text` and `S12_medsiglip` are finished and in `results\_inbox\filed\`.
**Pass rule:** report 43, section 3. It was fixed before the runs and is applied here unchanged.

---

## 0. The short answer

1. **The language-guided run fails the pass rule.**
   - MaskGeo-Net with the text head reaches macro-F1 **.805**.
   - That is lower than the backbone (.825, not significant) and **significantly lower than MaskGeo-Net as filed** (.838, p = .009).
   - It passes only one of the five criteria: it beats the plain MedSigLIP classifier.
2. **The plain MedSigLIP classifier is the weakest of all 62 five-fold runs** (macro-F1 .686). A medical foundation model that never saw a hip or fracture x-ray does not help here. This is the same pattern as DINOv3 and RAD-DINO earlier.
3. **What the text head changed.**
   - It **stopped the network from memorising the labels**: the class loss in the last epoch is .178, against .0007 for MaskGeo-Net.
   - But it **lost Garden I-II femurs**: 10 lost, none gained. The written definition of a non-displaced neck fracture is close in language to that of a displaced one, so the two classes were pulled together.
   - Of the 62 hardest femurs, it gets 1 right.
4. **The language-guided idea is closed.** MaskGeo-Net as filed stays first of 62 runs.
5. **Recommendation, unchanged: write the paper (option A),** with the clinician re-read (option B) if a clinician can give about 2 hours. A decision card is posted.

---

## 1. The two runs against the pass rule

### 1.1 Run facts

| Run | Status | Time | Note |
|---|---|---|---|
| `A3_text` | 5 of 5 folds, exit 0 | 154 min (49 training min per fold) | log shows "Hugging Face access ok", so the real MedSigLIP text embeddings were used |
| `S12_medsiglip` | 5 of 5 folds, exit 0 | 212 min (70 training min per fold) | log shows "Hugging Face access ok"; peak GPU memory 4.2 GB |

Both are filed: register lines 85 and 86, with notes filled in.

### 1.2 Stage 1 criteria for MaskGeo-Net with the text head (out of fold, seed 2026)

| # | Criterion | Needed | Result | Holds? |
|---|---|---|---|---|
| 1 | Macro-F1 | ≥ .850 | .805 | **no** |
| 2 | Better than the backbone (.825), p < .05 | positive, p < .05 | −.021, p = .11 | **no** |
| 3 | Gain over MaskGeo-Net (.838) | ≥ +.010 | −.033 (significantly worse, p = .009) | **no** |
| 4 | Accuracy and Dice | ≥ 88.4% and ≥ .767 | 87.6% and .771 | **no** (accuracy) |
| 5 | Better than the plain MedSigLIP classifier (.686) | higher | +.118, p < .001 | yes |

**Verdict: fails.** Stage 2 (the backbone with the same text head, then two more seeds) is not needed. File: `results/analysis/P_language_guided/stats.md`.

### 1.3 The main numbers, ranked by out-of-fold macro-F1

| Model | Out-of-fold macro-F1 | Accuracy | Dice (all fractured) | Fracture AUC | Test ensemble macro-F1 |
|---|---|---|---|---|---|
| MaskGeo-Net (as filed) | **.838** | **88.9%** | **.777** | **.996** | **.786** |
| Backbone ConvNeXt U-Net (as filed) | .825 | 88.4% | **.777** | .995 | .779 |
| MaskGeo-Net with the text head | .805 | 87.6% | .771 | .983 | .744 |
| Plain MedSigLIP classifier | .686 | 79.4% | no mask | .975 | .666 |

- **Fracture AUC also falls** with the text head (−.012 against the backbone, p = .002; against MaskGeo-Net p < .001). The cosine-based class scores are less sharp for the fracture-or-not decision.
- **On the test set** (210 femurs) the text head is lower too: −.041 against MaskGeo-Net and −.035 against the backbone, neither significant.
- **The deletion test** still shows that MaskGeo-Net with the text head depends on its predicted region: 72.7% of its correct fractured decisions are lost when the region is removed, against 0.4% in the control.

---

## 2. Why it did not work

### 2.1 Where the errors are (out of fold)

| Model | Errors | Fracture against no fracture | Wrong location | Wrong grade, right family | Class loss in the last epoch | Hardest femurs right (of 62) |
|---|---|---|---|---|---|---|
| MaskGeo-Net (as filed) | **116** | 23 | **33** | **60** | .0007 | 0 |
| Backbone ConvNeXt U-Net | 121 | **22** | 34 | 65 | .0016 | 0 |
| MaskGeo-Net with the text head | 129 | 29 | 35 | 65 | .178 | 1 |
| Plain MedSigLIP classifier | 215 | 87 | 56 | 72 | .087 | **9** |

File: `results/analysis/P_language_guided/anatomy.md`.

### 2.2 What the text head fixed and broke against MaskGeo-Net (same femurs)

| True class | Femurs | Fixed | Broken |
|---|---|---|---|
| No fracture | 363 | **7** | 3 |
| Garden I-II | 57 | 0 | **10** |
| Garden III-IV | 254 | 3 | 5 |
| Evans I-II | 134 | 4 | 6 |
| Evans III-V | 199 | 4 | 4 |
| Subtrochanteric | 36 | 0 | 3 |
| **All** | 1,043 | **18** | **31** |

### 2.3 The explanation, step by step

1. **The text head did what it was meant to do mechanically.** Class scores are tied to fixed text prototypes, so the network can no longer push its scores to extremes. The class loss stayed at .178 instead of falling to nearly zero, so the labels were **not memorised**.
2. **But not memorising did not mean being more right.** The femurs MaskGeo-Net gets wrong are wrong because their labels are hard or disputed, not because the network memorised them. Less memorising therefore gave up some easy femurs without winning back hard ones: 18 fixed, 31 broken.
3. **The language prior hurt the rarest neck class.** In text, "non-displaced femoral neck fracture" and "displaced femoral neck fracture" differ by a few words, so their MedSigLIP embeddings are close. The head therefore pulled Garden I-II femurs (57, the smallest neck class) towards Garden III-IV (254). Garden I-II recall fell from .684 to .509. This is exactly the distinction that most needs to be sharp.
4. **MedSigLIP's own image encoder is far behind.** It never saw hip or fracture x-rays. It only adapts its last 2 of 27 blocks, and works at 448 × 448 against our 768 × 512. It misses 69 fractures, against 13 for MaskGeo-Net. Its 9 "hardest femurs right" come with 215 errors overall, so they are not a sign of hidden skill.

---

## 3. Where we stand after 62 five-fold runs

| Rank (of 62, out-of-fold macro-F1) | Model | Macro-F1 |
|---|---|---|
| **1** | **MaskGeo-Net (as filed)** | **.838** |
| 2 | MaskGeo-Net with self-prompted MedSAM refinement | .837 |
| 3 | MaskGeo-Net with the mask-consistent margin loss | .836 |
| 44 | MaskGeo-Net with the text head | .805 |
| 62 | Plain MedSigLIP classifier | .686 |

- Since the pass rule was first set, we have now tried **about twenty** ways of lifting MaskGeo-Net clearly above the backbone: new heads, new encoders, foundation models, losses, pre-training, SAM, and language. **None passed.** Every one hits the same wall: the same hard femurs stay wrong.
- The 2026 literature says the same thing (report 43, section 7). Fine-grained hip fracture classification is limited by how much experts agree on the labels.

---

## 4. The next step

The full option list with odds is in report 43, section 7. After this result it changes only in one way: language-guided classification is now measured and closed.

| Option | What it is | Odds of a significant win over the backbone | My view |
|---|---|---|---|
| **A. Benchmark and label-ceiling paper** | 62-model benchmark, label-ceiling analysis, MaskGeo-Net as best model, FracAtlas, explainability | not claimed; acceptance in a Q3 or Q4 journal about 3 in 4 | **recommended** |
| **B. Clinician re-reads the 148 disputed femurs, then A** | blinded re-read; label agreement; re-score all models | about 1 in 5 | **recommended if a clinician can give about 2 hours** |
| Ensemble as the method | MaskGeo-Net seeds plus backbone plus SegFormer | about 1 in 15; weak novelty | possible add-on to A |
| Any other new network run | synthetic images, label cleaning, test-time augmentation | 1 in 30 to 1 in 40 each | not recommended |

**What this run adds to paper A:**
- a medical foundation-model baseline (MedSigLIP);
- the finding that bounding the class scores stops memorisation but does not raise accuracy, which supports the label-ceiling argument.

The decision card asks you to choose.

---

## 5. Files

- `results/A3_text/`, `results/S12_medsiglip/`: the filed runs (register lines 85-86), notes filled.
- `results/analysis/P_language_guided/stats.md` and `stats.json`: intervals and paired tests (`scripts/run_stats.py`).
- `results/analysis/P_language_guided/anatomy.md`: error types, memorisation, hardest femurs, fixed and broken femurs (`scripts/language_guided_check.py`, new).
- `results/analysis/all_runs_table/table.md`: now 62 five-fold runs (`scripts/all_runs_table.py`, 2 rows added).
- `PROGRESS_LOG.md`, `PROJECT_TRACKER.md`, `GLOSSARY.md`.
