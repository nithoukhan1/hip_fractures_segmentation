# Progress Log (step-by-step)

Newest entries at the top. Each entry: what was done, what it produced, what comes next.

---

## 2027-01-02 · Step 82: both PENGWIN runs paused after epoch 2 (false alarm); training now restarts its process every 3 epochs

**Asked (person, 2027-01-02):** filed `results_Q1_pengwin_querynet.zip` and `results_P2_pengwin_baseline_long_r2.zip` with their notebooks.

**Found**
1. Both paused cleanly after epoch 2 of 12, with checkpoints saved: "LOW MEMORY". The measure of Step 81 counted the file cache (X-rays already read, which the system frees by itself) as used memory, so the alarm was false.
2. The log still shows real growth: the training process grows by about 4 GB per epoch (7.4 to 11.6 GB from the end of epoch 1 to the end of epoch 2, with the workers stopped), about 1.7 MB per batch. At that rate the 30 GB machine runs out after about 5 epochs, which matches the first kill (Step 81). The data loading alone does not grow (CPU check).
3. Speeds: baseline 18 to 25 images per second (35.7 in the first attempt), Fragment Query Network 14.1 (estimated 25 to 30).

**Done**
1. The memory measure now counts only memory the system cannot take back (anonymous + shared memory of the container), and reports the training process and the workers by PSS.
2. `--epochs-per-process 3`: the training runs in a fresh child process every 3 epochs, continuing from the checkpoint in the same session. Whatever grows in the training process is released every 3 epochs.
3. The checkpoint search now skips only the dataset folder.
4. Tests: an uninterrupted run, a run in 1-epoch processes, and a paused + resumed run all give byte-identical results.
5. Both runs keep their names, so they continue from their epoch-2 checkpoints.

**Next**
- The person continues both runs: attach each paused version's output and Save Version with the same RUN.

---

## 2027-01-02 · Step 81: the longer baseline run was stopped; fixed and re-run as P2_pengwin_baseline_long_r2

**Asked (person, 2027-01-02):** filed `results_P2_pengwin_baseline_long.zip` and its notebook.

**Found**
1. The ceiling check repeated exactly (fragment IoU .9371, 0.268 fused per image), so the seeded setup works.
2. Training ran at 35.7 images per second. After epoch 5 of 12 (128 minutes) the training process was killed (exit code -9). The launcher itself survived and zipped the outputs. That pattern is the usual sign of the system's out-of-memory killer. No checkpoint was kept, because this run had no `--resume` (register line 88).

**Done**
1. Data-loader workers are now started fresh every epoch, and large freed arrays go back to the system at once (glibc mmap threshold fixed at 1 MB, trim after each epoch). This way memory cannot build up over a long run.
2. RAM is printed every 500 batches and after every epoch, so a new stop can be diagnosed.
3. A checkpoint is kept after every epoch in every run. If less than 2 GB of RAM is free at the end of an epoch, the run pauses cleanly. `--resume auto` continues it in the next session.
4. Re-tested: a paused and resumed CPU run is still byte-identical to an uninterrupted one, and gives the same result as before the change.
5. New run `P2_pengwin_baseline_long_r2` (same settings plus resume). `Q1_pengwin_querynet` has the same protection.

**Next**
- The person runs `P2_pengwin_baseline_long_r2`, then `Q1_pengwin_querynet`.

---

## 2027-01-01 · Step 80: Fragment Query Network built (the proposed method), pilot rule fixed

**Asked (person, 2027-01-01):** full epochs and repeatable runs for the longer baseline; resume for runs over Kaggle's 12 hours; then "yes" to writing the code of the proposed slot model (go-ahead card: "Yes, PENGWIN + query decoder").

**Done**
1. Longer baseline `P2_pengwin_baseline_long`: 12 full epochs of the 40,000 training views, seeded order and augmentation, deterministic cuDNN. Two CPU runs were byte-identical.
2. Checkpoint after every epoch, time limit and `--resume auto` (from an attached earlier output). A paused and resumed CPU run is byte-identical to an uninterrupted one. Optional run `P3_pengwin_baseline_100` (100 full epochs over 3 sessions).
3. Fragment Query Network (`src/pengwin/querynet.py`, `--model querynet`): ConvNeXt-Tiny U-Net pixel decoder, 3 x 10 anatomy-conditioned slots, anatomy-masked attention, Hungarian matching per bone, fracture-line head. 6 new unit tests pass (11 PENGWIN tests in all). It learned two touching fragments separately in a CPU check; the smoke run works. Run `Q1_pengwin_querynet`.
4. Pilot rule fixed (`Analysis/51` section 5).

**Next**
- The person runs `P2_pengwin_baseline_long`, then `Q1_pengwin_querynet`.

---

## 2027-01-01 · Step 79: PENGWIN X-ray headroom results

**Asked (person, 2027-01-01):** ran `P1_pengwin_headroom` on Kaggle and filed the zip and notebook in `results\_inbox\filed\`.

**Done**
1. Filed the run (register line 87, 75 minutes, exit code 0).
2. Judged it against the rule of `Analysis/49` section 5 (`Analysis/50`): the ceiling of the best entries' encoding is fragment IoU .937, with .27 fused fragments per image even on true labels. All four headroom criteria hold, so it is a GO for the query-based fragment decoder. The baseline scored .685, which is below the .70 credibility bar, so it gets fixed first.
3. Added run `P2_pengwin_baseline_long` (the same baseline trained 3 times longer, about 4 hours) and the option to report other smallest-fragment sizes.

**Next**
- The person confirms PENGWIN X-ray, then launches `P2_pengwin_baseline_long`. In parallel: build and smoke-test the query-based fragment decoder.

---

## 2027-01-01 · Step 78: PENGWIN X-ray novelty check and headroom run (built, not launched)

**Asked (coordinator, on the person's behalf, 2027-01-01):** go on with the cheap steps that can be undone: the novelty check of the three designs and the headroom run. The full study waits for the person's dataset confirmation.

**Done**
1. Step 76 finished: the person ran the check on Kaggle and the copy is VERIFIED (100,000 of 100,000 names and sizes match the official zip, 0 of 2,000 CRC differences).
2. Novelty check (`Analysis/49` section 3): no query-based set decoder for fracture fragments in X-ray was found, so it is the main candidate. Depth-aware decoding needs re-simulation (the X-ray release has no geometry), so it is kept as a later add-on. Anatomy-conditioned queries become a part of the main candidate.
3. Headroom run built: `scripts/pengwin_headroom.py`, `src/pengwin/`, `splits/pengwin_folds_v1.csv`, Kaggle run `P1_pengwin_headroom`. It has a representation ceiling check (true labels through the primary + secondary encoding of the best entries) and a ConvNeXt U-Net of that family. `tests/test_pengwin.py` 4 of 4 pass; the smoke run on fake data writes all outputs.
4. Decision rule fixed before the run (`Analysis/49` section 5).

**Next**
- The person confirms PENGWIN X-ray, then launches `P1_pengwin_headroom` (about 2 hours on 2 x T4).

---

## 2027-01-01 · Step 77: literature on the PENGWIN dataset

**Asked (person, 2027-01-01):** every article that used the dataset, the SCI journals, gaps, solutions, models, training, results and the state of the art.

**Done**
1. Searched Consensus (90 records), PubMed, arXiv, Springer, IEEE, grand-challenge and GitHub. OpenAlex and Semantic Scholar citation lists are blocked from the session.
2. X-ray task: only three works (the TMI challenge summary, the LME team's BVM 2025 paper, a Bologna master's thesis). State of the art: SMILE two-stage nnU-Net, fragment IoU .7736 on the hidden test. Five team methods tabulated with failure modes (overlap, small fragments, false fragments).
3. CT task: seven works listed separately (two SCIE journals; several merge fragments into bones).
4. Correction: overlapping multi-label output is not new (MedIG already has 10 overlapping channels per bone). Candidate ideas: query-based per-bone fragment decoder, occlusion-aware decoding with CT-derived ordering, anatomy-conditioned queries; all need a novelty check. Wrote `Analysis/48`.

**Next**
- The Kaggle copy check (Step 76), then the headroom run with four numbers (overlap IoU, small-fragment IoU, false fragments, SMILE baseline on our split).

---

## 2027-01-01 · Step 76: check of a Kaggle copy of the PENGWIN X-ray training set

**Asked (person, 2027-01-01):** verify the Kaggle dataset `anaklusm0s/xray-pengwin` (path `/kaggle/input/datasets/anaklusm0s/xray-pengwin`).

**Done**
1. Kaggle metadata (public API): version 1, uploaded 2024-08-11, 81.10 GB, no description or source, licence shown as Apache 2.0. The official Zenodo release (record 10913196, v1.0.0, 2024-04-03) is CC BY 4.0, 35 GB zipped, 100 CTs x 500 views, uint32 multi-label masks.
2. Size check: 100,000 files (50,000 images + 50,000 labels) at 802,950 bytes each = 80.30 GB; the remaining 0.81 GB fits about 1,000 more files, matching the extra "Single example" folder. So the size is consistent with the complete training set, but the content is not yet proven.
3. Wrote `scripts/check_pengwin_kaggle_copy.py`: counts, pairing, 100 CTs x 500 views, pixel format, label bits, overlap share, and a comparison with the official train.zip read from Zenodo by range requests (names, byte sizes, CRC-32 of 2,000 files; pixel comparison when bytes differ). Tested on fake data: it catches a one-byte change.

**Next**
- Person runs the check on Kaggle (CPU, Internet on) and returns `pengwin_copy_check.json`.

---

## 2027-01-01 · Step 75: open fracture segmentation datasets for a Q1 segmentation paper

**Asked (person, 2027-01-01):** chose "discuss another direction" on the Step 74 card; aim is a segmentation paper for the PhD; open to switching to another open bone fracture segmentation dataset.

**Done**
1. Searched for every open fracture dataset with real fracture masks: HUSJA-UA, FracAtlas, PENGWIN X-ray (synthetic, 50,000 training images, overlapping fragment masks, CC BY 4.0), PENGWIN CT (150 scans), RibFrac (660 CT); GRAZPEDWRI-DX SAM3 masks announced but not released.
2. Wrote `Analysis/47`: comparison table, what each option means, odds. Recommended PENGWIN X-ray pelvic fragment segmentation (best fragment IoU .774, overlap named as the open problem) with three stop-rule checks first (novelty, data move, fold-0 headroom by overlap); hip work kept as a second paper.

**Next**
- Person's choice on the card.

---

## 2026-12-31 · Step 74: the architecture-level Q1 plan, project review and full framework

**Asked (person, 2026-12-31):** architectural novelty (known techniques combined or modified) at SCI JCR Q1 level that outperforms the state of the art using our dataset; deep literature check; review of the whole project with lessons; full plan from framework to submission.

**Done**
1. Measured a new gap on saved predictions (`results/S10_m0_convnext_unet/per_case_*.csv`): out of fold, predicted outlines are the right size (median predicted/true area 0.96), but on the committee-reviewed test set neck outlines are 1.64 (Garden III-IV) to 1.93 (Garden I-II) times too large; neck test Dice .69-.70 against .77 out of fold. This is an annotation-protocol shift inside HUSJA-UA, and the reason no model reaches the article's test Dice .77.
2. Literature re-checked (Hermes CVPR 2024, Chen CVPR 2024, D-Persona CVPR 2024, smooth morphological layers 2022, Chung 2025, PelFANet 2026, FracDet-v11 2026 and others; 20 DOIs verified, none retracted). No fracture work models annotation extent across datasets.
3. Wrote `Analysis/46`: project review (10 lessons, 7 workflow rules), the Q1 checklist, headroom map, 7 candidate architectures with odds, the Protocol-Aware Evidence Network (evidence decoder, protocol-conditioned FiLM, nested morphological renderers, box and label adapters, evidence-pooled MaskGeo-Net heads, few-shot protocol fitting), code plan, eight experiments (headroom pre-check, pilot, main runs, ablations, protocol adaptation, external hips, explainability, efficiency), baselines, figures, manuscript plan and 10-week timeline.
4. New headroom pre-check fixed before any run: post-hoc renderer on the filed ConvNeXt U-Net, k = 10 test femurs, 20 draws; keep the committee-protocol claim only if mean test Dice gain is at least +.02. Pilot rule of Step 73 unchanged.

**Next**
- Person's decision on the card. If approved: headroom pre-check script and build (about 3 days), then the pilot.

---

## 2026-12-21 · Step 73: a new Q1, method-based idea proposed

**Done (you)**
- Asked to change the research idea completely: one SCI JCR Q1, method-based paper is a PhD requirement (10:19).

**Done (me)**
- Wrote `Analysis/45_A_New_Q1_Method_Idea_Protocol_Aware_Fracture_Learning.md`: the Q1 checklist, why a hip-only method cannot pass it (labels and outline style set the ceiling, measured over 72 steps), the 2024-2026 literature, four ideas ranked with odds, and the recommended one in full.
- **Recommended: Protocol-Aware Fracture Network.** One model learns from several public fracture X-ray datasets that annotate fractures differently (HUSJA-UA region outlines, FracAtlas tight polygons, GRAZPEDWRI-DX boxes). It separates the fracture evidence from each dataset's drawing style through small per-dataset annotation renderers, and fits a new dataset's style from 5 to 20 images. Gain claimed on FracAtlas and in cross-dataset use; non-inferiority on hips.
- **Pilot first, pass rule fixed before any code** (section 6.2): on FracAtlas fold 0, Dice at least +.03 over a FracAtlas-only model and +.02 over naive pooling, AUC not more than .01 lower; on hip fold 0, macro-F1 at least .807 and Dice at least .745. About 11 GPU-hours. If rule 1 fails, the idea stops.
- Odds stated plainly: about 1 in 2 for the pilot, about 1 in 4 overall for a Q1 paper.

**Next**
- Your choice on the card. If approved: I build the loaders, renderers and tests (2-3 days); you upload the FracAtlas folder (335 MB) as a private Kaggle dataset.

---

## 2026-12-21 · Step 72: the language-guided run filed; it fails the pass rule

**Done (you)**
- Added the Hugging Face token to Kaggle, ran `A3_text` (154 min) and `S12_medsiglip` (212 min), and sent the zips (10:02).

**Done (me)**
- Filed both (register lines 85-86; notes filled). All-runs table: 62 five-fold runs.
- **Fails the rule of `Analysis/43` section 3.** MaskGeo-Net with the text head .805: −.021 against the backbone (p = .11), −.033 against MaskGeo-Net (significantly worse, p = .009), accuracy 87.6%; only criterion 5 holds (+.118 over the plain MedSigLIP classifier). Plain MedSigLIP classifier .686, last of 62.
- Why: the text head stops memorisation (last-epoch class loss .178 against .0007) but fixes 18 femurs and breaks 31, mostly Garden I-II (10 lost, none gained), whose written definition is close to the displaced neck fracture's. 1 of the 62 hardest femurs right. New script `scripts/language_guided_check.py`.
- Language-guided idea closed. Recommended again: paper A, with B if a clinician can help. Decision card posted.

**Next**
- Your choice on the card.

---

## 2026-12-19 · Step 71: the language-guided run (MedSigLIP) built and tested; pass rule fixed; remaining options listed

**Done (you)**
- Chose the language-guided model run on the decision card and asked what other options remain (15:13).

**Done (me)**
- **Pass rule fixed before any run** (`Analysis/43` section 3): MaskGeo-Net with the text head must reach macro-F1 ≥ .850, beat the ConvNeXt backbone with p < .05, gain ≥ +.010 over MaskGeo-Net (.838), keep accuracy ≥ 88.4% and Dice ≥ .767, and beat the plain MedSigLIP classifier. Stage 2 only if it passes: the backbone with the same text head, then 2 more seeds.
- Built `src/femurseg/textguide.py`: written Garden and Evans class definitions, MedSigLIP text embeddings (computed once, cached), a text-matching class head for MaskGeo-Net, and a partly frozen MedSigLIP image classifier. Launcher: a Hugging Face access check that stops with "NO MODEL ACCESS" and the three steps if the token is missing. Two launcher entries: `A3_text`, `S12_medsiglip`.
- Checks: 9 new unit tests and the related older ones pass (66); CPU end-to-end run of both entries passes, also with transformers 4.57; ConvNeXt MaskGeo-Net and U-Net outputs byte-identical (34 of 34 files).
- Remaining options listed with odds (`Analysis/43` section 7), with the December 2026 literature (ensembles and test-time augmentation gave no consistent gain in a new hip study; labels remain the limit).

**Next**
- You: accept the MedSigLIP terms on Hugging Face, create a Read token, add it to Kaggle as the secret `HF_TOKEN`; merge PR 51; launch `A3_text` (about 2.5 h) and `S12_medsiglip` (about 5.5 h) from `main`, Internet on; zips to `results\_inbox\`.
- Me: file and judge them by `Analysis/43` section 3.

---

## 2026-12-13 · Step 70: the new encoders filed; both fail; completely new ideas checked

**Done (you)**
- Ran `A3_swinb` (406 min) and `A3_mambavision` (182 min) on Kaggle and sent the zips (13:42).

**Done (me)**
- Filed both (register lines 83-84; notes filled). All-runs table: 60 five-fold runs.
- **Both fail the rule of `Analysis/41` section 3.** MaskGeo-Net on Swin-Base .808 (−.017 against the backbone, p = .21; accuracy 87.3%). MaskGeo-Net on MambaVision-Tiny .786, significantly worse than the backbone (p = .015) and than MaskGeo-Net on ConvNeXt (p < .001); Dice .756. Stage 2 not needed. Architecture direction closed; MaskGeo-Net on ConvNeXt stays first of 60.
- Why: grade errors within the family rose (60 → 69 and 72); only 5 and 4 of the 62 hardest femurs right; class loss still near zero (labels memorised).
- Completely new ideas checked (`Analysis/42` section 4): selective prediction pre-checked on saved predictions, no room (40 of the 62 hardest femurs are among the most certain 80%; `scripts/selective_check.py`); no open hip x-ray fracture dataset besides FracAtlas; 2026 literature: fine-grained fracture classification bounded by expert disagreement.
- Recommended: Option A, a data-centric benchmark paper with MaskGeo-Net as the best model; plus Option B (a clinician re-reads the 148 disputed femurs, about 2 hours) if possible. Decision card posted.

**Next**
- Your choice on the card.

---

## 2026-12-12 · Step 69: MaskGeo-Net on two new encoders (Swin-Base, MambaVision) built; pass rule fixed

**Done (you)**
- Chose to try a new architecture (Mamba or larger transformers) before a completely new idea (16:38).

**Done (me)**
- Picked one encoder per family: **Swin-Base** (larger transformer, ImageNet-22k, 88 million parameters) and **MambaVision-Tiny** (hybrid Mamba-transformer, NVIDIA CVPR 2025, 32 million). Not MambaOut (it has no Mamba inside), not Swin-Large (beyond 12 hours), not MaxViT (window sizes do not fit 768 × 512).
- **Pass rule fixed before any run** (`Analysis/41` section 3): stage 1 per encoder = macro-F1 ≥ .850, better than the ConvNeXt backbone with p < .05 after Holm across the 2 encoders, ≥ +.010 over MaskGeo-Net on ConvNeXt (.838), accuracy ≥ 88.4% and Dice ≥ .767. Stage 2 only if one passes: ≥ +.010 over the plain U-Net on the same encoder, then 2 more seeds.
- Built `src/femurseg/encoders.py` (both encoders in the same U-Net decoder and MaskGeo-Net heads; Mamba's selective scan in plain PyTorch, float32, so no compiled extension is needed). Launcher field `pip_nodeps` (MambaVision installed without its old pinned requirements). Four launcher entries.
- Checks: 7 new unit tests pass with the related older ones; CPU end-to-end run of all four entries passes; ConvNeXt MaskGeo-Net and ConvNeXt U-Net predictions byte-identical to the code before.

**Next**
- You: merge PR 50, launch `A3_swinb` (about 8 h) and `A3_mambavision` (about 5.5 h) from `main`, Internet on; zips to `results\_inbox\`.
- Me: file and judge them by `Analysis/41` section 3. If neither passes, the architecture direction closes and we go to a completely new idea.

---

## 2026-12-12 · Step 68: the loss run filed; it fails the pass rule; options checked

**Done (you)**
- Ran `A3_lossmc` and `S10_lossmc` on Kaggle (148 and 147 min) and sent the zips. Asked for the options if it fails (architecture or a completely new idea, latest literature).

**Done (me)**
- Filed both (register lines 81-82; notes filled). All-runs table: 58 five-fold runs.
- **Fails the rule of `Analysis/38` section 5** (criteria 1-3 fail): MaskGeo-Net with the new loss .836 (needed .850); +.010 over the backbone (p = .40); −.002 against MaskGeo-Net as filed. Criteria 4 (+.010 over the backbone with the same loss) and 5 (88.7%, Dice .770) met.
- Why: false alarms fell 10 → 2, but grade errors stayed 60 → 60 and missed fractures rose 13 → 24; the class loss was already about .0003 by epoch 45 (memorised). The backbone with the same loss: macro-F1 unchanged (.825), Dice .784 (highest of 58 runs, not significant).
- Literature check (12 December): HUSJA-UA still used only by the base article; Garden grading falls to 79% on an external hospital even with 10,010 images (Frontiers in Medicine 2026); CNNs match or beat Mamba and transformers in 2025 benchmarks; diffusion images help mainly with very little real data; reader agreement limits grading in every study.
- `Analysis/40`: options with odds (architecture 1 in 50, vision-language 1 in 100, diffusion images 1 in 30, re-labelling with a clinician 1 in 5); recommended: write the paper. `scripts/loss_run_check.py`, `results/analysis/P_loss_run/`.

**Next**
- Your choice: write the paper (recommended), or one of the options in `Analysis/40` section 4.

---

## 2026-12-12 · Step 67: the loss run built (mask-consistent margin loss)

**Done (you)**
- Chose "One loss run first" (13:43).

**Done (me)**
- New option `--lossmc` (off by default), `src/femurseg/lossmc.py`: label-distribution-aware margins on the class output (largest margin 0.5, for the rarest class) with class-balanced weights (β 0.999) from epoch 46 of 60, plus a two-way mask-class consistency term (weight 0.1). Network, mask loss and predictions unchanged.
- Runs in `kaggle/runs.json`: `A3_lossmc` (MaskGeo-Net) and `S10_lossmc` (backbone with the same loss, the fairness control), seed 2026.
- Checks: 50 unit tests pass (5 new); CPU end-to-end run of both passes; with the option off, every prediction file of MaskGeo-Net and the backbone is byte-identical to the code before.
- `Analysis/39`: plain-words description, the real margins and weights, the pass rule of `Analysis/38` section 5 unchanged, launch steps.

**Next**
- You: merge PR 49, launch both runs (about 150 min each, can run together), put the two zips and notebooks in `results\_inbox\`.

---

## 2026-12-12 · Step 66: can a new loss function beat the backbone? (analysis only, nothing built)

**Done (you)**
- Asked whether loss-function changes were tried, and whether a new loss could beat the backbone and be a contribution.

**Done (me)**
- Listed the nine loss-side runs already made (logit-adjusted hierarchy, label smoothing, self-distillation, outline weights, early-learning regularisation, boundary and distance losses, peer distillation, mask-loss weighting, margin loss): none beat the backbone; three were significantly worse.
- New `scripts/loss_headroom_check.py` (no training, filed predictions of three seeds of each model) → `results/analysis/P_loss_headroom/`:
  - best class offsets and threshold, fitted by nested cross-validation (optimistic stand-in for class-balanced, focal, LDAM and logit-adjusted losses): MaskGeo-Net .824 / .819 / .805 against .838 / .821 / .827 as trained (lower in every seed);
  - grade errors inside a family are about half of all errors, but every family has only two grades, so an ordinal loss equals binary cross-entropy;
  - errors that disagree with the model's own mask: MaskGeo-Net 1 / 0 / 13, backbone 4 / 9 / 4; fixing all of them gives MaskGeo-Net .839 / .821 / .845 (below the line in every seed) and helps the backbone more.
- `Analysis/38`: no loss family has measured room; recommended writing the paper. One optional design (mask-consistent margin loss, two runs including the backbone with the same loss) with a pass rule fixed first; odds about 1 in 25.

**Next**
- Your choice: write the paper (recommended), or the one loss run of `Analysis/38` section 5.

---

## 2026-12-11 · Step 65: the SAM run filed; it fails the pass rule

**Done (you)**
- Ran `A3_medsam` on Kaggle (29 min) and sent the zip.

**Done (me)**
- Filed it (register line 80; notes filled). The filed MaskGeo-Net weights were reproduced exactly (same class for all 1,043 femurs).
- **Fails the rule of `Analysis/35` section 4 on three of four criteria:** macro-F1 .837 (needed .850); +.011 over the backbone (p = .35); −.001 against MaskGeo-Net; Dice .766. Only accuracy (88.7%) is met.
- Why: MedSAM changed the class of only 15 femurs; its outlines were slightly better on detected fractures (Dice .798 against .792), but the scores became more extreme and 27 fractures fell below the new threshold (13 before). As the perfect-outline test predicted.
- `Analysis/37`; statistics `results/analysis/P_medsam_run/`; all-runs table 56 five-fold runs.

**Next**
- Recommended: start the paper (journal shortlist, figures run, manuscript).

---

## 2026-12-11 · Step 64: the SAM run built and checked (MaskGeo-Net with self-prompted MedSAM refinement)

**Done (you)**
- Chose "One SAM run first".

**Done (me)**
- Built `src/femurseg/medsam.py` and the options `--trained-weights`, `--medsam`, `--medsam-id`, `--medsam-epochs` and the extra test `unrefined` in `scripts/train_net.py`. The filed MaskGeo-Net weights (seed 2026) are loaded unchanged; a box around MaskGeo-Net's own predicted region prompts MedSAM (`wanglab/medsam-vit-base`); MedSAM's mask decoder is fine-tuned on each fold's training femurs; the heads read the refined outline.
- Checks: 45 unit tests pass (5 new); MaskGeo-Net training byte-identical to the last commit; CPU end-to-end run passes, and its unrefined predictions equal the trained model's exactly.
- Run `A3_medsam` (about 75 min) in `kaggle/runs.json`; `Analysis/36` (modules in plain words, pass rule of `Analysis/35` section 4 unchanged, launch steps).

**Next**
- You: merge the pull request and launch `A3_medsam` with the FracAtlas-geometry dataset attached and Internet on.

---

## 2026-12-11 · Step 63: can SAM help beat the backbone on the main dataset? (research, no runs)

**Done (you)**
- Asked for the SegFormer runs' results on the main dataset; said beating the backbone must happen on HUSJA-UA, not only on FracAtlas; asked whether SAM or another frontier segmentation model can help and how to make it novel.

**Done (me)**
- Main dataset, seed 2026: MaskGeo-Net .838, backbone .825, SegFormer-B2 .817, plain-head SegFormer-B2 .805, MaskGeo-Net on SegFormer-B2 .791.
- Research: SAM, SAM 2, MedSAM (x-ray included), MedSAM2 (no plain x-ray) are prompt-based segmenters; SAM's encoder did not beat ImageNet pretraining for medical classification (only DINOv2 did); our RAD-DINO and DINOv3 trials were significantly lower; the best recent Garden study needed AP plus lateral views and CT labels.
- **Measured limit:** with the perfect (annotators') outline, MaskGeo-Net reaches .845, .834, .837; significance over the backbone needs .850, .847, .845. No segmenter, SAM included, can pass.
- `Analysis/35`: plain-words answer, the one SAM design worth trying (self-prompted MedSAM refinement; pass rule fixed; about 1 in 20), and the honest claims the paper already has on the main dataset (significantly beats the published state of the art; ahead of the backbone on the means and on the test set in 3 of 3 seeds).

**Next**
- You: choose between writing the paper now (recommended) and one SAM run (decision card).

---

## 2026-12-11 · Step 62: MaskGeo-Net on SegFormer-B2 filed; stage 1 fails; MaskGeo-Net beats its backbone on FracAtlas

**Done (you)**
- Ran `A3_segformer` and `S09_segformer_plainhead` on Kaggle and sent the zips and notebooks.

**Done (me)**
- Filed both runs (exit code 0, 166 min each; register lines 78 and 79; notes filled).
- **Stage 1 of `Analysis/33` fails on all three criteria:** MaskGeo-Net on SegFormer-B2 .791 against .805 (plain head) and .817 (original SegFormer-B2); Dice .765. The SegFormer-trunk direction stops; MaskGeo-Net on ConvNeXt stays the proposed model.
- Why: coarser SegFormer mask; even the released mask gives only .814; a class head on SegFormer is weaker than reading the 6-colour mask; 60 of the 62 systematic errors stayed.
- **New finding (checked after the runs):** on FracAtlas, the MaskGeo-Net head beats its own seed-matched backbone in 4 of 4 pairs, significantly in 3 (Holm p < .001; 2 of 3 ConvNeXt seeds): accuracy .939 against .723 (SegFormer), .912 against .723 and .797 against .635 (ConvNeXt), with equal sensitivity and equal AUC. Mechanism: the plain head calls "fracture" on healthy hips where its own mask is empty; MaskGeo-Net's decision follows its mask.
- The deletion test repeats on SegFormer: +16.0 points (p < .001).
- `Analysis/34`; new `scripts/fracatlas_heads_check.py` (`results/analysis/P_fracatlas_heads/`); statistics `P_segformer_trunk_stage1`, `P_segformer_trunk_interpretability`; all-runs table 55 five-fold runs.

**Next**
- You: choose how to use the FracAtlas finding (decision card).

---

## 2026-12-11 · Step 61: backbone against SegFormer-B2; MaskGeo-Net built on SegFormer-B2 (plan and pass rule first)

**Done (you)**
- Asked how the backbone compares with SegFormer-B2, and to try MaskGeo-Net with SegFormer-B2 as its backbone, so that it beats its own backbone.

**Done (me)**
- Compared the backbone and SegFormer-B2 over three seeds. The ConvNeXt U-Net wins on the 5-fold data (macro-F1 .822 against .812; ensemble .841 against .813, significant; Dice .778 against .767). SegFormer-B2 wins on the test set (.784 against .765) and on FracAtlas (specificity .93 against .67).
- Fixed the plan and the pass rule before any run (`Analysis/33` section 4). Stage 1: at least +.010 macro-F1 over both the plain-head SegFormer-B2 and the original SegFormer-B2 (seed 2026), and Dice at least .767. Stage 2: seeds 3026 and 4026; significant in at least 2 of 3 seeds.
- Built the SegFormer trunk for MaskGeo-Net and a plain-head SegFormer-B2 (the fair backbone) in `src/femurseg/slg.py`. ConvNeXt MaskGeo-Net is bit-identical to before. 40 unit tests pass (5 new); a CPU end-to-end run of both runs passes.
- Added runs `A3_segformer` and `S09_segformer_plainhead` (about 3.5 h each, with FracAtlas).

**Next**
- You: choose on the decision card; merge the pull request; launch both runs (`Analysis/33` section 6).
- Me: file the runs and apply the stage-1 rule.

---

## 2026-12-11 · Step 60: last round filed; neither arm passes; MaskGeo-Net final

**Done (you)**
- Ran the four last-round runs on Kaggle and sent the zips and notebooks.

**Done (me)**
- Filed `A3_selfpretrain`, `S10_selfpretrain`, `A3_elr`, `S10_elr` (exit code 0, five folds each; register lines 74 to 77; notes filled).
- Judged both arms by the rule of `Analysis/30` section 7. **Neither passes; both made MaskGeo-Net worse:**
  - self-supervised pre-training: macro-F1 .808 (−.030 against MaskGeo-Net, −.019 against the backbone with the same pre-training);
  - early-learning regularisation: .792 (significantly lower than MaskGeo-Net, −.045, p = .002);
  - the backbone hardly changed (+.001 and −.011).
- Why: the pre-training learned to redraw x-rays (loss .88 to .39) but grades were still memorised by epoch 40; the regularisation's running target followed the memorised prediction (term −7.2); the 62 systematic errors stayed in every run (60 to 61 wrong); only model-specific errors changed (up from 19 to 34 to 41).
- `Analysis/32`; new `scripts/last_round_table.py` (`results/analysis/P_last_round_table/`); statistics `results/analysis/P_last_round_vs_backbone/`; all-runs table now 53 five-fold runs.

**Next**
- Hard stop reached: MaskGeo-Net is final. Your choice on resuming the paper (decision card).

---

## 2026-12-10 · Step 59: last round built and checked; launch guide; datasets, augmentation and citing articles

**Done (you)**
- Chose all four runs of report 30 (`A3_selfpretrain`, `S10_selfpretrain`, `A3_elr`, `S10_elr`); put the write-up on hold; asked about augmentation, open datasets and the 25 citing articles.

**Done (me)**
- Built self-supervised pre-training (masked image modelling of the whole U-Net on each fold's training x-rays, mask re-applied after every encoder stage) and early-learning regularisation (NeurIPS 2020) as two training options, for both MaskGeo-Net and the backbone.
- Checks: 6 new unit tests (no leak under hidden patches; only encoder and decoder change; the ELR term equals the paper's formula); 34 pass; CPU end-to-end run of all four runs passes; without the options, predictions are byte-identical to `main`.
- Four runs added to `kaggle/runs.json`; launch guide in `Analysis/31` section 2.
- Research (`Analysis/31` sections 4 to 6): augmentation (artifact simulation and random erasing fit, held until the round returns; mixup, CutMix and copy-paste conflict with the geometry or the labels); open datasets (no other graded hip set; Hip-35 is synthetic; the rest private or tiny); citing articles (none used HUSJA-UA; OccuNet, *Radiology* 2026, supports in-domain self-supervised pre-training).

**Next**
- You merge PR 46 and launch the four runs; then I file and judge them by the pass rule of report 30, section 7.

---

## 2026-12-10 · Step 58: why every push idea failed, what we are missing, and one last plan

**Done (you)**
- Asked why each idea of the push phase failed, and for deep research on how MaskGeo-Net can beat its backbone (architecture, training or data level, including completely new directions such as unsupervised learning).

**Done (me)**
- Explained the six failures one by one (`Analysis/30` section 1): each changed how the network reads the same image with the same labels; none added information.
- New headroom analysis over the 38 strong five-fold runs (`scripts/headroom_check.py`, `results/analysis/P_headroom_check/`):
  - 62 femurs are wrong in at least 90% of runs; MaskGeo-Net and the backbone share them all;
  - they are the decisions specialists disagree on (stable against unstable trochanteric 22, neck against trochanteric 17, Garden grade 9);
  - the majority vote of all 38 networks reaches only .844, while significance over the backbone needs about .847.
- Missing information: lateral view, CT-confirmed or second-reader labels, patient identifiers, more graded images; none is in the dataset.
- Literature: architecture level exhausted; two untried training directions (early-learning regularisation, NeurIPS 2020; self-supervised masked-image pre-training on our own x-rays, CVPR 2023 / ICLR 2023); semi-supervised learning blocked (no openly downloadable adult hip x-rays).
- Proposed one last round (4 runs, about 14 GPU h; each recipe on both MaskGeo-Net and the backbone), pass rule fixed in `Analysis/30` section 7, honest odds about 1 in 12; and writing in parallel with the interpretable-by-design framing.

**Next**
- Your choice on the decision card. If approved: build and check the code, then you launch the four runs.

---

## 2026-12-10 · Step 57: final round filed (neither passes); fair three-seed comparison

**Done (you)**
- Ran the five final-round runs on Kaggle and sent the zips and notebooks: MaskGeo-Net with DySample (`A3D_dysample`), MaskGeo-Net with a dual encoder (`A3F_dual_encoder`), the backbone with seeds 3026 and 4026, and SegFormer-B2 with seed 4026.

**Done (me)**
- Checked and filed all five runs (exit code 0, five folds each; register lines 69–73). The three baseline runs also ran on FracAtlas.
- Judged both candidates against the pass rule fixed in report 28. **Neither passes:**
  - MaskGeo-Net with DySample: out-of-fold macro-F1 .834 (needs .850); against the backbone +.008, p = .54.
  - MaskGeo-Net with a dual encoder: .793; significantly lower than MaskGeo-Net (p = .002).
  - By the hard stop of report 28, the architecture search is closed. MaskGeo-Net stays unchanged; both candidates go in the supplement as extensions examined.
- Redid the comparison with three seeds of the backbone and SegFormer-B2 (the rule of report 22, seed-matched):
  - Mean out-of-fold macro-F1: MaskGeo-Net .829 ± .008, backbone .822 ± .003, SegFormer-B2 .812 ± .008.
  - Verdicts unchanged: significantly better than 5 of 10 baselines on macro-F1 and 7 of 10 on accuracy; numerically higher than SegFormer-B2; comparable with the backbone.
  - Three-seed ensembles: backbone .841, MaskGeo-Net .834 (not significant). Reported honestly.
  - Region deletion against the new backbone seeds: +15.3 and +19.0 points (p < .001 both).
  - FracAtlas, mean of three seeds: specificity .82 (MaskGeo-Net) against .67 (backbone) and .93 (SegFormer-B2).
  - Test set, one model per fold, mean of three seeds: macro-F1 .789 (MaskGeo-Net), .784 (SegFormer-B2), .765 (backbone).
- Wrote `Analysis/29`; new script `scripts/three_seed_rule.py`; `scripts/push_round_table.py` now also builds the final-round table; full tables, FracAtlas table and all-runs table regenerated with the new seeds.

**Next**
- Paper work: journal short list, Kaggle figures run (overlays, Grad-CAM, deletion example), confusion matrices and ROC curves, manuscript.

---

## 2026-12-10 · Step 56: 100-epoch run filed (fails); research on how to push MaskGeo-Net further, and a final plan

**Done (you)**
- Sent the 100-epoch run (`A3_geometry_e100`). Asked to keep pushing beyond the stop rule, because MaskGeo-Net is only level with SegFormer-B2 and its backbone, and asked for deep research on attention, better feature extractors, DySample and other new approaches.

**Done (me)**
1. Filed the 100-epoch run (register line 68): macro-F1 .810, accuracy 87.3%, Dice .772, p = .23 against the backbone. It **fails**; longer training makes the model slightly worse. All four push-round candidates fail (report 27 updated, tables rebuilt).
2. Re-read the evidence of 44 five-fold runs. Three limits are measured:
   - even with the true outline, MaskGeo-Net variants reach only .835–.849 (so better outlines cannot reach .850);
   - every model memorises the training grades by epoch 40;
   - specialists agree on these grades only at kappa about .2–.5.

   The best of 44 runs is .838.
3. Literature on each idea:
   - DySample: +1.9 mIoU on ADE20K; +0.1 to +3.7 Dice in a medical decoder;
   - attention and foundation encoders: already tested here;
   - noise-robust training: SAM and its 2026 variant;
   - privileged-mask distillation: 2026;
   - dual CNN-transformer encoders;
   - hip-fracture classification studies, and reader agreement on Evans and Garden grades.
4. Wrote `Analysis/28`. The one idea not ruled out by our data is a dual-encoder MaskGeo-Net (ConvNeXt-Tiny plus the SegFormer encoder, about 1 in 15). DySample is included as the cheap check you asked for (about 1 in 100 on macro-F1; it may help Dice). Three baseline seed runs make the comparison three seeds against three. Pass rule fixed before any run; hard stop after this round.

**Next**
- You approve the plan (or a smaller version); then I build the two modules, test them, and prepare the five Kaggle runs.

---

## 2026-12-10 · Step 55: Push round filed and judged: no candidate passes, MaskGeo-Net stays

**Done (you)**
- Ran three of the four push-round candidates on Kaggle and put the results in `results\_inbox\filed\`: `A3A_attention_pool`, `A3S_shape_encoder`, `A3_geometry_1152`. The 100-epoch candidate (`A3_geometry_e100`) has no results yet; the fourth zip (`results_A3_geometry_s3026.zip`) is the seed-3026 run filed on 8 December.

**Done (me)**
1. Checked the three runs: exit code 0, all five folds, commit `7cc3cec` (the merged push-round code), the planned settings; 151, 150 and 337 min.
2. Filed them (register lines 65–67) with run notes.
3. Paired statistics against the backbone and against MaskGeo-Net seed 2026 (`results/analysis/P_push_round_vs_backbone/`); seven ranked tables with the best value in bold (`scripts/push_round_table.py`, `results/analysis/P_push_round_table/`).
4. Applied the pass rule fixed in report 26: **none passes.** Out-of-fold macro-F1 .811 (attention pooling), .820 (shape encoder), .817 (768 × 1152) against .850 needed; none significantly different from the backbone (p = .26, .66, .53); all below MaskGeo-Net seed 2026 (.838). None reaches .840, so the stop rule allows no second round.
5. Findings for the paper: every model memorises the training grades by epoch 40, so extra capacity does not help; with the true outline the shape-encoder model reaches .849, so outline quality is the limit of mask-guided classification here; 768 × 1152 gives no gain at 2.4 times the training time.
6. Wrote `Analysis/27`.

**Next**
- You decide on the 100-epoch run (launch it, or close the round without it).
- MaskGeo-Net stays as it is; the candidates go in the supplement as "extensions examined". Paper work continues: journal short list, Kaggle figures run, confusion matrices and ROC curves, manuscript.

---

## 2026-12-09 · Step 54: Follow-up answers, ranked tables, and the push round prepared

**Done (you)**
- Asked about the image size, epochs, YOLO versus other recipes, SegFormer-B2 and the backbone being level, ablation rows 6–8, table readability, SCI-standard figures, and asked to try pushing MaskGeo-Net further before writing.

**Done (me)**
1. Checked the facts: the article used 100 epochs with the best-validation checkpoint (validation set not released); YOLO "1024" means the long side (about 683 × 1024), so our 512 × 768 sits between the article's best sizes; our earlier 768 × 1152 screen lost .031 macro-F1; MaskGeo-Net's class loss is below .006 by epoch 40 in every fold.
2. Literature: resolution studies (Sabottke 2020; Wollek 2023), Garden reader agreement (κ .18–.73), masked attention (Mask2Former), EMA.
3. Tables: every results table now ranked best to worst with the best value in bold (`scripts/paper_full_tables.py`, `scripts/fracatlas_table.py`; report 25 tables replaced). Corrected one claim in report 25 (the backbone, not MaskGeo-Net, has the highest single-model test AUC).
4. Editable draw.io architecture: `figures/drawio/maskgeo_net_architecture.drawio`.
5. Push round built: two new variants of MaskGeo-Net (mask-guided attention pooling; outline-shape encoder) in `src/femurseg/slg.py`, with a unit test and a CPU end-to-end run; MaskGeo-Net itself checked bit for bit unchanged. Four Kaggle runs in `kaggle/runs.json`: `A3A_attention_pool`, `A3S_shape_encoder`, `A3_geometry_e100`, `A3_geometry_1152` (about 14.5 GPU hours).
6. Wrote `Analysis/26` with the answers and the pass rule, fixed before any run (stage 1: macro-F1 ≥ .850, p < .05 against the backbone, accuracy ≥ 88.4%, Dice ≥ .767; stage 2: two more seeds, recipe-matched baselines, the rule of report 22).

**Next**
- You merge the pull request and launch the four runs in parallel; I file them and apply the rule.

---

## 2026-12-09 · Step 53: Name chosen (MaskGeo-Net) and every question answered in depth

**Done (you)**
- Chose the name and title: *MaskGeo-Net: mask-guided region and geometry features for explainable femoral fracture classification and segmentation on radiographs*.
- Asked for a deeper, plain explanation of the dataset, FracAtlas, cross-validation, baselines, metrics, statistics, deletion test, outline-size shift, every module, the framework, validation versus test, seed ensemble, ablation, explainability, visualisation and Grad-CAM, the non-significant comparisons, the training setup, the whole project, the checklist, plagiarism and AI detectors, and the next plan.

**Done (me)**
1. `scripts/paper_full_tables.py` → `results/analysis/P_full_tables/`: every model on every standard metric (out of fold, test one model, test ensemble), per class, error types, and the ablation chain with segmentation metrics.
2. `scripts/draw_explainer_figures.py` → `figures/explainer/`: nine figures (architecture, region pooling, region geometry, head, training, cross-validation, deletion test, outline-size shift, forest plot of paired differences).
3. Wrote `Analysis/25`: 26 sections, one per question.

**Key points**
- Out of fold (primary): significantly better than 5 of 10 baselines on macro-F1 and 7 of 10 on accuracy, including the article's method in every seed; level with SegFormer-B2 and the backbone. Dice level along the whole ablation chain (the new parts do not harm segmentation).
- Test set (confirmation): the article's method retrained as a five-fold ensemble scores higher test macro-F1 (.845 vs .784; not significant, p .07–.31). Reported openly.
- Grad-CAM recommended as a picture beside the outline, with the share of heat inside the predicted region as a number; the deletion test stays the proof.

**Next**
- Your journal short list; the Kaggle figures run (overlays, Grad-CAM, deletion example); confusion matrices and ROC curves; then the manuscript.

---

## 2026-12-08 · Step 52: Article name, complete briefing and defence guide

**Done (you)**
- Asked for name suggestions with full titles, a checklist to the finished manuscript, and a complete explanation of the work for your supervisor and for the defence.

**Done (me)**
1. Checked eight candidate names on the web and PubMed; recommended **MaskGeo-Net** (no clash found); RegGeo-Net, MGG-Net, FRAG-Net and FRG-Net are taken or too close.
2. Re-checked the literature: one new 2026 paper (Han et al., *Frontiers in Medicine*) uses boxes, not masks, so the novelty stands.
3. Wrote `Analysis/24`: names and full titles, the done/remaining checklist, the task, datasets, cross-validation, base article, idea and novelty, contributions, the model and every change, implementation, experiments, baselines, metrics and statistics, results, comparison with the article, explainability, limitations, 20 defence questions with answers, and a glossary.
4. Corrected a wording error in `Analysis/20`, `21`, `23` and the all-runs table: the folds are grouped by x-ray, not by patient (patient identifiers are not released).

**Next**
- Your choice of the name; then tables, figures and the manuscript (about 8–10 working days).

---

## 2026-12-08 · Step 51: The five paper runs filed and judged by the fixed rule

**Done (you)**
- Ran the five notebooks in parallel on Kaggle and put the five result zips and notebooks in `results/_inbox/filed/` on the PC.

**Done (me)**
1. Filed the five runs (`scripts/register_run.py`, register lines 60–64); all finished with exit code 0, FracAtlas tests too. Filled `NOTES.md` for each.
2. Ran the statistics for each seed of the proposed model against the ten baselines (Holm across ten), the SegFormer-B2 second seed, the ablation and the deletion pairs; wrote `scripts/paper_rule_check.py` (two-of-three-seeds rule), `scripts/seed_ensemble.py` (secondary seed ensemble) and `scripts/fracatlas_table.py`.
3. Wrote `Analysis/23` with every table for the paper.

**Key results**
- Proposed model (SLG-Net with region geometry), three seeds, out of fold: macro-F1 .829 ± .009, accuracy 88.4% ± 0.6, AUC .996, Dice .773.
- By the rule: significantly better than 5 of 10 baselines on macro-F1 (the article's YOLOv8s-seg, YOLOv8s-seg 640, YOLO11s-seg, EfficientNet-B4, ConvNeXt-Tiny classifier) and 7 of 10 on accuracy (plus ResNet-34 U-Net and DeepLabV3+); numerically higher than DenseNet-121 and SegFormer-B2; comparable with the ConvNeXt U-Net backbone.
- Ablation: geometry without region pooling .811; its head ignores the outline, so both parts are needed.
- Region deletion passes in both new seeds: 70.9% and 76.2% of correct fracture decisions lost (controls about 1%), +21.5 and +27.0 points over the ConvNeXt U-Net, p < .001.
- FracAtlas: specificity at the HUSJA-UA threshold .82 mean (backbone .57), 22 of 23 fractures at specificity .90 in every seed; SegFormer-B2 transfers as well or slightly better.
- Released test set: 86.7% accuracy per single model, 87.6% seed ensemble (article 86.19%).

**Next**
- Your choice of the article name (SLG-Net is taken), then figures and the manuscript. No more training runs are needed.

---

## 2026-12-07 · Step 50: The remaining runs for the paper, prepared and ready to launch

**Done (you)**
- Chose the standard paper with SLG-Net with region geometry (Plan 1) and asked for the remaining Kaggle runs, in parallel in separate notebooks, with step-by-step launch guidance.

**Done (me)**
1. Wrote the evaluation rule before any run (`Analysis/22`): the proposed model is fixed; three seeds (2026, 3026, 4026); "significantly better than a baseline" only if the Holm-adjusted p < .05 in at least two of three seeds; the ablation, deletion, FracAtlas and test-set results reported as they come.
2. Checked that today's code trains the proposed model exactly as the frozen code (tag `A-v1-frozen`) did: identical per-case predictions, byte for byte, on the synthetic test dataset.
3. Added the ablation "geometry without region pooling" (variant `A3G` in `src/femurseg/slg.py`), with a unit test and a CPU training test.
4. Added a FracAtlas test after training to the launcher (`kaggle/run.py`, `"fracatlas": true`): it checks for the crops before training and tests the run's 5 fold models on FracAtlas afterwards; two launcher tests; an end-to-end check (training, FracAtlas, filing).
5. Added five runs to `kaggle/runs.json` and `kaggle/README.md`; made the PC folder `FracAtlas_kaggle_geometry` (the FracAtlas crops and the filed proposed model's 5 fold weights, 653 MB) for one Kaggle dataset that all five notebooks use.
6. Updated `Analysis/21` (seeds 3026 and 4026, the ablation variant, about 11.7 h).

**Next**
- You: upload the dataset and launch the five notebooks (guide in the thread).
- Me: file each zip, run the statistics of `Analysis/22`, write `Analysis/23`.

---

## 2026-12-07 · Step 49: The full SLG-Net story, and how it becomes a Q3/Q4 article

**Done (you)**
- Asked for the whole story of SLG-Net in detail: how it gets a full article shape, how it can become a Q3/Q4 article, what the novelty and contributions are, how it compares with the baselines and its ablations, and how a standard SCI paper presents it.

**Done (me)**
1. Re-read the SLG-Net protocol (`Analysis/06`), the code and every filed SLG-Net result: development on fold 0, the second-seed check, the ablation chain, the interpretability tests, the main table, FracAtlas.
2. Checked the novelty against the literature (web and PubMed): no published hip-fracture network grades from features pooled inside its own predicted region plus differentiable geometry of that region; the closest work (a 2026 breast-mass preprint) uses soft mask-weighted pooling with no geometry.
3. Found that the name "SLG-Net" is already used (IEEE Access 2025, ultrasound segmentation), so the article needs a new name; suggested three.
4. Wrote `Analysis/21_SLG-Net_Full_Story_and_Article_Blueprint.md`: the story in order, every module in plain words and exactly, all results, the novelty check, four contributions, the comparison, ablation, seed, explainability and FracAtlas plans, the article section by section with 7 tables and 8 figures, candidate journals, limitations and the next steps.
5. Corrected one count in `Analysis/20` and the Step 48 entry: the geometry model is significantly better on accuracy than 7 of the 10 baselines, not 8.

**Next**
- You: choose the plan (the open card) and, if Plan 1, the article's name.

---

## 2026-12-07 · Step 48: Full review of metrics, baselines, new models and the way forward

**Done (you)**
- Asked which metrics we use (the article reports Dice .77, accuracy 86.19%, AUC .981), what Rule A is, a full account of the baselines and of every new model with tables, and what to do now for a novel-method paper in an SCI JCR Q3/Q4 journal.

**Done (me)**
1. Collected every 5-fold run (11 baselines, 25 new-model runs) on the article's three metrics and ours, out of fold and on the test set (`scripts/all_runs_table.py` → `results/analysis/all_runs_table/`).
2. Checked against the article: fracture AUC is beaten by every model (.985–1.000 against .981); 6-class accuracy is beaten by several (best ensemble 88.6%, best single model 86.8%, against 86.19%; not significant on 210 femurs); test Dice .77 is reached by none (best .754), the article's own method re-trained included (.741–.751), because the test outlines are drawn smaller.
3. Out of fold, our best models beat the article's method by +.08–.09 macro-F1 and +5–6 accuracy points (p < .001; `results/analysis/review_step48_key_pairs/`).
4. Explained why every new model failed Rule A: it asked each to beat our own strongest model, the ConvNeXt U-Net, significantly, a stricter bar than the field's usual comparison with the published state of the art.
5. Tested the best out-of-fold model, SLG-Net with region geometry (macro-F1 .838), against all 10 baselines (`results/analysis/review_step48_geometry_model_vs_baselines/`): significantly better than the article's method and 5 more baselines after Holm on macro-F1 (7 of 10 on accuracy; first written as 8, corrected in Step 49); level with SegFormer-B2 and the ConvNeXt U-Net.
6. Wrote `Analysis/20` with all tables and three plans; recommended Plan 1 (the standard novel-method paper with SLG-Net with region geometry, confirmed by two new seeds).

**Next**
- You: choose the plan.

---

## 2026-12-07 · Step 47: Verdict on the Fracture-Pretrained ConvNeXt U-Net: fails Rule A

**Done (you)**
- Ran `N7_fracture_pretrained` on Kaggle (195 min) and put the zip and notebook on the PC.

**Done (me)**
1. Filed the run (register line 59) with NOTES.md; all 5 folds and the test set, exit code 0.
2. Checked the wrist stage: all 20,327 wrist x-rays downloaded and prepared inside the run; held-out fracture AUC .991, box Dice .831 (held out by image, because the patient column was not found).
3. Compared it with both ConvNeXt U-Net runs and all 10 baselines (`results/analysis/N7_fracture_pretrained_vs_baselines/`).
4. Applied Rule A (`Analysis/19` section 9.1): out-of-fold macro-F1 .810 (needed .845; ConvNeXt U-Net .825, difference −.015, p = .27); better than the three YOLO baselines and EfficientNet-B4 only; Dice .768 (holds, but significantly lower than the ConvNeXt U-Net); test ensemble level (holds). **Fails.**
5. Checked what the pretraining did (`scripts/fpt_check.py`, `results/analysis/N7_fpt_check/report.txt`): missed fractures 25 against 19, location errors 34 against 34, grade errors 70 against 65; 8 of the 79 systematic errors fixed and 41 new errors; 102 of its 135 errors have probability > .9.

**Next**
- You: decide the next direction. As fixed before the run, nothing is retried under this rule.

---

## 2026-12-06 · Step 46: One more in-domain model: the Fracture-Pretrained ConvNeXt U-Net

**Done (you)**
- Chose "One more in-domain model" after ten approaches tied the ConvNeXt U-Net.

**Done (me)**
1. Searched for new information the 28 runs never had (`Analysis/19` section 2): public hip fracture sets are either image-free (Bath), tiny (Roboflow), synthetic pelvis (PENGWIN) or on request only; the musculoskeletal foundation models have no public weights. The one usable source is GRAZPEDWRI-DX: 20,327 wrist x-rays with 18,090 radiologist-drawn fracture boxes, CC BY 4.0.
2. Checked what it can fix (section 3): the 19 missed fractures and 34 location errors of the ConvNeXt U-Net are in range; the 65 grade errors only indirectly.
3. Designed the Fracture-Pretrained ConvNeXt U-Net (section 4) and explained both modules in plain words: (1) the network first learns to fill the wrist fracture boxes and name six findings; (2) every hip fold starts from those weights, with only the class head's last layer fresh; the hip recipe is unchanged.
4. Fixed Rule A before any code (section 6, committed separately); odds about 1 in 10.
5. Built it: `src/femurseg/fracpretrain.py`, `scripts/pretrain_fracture.py`, `--fracture-pretrain` in `scripts/train_net.py`; 9 unit tests (`tests/test_fracpretrain.py`) and an end-to-end smoke test (`tests/smoke_train_fracpretrain.py`) pass. Kaggle run `N7_fracture_pretrained` added.

**Next**
- You: on Kaggle set RUN = "N7_fracture_pretrained", BRANCH = "main" (after the pull request merges), keep only utopianstar/dataset attached and Internet ON as usual (the wrist data is downloaded inside the run). About 4.3 hours.
- Me: file the zip and judge it against Rule A.

---

## 2026-12-06 · Step 45: Verdict on the Self-Distilled, Outline-Debiased ConvNeXt U-Net: fails Rule A

**Done (you)**
- Ran the three notebooks in parallel on Kaggle (150, 138 and 146 min) and put the zips and notebooks on the PC.

**Done (me)**
1. Filed the three runs (register lines 56-58), each with NOTES.md; all 5 folds and the test set, exit code 0.
2. Compared each with both ConvNeXt U-Net runs and all 10 baselines (`results/analysis/N6_sdo_*_vs_baselines/`).
3. Applied Rule A to the method run (`Analysis/18` section 9.1): out-of-fold macro-F1 .809 (needed .845; ConvNeXt U-Net .825, difference −.016, p = .24); better than the three YOLO baselines and EfficientNet-B4 only; Dice .774 (holds); test ensemble level (holds). **Fails.**
4. Ablations (secondary): self-distillation only .819, outline weights only .817; both level with the ConvNeXt U-Net.
5. Checked what the modules did (`scripts/sdo_check.py`, `results/analysis/N6_sdo_check/report.txt`): the class head still memorised the training grades (class loss .0012 at epoch 60), it fixed 2 of the 79 systematic errors (a second training of the ConvNeXt U-Net fixes 5), and 89 of its 129 errors still have probability > .9.

**Next**
- You: decide the next direction. As fixed before the run, nothing is retried under this rule.

---

## 2026-12-06 · Step 44: Why the ConvNeXt U-Net wins, and a method aimed at its remaining errors

**Done (you)**
- Chose one more in-domain model aimed at the dataset's own weak spots.

**Done (me)**
1. Measured why the ConvNeXt U-Net does well (`scripts/baseline_strength_check.py`, `results/analysis/baseline_strength/report.txt`, `Analysis/18` sections 1-3):
   - detection AUC .995, location AUC .985, grade AUC .941 (Garden) and .918 (Evans) from one front view; a 2025 study with two views and CT-checked labels reached .93 to .95;
   - the class loss on training femurs is below .01 by epoch 18-23 of 60: the grades are memorised;
   - 79 of its 121 errors are made by at least 22 of our 28 runs; 94 have probability > .9; no re-weighting of its scores beats .845;
   - small fractures fail twice as often; misgraded femurs have the outline size of the other grade.
2. Designed the Self-Distilled, Outline-Debiased ConvNeXt U-Net (`Analysis/18` section 5): the network is unchanged; its class head learns with progressive self-distillation and with double weight on femurs whose grade their outline contradicts.
3. Fixed Rule A before any code (section 7, committed first). Honest estimate: about 1 in 10.
4. Built it (`src/femurseg/sdonet.py`, `--net sdo:...`), 8 unit tests and a CPU smoke run; 151 unit tests pass. Added the Kaggle runs `N6_sdo_full` (decides), `N6_sdo_sd` and `N6_sdo_ow` (one-module ablations, optional).

5. Fixed a launch crash (2026-12-06): the two ablation runs stopped after 9 seconds because the data finder took the first attached folder with `train/images` and `test/images`, which was not the femur dataset (all 1,253 femurs "not on disk"). It now picks the folder with the most PNG images, and the error names the folder it used. New regression test; 152 unit tests pass.

**Next**
- You: launch `N6_sdo_full` from main (and, if the quota allows, the two ablations in parallel, each in its own notebook), after the fix's pull request is merged.

---

## 2026-12-06 · Step 43: Verdict on the three new models: none passes Rule A

**Done (you)**
- Ran the three notebooks in parallel on Kaggle (143, 415 and 321 min, all 5 folds and the test set) and put the zips and notebooks on the PC.

**Done (me)**
1. Filed the three runs (register lines 53–55) and checked them: all folds done, exit code 0, every femur predicted.
2. Compared each with both ConvNeXt U-Net runs and all 10 baselines (`results/analysis/N5_*_vs_baselines/`).
3. Applied Rule A for three models (`Analysis/17` section 10):
   - DINOv3 ConvNeXt U-Net: macro-F1 .760, significantly lower than the ConvNeXt U-Net's .825 (p = .0004); Dice .751. **Fails.**
   - RAD-DINO U-Net: macro-F1 .784, significantly lower (p = .012); Dice .758. **Fails.**
   - Peer-Distilled Fracture Network: macro-F1 .755, significantly lower (p = .0006); Dice .761. **Fails.**
   - Test ensembles are level with the ConvNeXt U-Net for all three.
4. Found why: the DINOv3 weights learnt much more slowly under our fixed recipe and were worse on every kind of error; the peer network inherited this, and distillation pulled its SegFormer partner down (.794 against .817 alone); the chest-x-ray encoder detected well but graded worse.

**Next**
- You: decide the next direction (decision card). As fixed before the runs, nothing is retried under this rule.

---

## 2026-12-05 · Step 42: Build three models and prepare three parallel Kaggle runs

**Done (you)**
- Chose to test all three options, each in its own notebook, in parallel.

**Done (me)**
1. Fixed Rule A for three models before any code (`Analysis/17` section 9.1). Each model needs out-of-fold macro-F1 of at least .845 and must be better than both ConvNeXt U-Net runs, with the p-values Holm-corrected across the three models so that three tries do not give three chances of luck. It must also be better than all 10 baselines, reach Dice of at least .767, and not be lower on the test set.
2. Built the three models:
   - the DINOv3 ConvNeXt U-Net, which needs only new encoder weights;
   - the RAD-DINO U-Net (`src/femurseg/vitunet.py`);
   - the Peer-Distilled Fracture Network (`src/femurseg/pdnet.py`).
3. Tested them: 10 new unit tests (including half precision) and a CPU smoke run of training and prediction for all three. All 139 unit tests pass.
4. Added three Kaggle runs: `N5_dinov3_unet` (about 2.5 h), `N5_raddino_unet` (about 4 h) and `N5_pdn_full` (about 4.3 h). Three sessions ran at once on this account before (2026-11-26), so they can go in parallel. Together they need about 11 GPU-hours of the weekly quota.

**Next**
- You: merge the pull request and launch the three notebooks (steps in the thread), then put the three zips in `results/_inbox/`.
- Me: file the runs and apply Rule A step by step.

---

## 2026-12-05 · Step 41: Research the next model after six tied methods (no code)

**Done (you)**
- Asked why the new model failed, for a new novel idea that beats the baselines on HUSJA-UA (FracAtlas can go to future work), and for plain explanations of every module and of the ConvNeXt U-Net.

**Done (me)**
1. Explained why the Weak-Spot-Targeted Fracture Network failed: the modules worked as built, but the remaining errors are ambiguous grades, and adding modules on the same features does not change them (`Analysis/17` section 1).
2. Explained the ConvNeXt U-Net (encoder, decoder, two heads) and why attention did not help: we tested attention six ways, and the network already looks at the right place (section 2).
3. Searched the 2023–2026 literature for what we have not tried: self-supervised and radiograph foundation encoders (DINOv3, RAD-DINO, SKELEX, XR-0) and distillation and mutual learning (section 3).
4. Checked against our own predictions: a ConvNeXt U-Net and a SegFormer averaged reach .840 (+.015), while two ConvNeXt U-Nets give nothing.
5. Ranked five options by their chance of passing Rule A and described the recommended Peer-Distilled Fracture Network module by module (sections 4–5). About 1 in 6, the best option, and still more likely to fail than pass (section 6).

**Next**
- You: pick the model to build (decision card).
- Me: fix the rule and settings, then build and test, then the Kaggle run.

---

## 2026-12-05 · Step 40: Verdict on the Weak-Spot-Targeted Fracture Network: it fails Rule A

**Done (you)**
- Ran `N4_wst_full` on Kaggle (226 min, all 5 folds and the test set) and put the zip and notebook on the PC.

**Done (me)**
1. Filed the run (register line 52) and checked it: 5 folds, exit code 0, every out-of-fold and test femur predicted.
2. Compared it with both ConvNeXt U-Net runs and all 10 baselines (`results/analysis/N4_wst_vs_baselines/`).
3. Applied Rule A, fixed before any code (`Analysis/16` section 10):
   - Out-of-fold macro-F1 .817 against .845 needed: **fails** (ConvNeXt U-Net .825; difference −.009, p = .49).
   - Out-of-fold Dice .761 against .767 needed: **fails** (ConvNeXt U-Net .777, significantly higher).
   - Test ensemble not lower than the ConvNeXt U-Net: holds (85.2% and .776 against 86.7% and .779).
4. Found why: the grade errors did not move (Evans 41 against 42, Garden 23 against 23) although the zoom crop finds the fracture in 99% of cases; the evidence gate raised missed fractures from 19 to 26. Without the gate the network reaches .812, so no variant of this run passes.

**Next**
- You: decide the next direction. As fixed before the run, nothing is retried under this rule.

---

## 2026-12-05 · Step 39: Build the Weak-Spot-Targeted Fracture Network and prepare its Kaggle run

**Done (you)**
- Picked Rule A, superiority, with FracAtlas as a secondary result that goes to future work if it fails.

**Done (me)**
1. Fixed Rule A in `Analysis/16` section 9 before writing any code: out-of-fold macro-F1 at least .845 and significantly better than both ConvNeXt U-Net runs and (after Holm) all 10 baselines; out-of-fold Dice at least .767; test ensemble not significantly lower than the ConvNeXt U-Net.
2. Built the network (`src/femurseg/wstnet.py`) on the ConvNeXt U-Net, with its decoder unchanged: mask geometry for location, a zoom member with its own encoder, grade smoothing within the location, fixed 0.5/0.5 averaging, and the evidence-gated score. The intensity augmentation now lives in `src/femurseg/intensity.py`, shared with the YOLO method.
3. Connected it to `scripts/train_net.py`: the gate threshold A₅₀ is set per fold from the training masks and saved with the weights; the two members are written as their own rows for the secondary results.
4. Tested it: 10 new unit tests (including half precision, the bug that stopped the YOLO run) and a CPU smoke run of training and prediction on 2 folds plus the ablation variants. All 128 unit tests pass.
5. Added the Kaggle run `N4_wst_full` (5 folds and the test set, about 4.5 h on T4 x2).

**Next**
- You: launch `N4_wst_full` on Kaggle (steps in the thread) and put the zip in `results/_inbox/`.
- Me: file the run and apply Rule A step by step.

---

## 2026-12-05 · Step 38: Design a new method from the weak spots of every earlier method (no training)

**Done (you)**
- Asked for a new model designed from where each earlier method failed, so that it hits those weak spots and performs well.

**Done (me)**
1. Re-read all 28 five-fold runs with a new script (`scripts/weak_spot_check.py` → `results/analysis/weak_spots/report.txt`). The ConvNeXt U-Net's 121 out-of-fold errors: pertrochanteric grade 35%, neck against pertrochanteric 21%, Garden I-II against III-IV 19%, missed 16%. On FracAtlas it calls 54 of 125 healthy hips fractured.
2. Listed what each method fixed and what it broke. Example: region plus geometry was the best single run (.838) and fixed location and Garden I-II, but tripled false alarms; every extra SLG-Net module lowered macro-F1.
3. Measured the room left. 36 femurs are wrong in all 28 runs (31 with at least 80% of runs agreeing on another class). Averaging 20 networks gives .842, which is +.016 over the ConvNeXt U-Net with p = .089: not significant. Published reader agreement on these grades is only moderate (kappa about .3 to .6).
4. Designed the Weak-Spot-Targeted Fracture Network (`Analysis/16` section 5), with one module per weak spot: geometry-grounded location, fracture-zoom grading, disagreement-aware grade targets, two-view equal averaging, and an evidence-gated decision with intensity augmentation.
5. Wrote two pass rules: A, superiority (about 1 in 10), and B, no trade-off in domain and on FracAtlas (about 1 in 3; no trained model meets it today).

**Next**
- You: pick Rule A or Rule B (decision card).
- Me: fix the rule, build and test the network, add the Kaggle run.

---

## 2026-12-05 · Step 37: Verdict on the Fracture-Aware Multi-Task YOLO: it fails the pass rule

**Done (you)**
- Merged the fix, made a dataset of the 5 trained weight files and ran `N3_fracyolo_predict` on Kaggle (7 min).

**Done (me)**
1. Filed the run (register line 51) and checked it: 5 fold models, each trained 100 epochs, all out-of-fold and test femurs predicted.
2. Compared it with both ConvNeXt U-Net runs and all 10 baselines (`results/analysis/N3_fracyolo_vs_baselines/`).
3. Applied the pass rule fixed before training (`Analysis/15` section 9.6):
   - Out-of-fold macro-F1 .724 against .845 needed: **fails** (ConvNeXt U-Net .825, significantly higher, p = .0002).
   - Out-of-fold Dice .765 against .767 needed: **fails narrowly** (ConvNeXt U-Net .777).
   - Test ensemble not lower than the ConvNeXt U-Net: holds (87.1% and .792 against 86.7% and .779).
4. Found why: the presence head halved YOLO's missed fractures (51 to 24), but the new class head called most neck Garden I-II fractures Garden III-IV (5 of 57 right), which pulled macro-F1 below the article's YOLO (.744).

**Next**
- You: decide the next direction (decision card in the thread). As fixed before the run, nothing is retried under this rule.

---

## 2026-12-04 · Step 36: The first Kaggle run trained, then stopped before predicting; fix and predict-only run

**Done (you)**
- Ran `N3_fracyolo` on Kaggle and filed its zip and notebook on your PC (`results/_inbox/filed/`).

**Done (me)**
1. Read the zip: all 5 folds trained 100 epochs (about 176 min each, 529 min in all), then each stopped in Ultralytics' last half-precision validation with a float/half mismatch in the new head. No predictions were written, so there is no verdict yet.
2. Fixed the head (the pooled vector now keeps the features' dtype; training is unchanged) and added a unit test that runs the whole model in half precision; it fails on the old code and passes now.
3. Added a predict-only mode, `--weights-from N3_fracyolo`, that loads each fold's final weights and writes the predictions with unchanged settings. The CPU smoke test checks that it reproduces a normal run's per-case results exactly.
4. Kaggle run `N3_fracyolo_predict` added to `kaggle/runs.json` (about 35 min). `Analysis/15` section 9.5 records all of this.

**Next**
- You: merge the pull request; in the `N3_fracyolo` version's Output tab make a dataset from its output (New Dataset) and add it to the launcher as an input; launch `N3_fracyolo_predict` with Save Version (`BRANCH = "main"`) and put the zip in `results/_inbox/`.
- Me: file both runs and judge the predictions against the pass rule (`Analysis/15` section 9.3).

---

## 2026-12-04 · Step 35: Build the Fracture-Aware Multi-Task YOLO (code and tests; no training yet)

**Done (you)**
- Picked "Fracture-Aware Multi-Task YOLO" on the decision card.

**Done (me)**
1. Fixed every setting, the decision rule and the pass rule before writing code (`Analysis/15` section 9). Pass: out-of-fold macro-F1 at least .845 and better than both ConvNeXt U-Net runs and all 10 baselines after Holm; out-of-fold Dice at least .767; test ensemble not significantly worse than the ConvNeXt U-Net.
   - One correction to section 4: YOLOv8-seg prototypes are already at 1/4 resolution, so module 4 now goes to 1/2 resolution. The Lovász term is dropped; the Dice term stays.
2. Code: `src/femurseg/fracyolo.py` (the five modules, the loss and the Ultralytics trainer) and `scripts/train_fracyolo.py` (same folds, protocol and output files as the YOLOv8s-seg baseline, plus "head only" and "YOLO only" results from the same run).
   - The new layers start as "no change": at the start the network gives exactly the article's YOLOv8s-seg outputs (unit test).
   - The deformable convolution is written in plain PyTorch, because torchvision's version crashed under Ultralytics' deterministic mode.
3. Tests: `tests/test_fracyolo.py` (9 tests) and `tests/smoke_train_fracyolo.py` (5 folds on CPU, the test ensemble, the statistics scripts and the four ablation variants).
4. Kaggle run `N3_fracyolo` added to `kaggle/runs.json` (about 3.5 h on two T4s).

**Next**
- You: merge the pull request, then launch `N3_fracyolo` with Save Version (`BRANCH = "main"`) and put the output zip in `results/_inbox/`.
- Me: file the run and judge it against the pass rule.

---

## 2026-12-04 · Step 34: Should the new method be built on YOLO? (research, no training)

**Done (you)**
- Asked whether a modified YOLO, the article's model family, could beat all our baselines, since every new method so far was built on the ConvNeXt U-Net and tied it. Asked whether our test set is comparable with the article's.

**Done (me)**
1. Test set: yes, it is the article's released test split (210 femurs, 146 x-rays), so our numbers sit next to the article's. Fair comparison is one model against one model; differences under about 4–5 accuracy points are not detectable on 210 femurs.
2. YOLO gap check on our own files (`scripts/yolo_gap_check.py`, `results/analysis/yolo_gap/report.txt`):
   - Out of fold, YOLOv8s-seg makes 175 errors against 121 for the ConvNeXt U-Net: 51 against 19 missed fractures, 11 against 3 false alarms, 76 against 65 grade errors.
   - On the 624 fractured femurs both call, YOLO grades 514 right against 540 and its Dice is .801 against .809.
   - Ceilings: YOLO's classes with the ConvNeXt U-Net's detection reach macro-F1 .763 (needed .825); YOLO outlines for every fracture reach Dice .768 (needed .777).
   - On the test set YOLO's ensemble looks best (macro-F1 .845), but the single models are not better and the difference is not significant.
3. Literature, 2024–2026: eleven YOLO-based fracture and medical papers plus YOLO26 and RF-DETR. Gains are +1 to +4 points of mAP or accuracy over plain YOLO, all on one split with no seeds, tests or external hospital. Nobody else has published on HUSJA-UA.
4. Report `Analysis/15_YOLO_Based_Method_Research.md`: the best YOLO design we can justify (Fracture-Aware Multi-Task YOLO, five modules each aimed at a measured gap) and its odds (about 1 in 10 to beat all baselines), and the recommendation: the robust network for unseen hospitals from `Analysis/14`, with the article's YOLOv8s-seg as a second arm.

**Next**
- You: pick the direction. Nothing is trained until you do.

---

## 2026-12-03 · Step 33: Research for a new direction (no training)

**Done (you)**
- Chose "Research a new direction first" after the Boundary-Guided Consensus Network failed its pass rule.

**Done (me)**
1. Label-limit check on our own predictions (`scripts/label_limit_check.py`, `results/analysis/label_limit/report.txt`):
   - Across all 24 mask networks, the femur explains 78.5% of the spread in out-of-fold Dice and the network 0.3%.
   - Test outlines of neck fractures are 35–39% smaller than the training outlines.
   - On FracAtlas, our models draw outlines 2.2–3.3 times larger than the FracAtlas ones, but specificity differs between models from .30 to .96.
2. Literature search: networks copy their readers' outline style; single-source domain generalisation methods report +8 to +14 Dice on unseen domains; no second public adult hip fracture set was confirmed.
3. Report `Analysis/14_New_Direction_Research_After_the_Dice_Attempt.md`. Four directions with odds and costs:
   - recommended: a robust hip fracture network for unseen hospitals, judged on FracAtlas detection with in-domain non-inferiority;
   - a foundation-encoder arm;
   - few-shot outline-style adaptation;
   - writing the paper with what we have.

**Next**
- You: pick a direction. Nothing is trained until you do.

---

## 2026-12-03 · Step 32: Both decision runs of the Boundary-Guided Consensus Network fail the pass rule

**Done (you)**
- Ran `N2_bgc_full` and `N2_bgc_train` on Kaggle (Save Version, at the same time) and put both zips on the PC.

**Done (me)**
1. Filed both runs (register lines 48 and 49, `results/N2_bgc_full/`, `results/N2_bgc_train/`, with notes).
2. Compared them with the two ConvNeXt U-Net runs and all ten baselines: `results/analysis/N2_bgc_vs_mask_baselines/`, `results/analysis/N2_bgc_vs_classifiers/`, and two new rows in `results/analysis/standard_metrics_all_runs/`. The paired bootstrap of the pass rule is `scripts/check_pass_rule_bgc.py`.
3. Judged both against the pass rule fixed in `Analysis/13` section 13.4. Results and reasons are in section 14.
   - Full method: out-of-fold Dice .781 against .777 and .778 (+.005 and +.003, required +.010; p = .061 and .364). Test Dice .728 against .744, so it fails.
   - Training changes only: Dice .776 out of fold and .746 on the test set. It ties the ConvNeXt U-Net, so it fails.
4. Diagnosis:
   - The teacher's correction worked, but the outlines did not get better. Dice on detected fractures is .795 against .799.
   - The small out-of-fold gain comes from 7 fewer missed fractures.
   - The test loss is in neck fractures, where the test outlines are drawn smaller.
   - This is the seventh approach to tie the ConvNeXt U-Net on Dice.

**Next**
- You: decide how the project goes on. As agreed, FracAtlas, the ablations and the figures do not start after a failed pass rule.

---

## 2026-12-03 · Step 31: The Boundary-Guided Consensus Network is built; two decision runs ready

**Done (you)**
- Approved the plan of `Analysis/13` section 12 ("Proceed").

**Done (me)**
1. Explained the three methods step by step (`Analysis/13` section 10), researched multi-component methods (section 11), and wrote the complete guide (section 12).
2. Built the Boundary-Guided Consensus Network (`src/femurseg/bgcnet.py`, wired into `scripts/train_net.py`):
   - the ConvNeXt U-Net plus frequency-aware skip fusion, edge-guided attention, and boundary and signed-distance heads;
   - consensus-aware targets with a mean teacher that corrects the border band;
   - border supervision coupled to the teacher;
   - six variants, so the later ablations need no new code.
3. Tests: 7 new unit tests and an end-to-end CPU training run pass, and all 111 older tests still pass. At the start of training the network computes exactly the ConvNeXt U-Net's output.
4. Added the decision runs `N2_bgc_full` (the method) and `N2_bgc_train` (the training changes only) to `kaggle/runs.json`.
5. Fixed the settings and the pass rule in `Analysis/13` section 13, before any run.

**Next**
- You: merge the pull request, then start `N2_bgc_full` and `N2_bgc_train` in two Kaggle sessions with Save Version (about 5.5 h and 4.7 h, at the same time).
- Me: file both zips and judge them by the pass rule.

---

## 2026-12-02 · Step 30: New target (segmentation quality): what the article measured, every baseline, the Dice headroom, three candidate methods

**Done (me)**
1. Checked the base article: it reports Dice (0.77), accuracy (86.2%) and AUC (0.981) as its main results, and chose its final model by validation accuracy. No IoU.
2. Put all ten baselines in one table (Dice, IoU, accuracy, macro-F1; out of fold and test). ConvNeXt U-Net has the best Dice and IoU in every view, so it is the bar; the new method is still tested against all of them.
3. Measured the Dice headroom from the per-femur files:
   - Twenty network variants all sit at .770–.784 out of fold. Capacity does not help.
   - Per-femur best of six segmenters: .837. The one twice-annotated image: Dice .82.
   - Smallest provable gain: .008 out of fold, .009 on the test ensemble, .013–.023 on one fold.
   - Most lost Dice is where the outline ends: .097 + .082 of .223.
   - Identical retraining changes a femur's Dice by .079 SD.
4. Literature search (2021–2026) on noisy-label segmentation, boundary-aware supervision, SAM-based refinement and fracture segmentation.
5. Wrote `Analysis/13_New_Method_Candidates_for_Segmentation_Quality.md` with three candidates:
   - Recommended: consensus-aware training from single-reader outlines.
   - Second arm: boundary- and shape-aware supervision.
   - Fallback: foundation-model refinement.
   - It also proposes a pass rule (out-of-fold Dice at least +.010, p < .05 against both ConvNeXt U-Net runs) and 5 folds directly, because one fold cannot detect a .01 gain.

**Next**
- You: pick a candidate (or candidates). Then I write the code with CPU tests, and you run it on Kaggle with Save Version (about 3 h per candidate).

---

## 2026-12-02 · Step 29: Where we stand against the paper goal; the segment-and-zoom FracAtlas run did not start

**Done (you)**
- Merged PR #27; downloaded the segment-and-zoom weights, uploaded them as the Kaggle dataset `n1-segzoom`, and ran `N_fracatlas_segzoom`.

**Done (me)**
1. Read the run: it stopped after 2 seconds ("NO FRACATLAS CROPS FOUND"), because only the weights dataset was attached, not the FracAtlas crops. Nothing was filed. The fix is in `Analysis/12` section 6.
2. Wrote `Analysis/12_Where_We_Stand_Against_the_Paper_Goal.md`: every step so far, each requirement with its status and numbers, why "outperform our own baselines" keeps failing, and three options.
   - Outperform our own baselines: **not achieved** (the segment-and-zoom network ties with the ConvNeXt U-Net).
   - Generalise to FracAtlas: **partly** (ranking transfers, AUC .89–.97; thresholds of most models do not).
   - Explainability: **achieved**. Standard metrics: **achieved**.
3. Checked on HUSJA-UA only that a decision made from the predicted mask area separates fractured from healthy femurs almost as well as the classifier output (out of fold AUC .991 against .995 for the segment-and-zoom network).

**Next**
- You: re-run `N_fracatlas_segzoom` with both datasets attached; choose an option in `Analysis/12` section 10 (recommended: a method whose decision transfers to a new hospital).

---

## 2026-11-29 · Step 28: The 5-fold segment-and-zoom network and the FracAtlas zero-shot test

**Done (you)**
- Merged PRs #25 and #26; ran `N1_segzoom` (5 folds and the test set, 214 min) and `N_fracatlas_zero_shot` (5 min); put both zips in the inbox.

**Done (me)**
1. Filed both runs (register lines 46 and 47) with their NOTES.md.
2. **Segment-and-zoom network against our baselines** (`Analysis/11` section 7.6, `results/analysis/N1_segzoom_vs_baselines/`):

   | | Segment-and-zoom | ConvNeXt U-Net | p |
   |---|---|---|---|
   | Out of fold: accuracy | 923/1043 | 922/1043 | 1.00 |
   | Out of fold: macro-F1 | .833 | .825 | .53 |
   | Out of fold: Dice | .781 | .777 | .40 |
   | Test set: accuracy | 178/210 | 182/210 | .29 |
   | Test set: macro-F1 | .764 | .779 | .56 |

   - **The claim "outperforms our baselines" fails**: it ties with the ConvNeXt U-Net.
   - It is significantly better than YOLOv8s-seg (the published method) out of fold on every endpoint (p < .001), but not on the test set.
   - Its explanation is reliable: the crop holds the fracture in 680 of 680 fractured femurs, and blurring the predicted region drops accuracy from 88.5% to 60.0% (control 88.3%).
3. **FracAtlas zero-shot test** (`Analysis/11` section 8.5): fracture AUC .89–.97 for all 10 models (ConvNeXt U-Net .972 highest; YOLOv8s-seg .922). With their HUSJA-UA thresholds most models call many healthy FracAtlas hips fractured (specificity .30–.74); the three pixel segmenters keep .90–.96. Dice .44–.52.
4. The standard-metric tables now include the segment-and-zoom network (`results/analysis/standard_metrics_all_runs/`).
5. Run `N_fracatlas_segzoom` defined, for the segment-and-zoom network's FracAtlas test (needs its weights).

**Next**
- You: decide how the paper goes on (decision card); download the segment-and-zoom weights for its FracAtlas test.

---

## 2026-11-28 · Step 27: Fold-0 screening results: no candidate passes

**Done (you)**
- Merged PR #24; ran all three screening sessions (`N_screen_round1`–`N_screen_round3`) and put their zips in the inbox; looked at the FracAtlas check sheets.

**Done (me)**
1. **Filed the six screening runs** with `register_run.py` (register lines 40–45, `results/N_*_fold0*`, each with its NOTES.md).
2. **Scored them** on fold 0 against the base, by the rule fixed before the runs (`Analysis/11` section 7.5; `results/analysis/N_screening_fold0/`):

   | Candidate (mean of two seeds) | Macro-F1 | Dice |
   |---|---|---|
   | The base: ConvNeXt U-Net, two runs | .817 | .755 |
   | Segment-and-zoom network | .829 (+.013) | .763 |
   | ConvNeXt U-Net at 1152 × 768 | .786 (−.031) | .773 |
   | ConvNeXt U-Net with ConvNeXt-S | .801 (−.016) | .760 |

   - **No candidate passes** (pass mark: macro-F1 ≥ .837 and Dice ≥ .745). None of the differences is significant (p ≥ .33).
   - The segment-and-zoom network is the only candidate above the base on both measures. Its crop holds the fracture centre in 135 of 136 fractured femurs.
   - Fold 0 is noisy: one subtrochanteric femur (7 on fold 0) moves macro-F1 by about .02, which is the size of the pass margin.
3. `scripts/run_standard_metrics.py` gained `--folds` (as `run_stats.py`), so the screening uses the same standard metrics.
4. Checked the FracAtlas check sheets: every crop shows a half pelvis with the femoral head in the upper third, and every red outline sits on the fractured hip. Two outlines lie low (images 3341 left and 3342 left, subtrochanteric), as noted in `Analysis/11` section 8.2a. In four healthy images (0275, 0781, 2197, 2255) a bright band (the edge of a lead shield or the table) crosses the lower part of the crop. They are kept, because they are part of the real images.
5. Defined the 5-fold segment-and-zoom run `N1_segzoom` in `kaggle/runs.json`, to be launched only if you choose it.
6. **FracAtlas zero-shot test job** (`Analysis/11` sections 8.3 and 8.4):
   - `scripts/eval_fracatlas.py` runs every model as trained on HUSJA-UA (its 5 fold models and its own threshold) on the 148 hips and writes the standard metrics. On 12 HUSJA-UA test femurs it reproduces the filed predictions of the ConvNeXt U-Net and YOLOv8s-seg. Tests: `tests/test_eval_fracatlas.py`.
   - Patient groups for the intervals: images with file numbers within 2 of each other count as one patient. The 23 fractured hips lie in 10 groups.
   - Run `N_fracatlas_zero_shot` (10 models, about 25 min).
   - Upload folder on your PC: `FracAtlas_kaggle\` (the crops, and the final weights of the 10 runs from their Kaggle output zips; 3.8 GB; not in the repository).

**Next**
- You: decide what comes after the screening (decision card in the thread); upload `FracAtlas_kaggle` as a private Kaggle dataset and launch `N_fracatlas_zero_shot`.
- Me: score the FracAtlas results when the zip arrives.

---

## 2026-11-28 · Step 26: Standard-metric tables for every model, and the FracAtlas rules

**Done (you)**
- Merged PR #23 (the screening code and runs).

**Done (me)**
1. **Standard-metric tables** (`results/analysis/standard_metrics_all_runs/standard_metrics.md`, made by `scripts/run_standard_metrics.py`):
   - all 24 models, out of fold and on the test set;
   - classification: accuracy, macro precision, macro recall, macro-F1, sensitivity, specificity, fracture AUC and the 6-class AUC; per-class precision, recall and F1; confusion matrices;
   - segmentation: Dice, IoU and HD95;
   - 95% intervals.
   - The numbers equal those of the earlier analyses: for example, ConvNeXt U-Net has 922/1043 correct, macro-F1 .825 and Dice .777 out of fold.
2. **FracAtlas rules** (`Analysis/11` section 8), written before any model sees a FracAtlas image:
   - which hips are included: adult, frontal view, no implant, proximal femur visible;
   - how each hip is labelled;
   - the crop, placed by the femoral head so that it matches the geometry of a HUSJA-UA image;
   - what is reported.
3. **FracAtlas external test set** (`Analysis/11` sections 8.2 and 8.2a, `results/fracatlas/`):
   - screened the hip images by eye: all 22 usable fractured images and the first 60 eligible healthy images in a fixed random order (seed 2026); 82 images, 148 hips;
   - read two landmarks per hip by eye (the pelvic midline and the centre of the femoral head, without the fracture outlines): `results/fracatlas/landmarks.csv`; the 40 hips left out and why: `results/fracatlas/excluded.csv`;
   - the crop: a half of the pelvis, the femoral head placed where it lies in a HUSJA-UA image (calibrated on 20 of them), resized to 1024 x 1536 and windowed; made by `scripts/make_fracatlas_crops.py` (2 unit tests in `tests/test_fracatlas_crops.py`);
   - result: **148 hips, 23 fractured and 125 healthy** (`results/fracatlas/cases.csv`). The crops and masks stay on your PC in `FracAtlas_crops\` (not in the repo), with three check sheets.

**Next**
- You: look at `FracAtlas_crops\check_sheet_1.jpg` to `check_sheet_3.jpg` (every crop with its fracture outline in red); merge PR #24; launch `N_screen_round1` if it is not running yet, and send me its zip.
- Me: score round 1; then plan the FracAtlas test job on Kaggle (you upload the crops as a private Kaggle dataset).

---

## 2026-11-28 · Step 25: Fold-0 screening of the new method candidates (code and runs ready)

**Done (you)**
- Merged PR #22 and approved the plan of `Analysis/11`.

**Done (me)**
1. **Screening rules, written before any run** (`Analysis/11` section 7):
   - the three candidates as built: the segment-and-zoom network, the ConvNeXt U-Net at 1152 × 768, and the ConvNeXt U-Net with a ConvNeXt-S encoder;
   - the base to beat, from the two filed ConvNeXt U-Net runs on fold 0: macro-F1 .817, Dice .755;
   - the pass rule: macro-F1 ≥ .837 and Dice ≥ .745, mean of two seeds.
   - One change from the plan, stated before the runs: the higher-resolution candidate is screened at 1152 × 768 instead of 1536 × 1024, which would take about 3 h for one fold.
2. **The segment-and-zoom network** (`src/femurseg/zoomnet.py`, `--net zoom:<model>` in `scripts/train_net.py`):
   - the ConvNeXt U-Net finds the fracture;
   - a second ConvNeXt-T grades it from a 640 × 640 full-resolution crop around the predicted mask;
   - every femur's crop is saved, with the pointing game of the crop, for explainability.
3. **Tests:** 5 new unit tests (`tests/test_zoomnet.py`) and an end-to-end training check on synthetic data (`tests/smoke_train_zoomnet.py`). All 97 unit tests pass, and the existing end-to-end check passes too.
4. **Kaggle runs** (`kaggle/runs.json`): three sessions of two runs each, `N_screen_round1` to `N_screen_round3`. The register files them under the new track "New method".

**Next**
- You: merge the PR, then launch `N_screen_round1` (about 1.8 h on T4 x2).
- Me, while it runs: the standard-metric tables for all filed runs, and the FracAtlas inclusion and crop rules.

---

## 2026-11-28 · Step 24: New direction: standard metrics, FracAtlas, and a method that must beat our baselines (plan only)

**Done (you)**
- Merged PR #21.
- Set the new requirements: the proposed method must beat our own trained baselines, generalise to FracAtlas and be explainable, with standard metrics only.

**Done (me)**
1. **`Analysis/11_New_Direction_Metrics_FracAtlas_Method_Plan.md`:**
   - why the comparison with our retrained YOLOv8s-seg is like-for-like;
   - the standard-only metric set;
   - what FracAtlas can test;
   - the candidate methods with their Kaggle hours and risks;
   - the steps.
2. **FracAtlas inspected on the PC** (read-only):
   - 338 images flagged "hip", 63 of them fractured.
   - After looking at all 63, only about 22 are adult proximal femur fractures without an implant. The rest are operated hips, children, femoral shafts or forearms.
   - FracAtlas has no fracture type or grade, so it can test fracture yes/no, localisation and segmentation only.

**Next**
- You: approve the plan, or change it. Nothing runs before that.
- Me, after approval: the written rules, the FracAtlas crops and the standard-metrics tables, then the fold-0 development runs.

---

## 2026-11-28 · Step 23: Full names instead of short codes in every document

**Done (you)**
- Merged PR #20 and asked for the short codes (for example C13, M0, R4, S01, D1) to be replaced by their real names everywhere in the documentation.

**Done (me)**
1. **Every document now uses full names:** the trackers, this log, the Analysis reports, every run's notes, every analysis report, the experiment register and the READMEs.
   - Examples: ConvNeXt U-Net (was M0 and S10), YOLOv8s-seg (the published method, was S01), RefFrac (was R4), the reference analysis (was C13), "section 4" (was §4).
   - About 4,500 codes in 101 documents were replaced. The literature notes in `research/` were left alone, because their A1–A3 are AO fracture types, not our codes.
2. **New `GLOSSARY.md`:** the folder and run names, which keep their codes because the scripts and the Kaggle run list depend on them, next to the names the documents use.
3. **New ground rule 6** in `README.md`: full names in documents, never short codes.
4. No code, result or number changed.

**Next**
- You: merge this PR, and answer the second-backbone question when you are ready.
- Me: the figures, then the manuscript draft.

---

## 2026-11-28 · Step 22: The combined paper's idea, novelty and defence; ensembles tested

**Done (you)**
- Merged PR #19 and asked: what is the combined idea, its novelty and contribution, how do we defend it when neither extension beat ConvNeXt U-Net, and what next.

**Done (me)**
1. **Ensemble analysis, ensembles of saved predictions** (`scripts/run_ensemble.py`, 2 new tests; no GPU; `results/analysis/C17_ensembles/report.md`):
   - averaging ConvNeXt U-Net with SLG-Net and RefFrac gives the best out-of-fold macro-F1 so far (.842 vs .825), but it is not significant (p .12) and hardly more than averaging two ConvNeXt U-Nets (.828);
   - on the test set ConvNeXt U-Net + SLG-Net gets 189 of 210 right (macro-F1 .843), but it is the weakest ensemble out of fold, so this is not evidence. Exploratory, supplement at most.
2. **Analysis/10** (`Analysis/10_Novelty_Defense_and_Next_Plan.md`):
   - the combined idea: segment first (ConvNeXt U-Net), then make the decisions use the right evidence (region grounding, healthy references), each tested;
   - five points of novelty and five contributions;
   - a candid view of Q2/Q3 chances, with reviewers' likely objections and our answers;
   - every accuracy option with its Kaggle hours;
   - the test set cannot detect differences under about 4–5 accuracy points (9–10 femurs);
   - the numbered plan.
3. **Trackers:** EXPERIMENTS.md, PROJECT_TRACKER.md, README.md.

**Next**
- You:
  1. merge this PR;
  2. answer the second-backbone card (recommended: write first, run it later).
- Me: the figures (Fig. 2, Fig. 3), then the manuscript draft in `manuscript/`.

---

## 2026-11-28 · Step 21: ConvNeXt U-Net's deletion test, and the plan of the combined paper

**Done (you)**
- Merged PRs #17 and #18 and chose one paper (Paper B's findings join Paper A).
- Ran `A1_m0_deletion` from `main` and put its zip in `results\_inbox\filed\`.

**Done (me)**
1. **Filed `A1_m0_deletion`** (register line 39): from `080a0c5`, 5/5 folds, 2.46 h. It replicates ConvNeXt U-Net (921 vs 922 correct out of fold, macro-F1 .825 vs .825).
2. **The test fixed in Analysis/06 section 13** (`scripts/run_interpretability.py --compare-deletion`, 2 new tests):
   - of the 525 fractured femurs that both models get right, removing the predicted region makes 64.2% wrong for SLG-Net and 48.2% for ConvNeXt U-Net (117 vs 33 femurs, p < .001);
   - test set 65.5% vs 52.6% (p .002), the same direction; both controls lose under 1.5%;
   - **verdict: SLG-Net's location and grade decisions depend on the fracture region more than ConvNeXt U-Net's.** This is now SLG-Net's main claim (SLG-Net interpretability analysis, section 2b, Analysis/06 section 14).
3. **Plan of the combined paper** (`Analysis/09_Combined_Paper_Plan.md`): what "one paper" means, what it claims (8 claims with their evidence), outline, tables and figures, and what is left.
4. **Trackers:** EXPERIMENTS.md, PROJECT_TRACKER.md (Paper A milestone 3 reached; compute 69.2 h), README.md, kaggle/README.md.

**Next**
- You:
  1. merge this PR;
  2. decide on the optional second-backbone check (about 6–8 h; see our thread).
- Me: the figures from the filed results (Fig. 2, Fig. 3), then the manuscript draft (Methods and Results first).

---

## 2026-11-28 · Step 20: SLG-Net geometry, the ConvNeXt U-Net deletion test prepared, Paper B's final runs analysed (RefFrac analyses)

**Done (you)**
- Ran the eight Paper B final runs from `B-v1-frozen` and put their zips in `results\_inbox\filed\`, with `A6_slgnet.zip` (SLG-Net's maps).
- Chose option A for Paper A: keep SLG-Net as pre-registered and add ConvNeXt U-Net's deletion test. Merged PR #16 (the run `A1_m0_deletion` and its rule, `Analysis/06` section 13).

**Done (me)**
1. **Filed the eight runs** (register lines 31–38): all from `1c88912`, 5/5 folds, exit 0, 28.6 h in all. Each has its `NOTES.md`.
2. **SLG-Net's geometry test** (SLG-Net interpretability analysis, section 4): its decided grades follow its own region (Garden height AUC .87 OOF, .98 test; location 82.4% OOF) but no better than ConvNeXt U-Net (.92, .94; 83.8%).
3. **New tool `scripts/run_refstats.py`** (6 new tests): Garden I-II McNemar between runs, the reference analysis's subgroups, every R run's reference tests, and the own-hip model's modes with their own thresholds.
4. **Reference analysis, does a reference help?** (`results/analysis/C13_paperB_reference/report.md`):
   - Dice: no (every difference ≤ .005, also for small masks and for femurs with or without a partner);
   - Garden I-II recall out of fold rises with every reference model: ConvNeXt U-Net .544, the random-reference model .614, the nearest-reference model .684, RefFrac .702. RefFrac vs ConvNeXt U-Net is 12 vs 3 femurs (p .035) but Holm across the 4 pairs gives .14, the 16 test femurs show no gain, and folds 1–4 shrink it to +.109;
   - retrieval does not matter, and a random reference at prediction time changes nothing;
   - the model does use the comparison: with itself as the reference, RefFrac loses 201 of 663 found fractures.
5. **Own-hip analysis, the own other hip (own-hip model)**: not better than a retrieved femur; no pairing shortcut learnt; a fractured reference lowers P(fracture) of fractured femurs by .116.
6. **RefFrac component analysis, components**: alignment, fusion and AASN change how the reference is used, not accuracy; Garden I-II RefFrac > the no-alignment model (no alignment), Holm .031.
7. **RefFrac main-table analysis, main table**: RefFrac ties ConvNeXt U-Net (macro-F1 .826, Dice .777 OOF) and beats the base article's model YOLOv8s-seg out of fold (+.081 macro-F1, +.037 Dice); on the test set it is not better than ConvNeXt U-Net or YOLOv8s-seg.
8. **Trackers:** `Analysis/08` section 10, `EXPERIMENTS.md`, `PROJECT_TRACKER.md` (Paper B step 4 to Paper B step 6, Paper B milestone 3, compute 66.7 h), `README.md`.

**After this step (2026-11-28):** you merged PR #17 and chose to merge Paper B into Paper A as one paper (Analysis/08 section 11; no R sensitivity runs).

**Next**
- You:
  1. merge the small tracker PR for the one-paper decision;
  2. launch `A1_m0_deletion` from `main` (about 2.9 h) and send its zip.
- Me: file `A1_m0_deletion` and run the section 13 test; then plan the one combined paper (outline, main table, figures).

---

## 2026-11-27 · Step 19: analyses of Paper A's final runs (SLG-Net ablation analysis, the SLG-Net interpretability analysis, the SLG-Net main-table analysis)

**Done (you)**
- Merged PR #14 and created the tag `B-v1-frozen` (on `1c88912`, the merge of PR #14). Paper B milestone 2 is reached.

**Done (me)**
1. **Analysis tools:**
   - `scripts/run_stats.py`: `--pairs` compares chosen pairs instead of every pair, and `--family-holm` adds Holm across the compared pairs (each endpoint and scope separately). Re-running the SLG-Net second-seed check gives an identical `stats.json`.
   - `scripts/run_interpretability.py` (new, the SLG-Net interpretability analysis): the oracle test, region deletion against its control, risk–coverage and geometry consistency, from the per-case files. Every change it computes equals what the run wrote in `metrics.json`.
   - `scripts/map_geometry.py` (new): the geometry of each femur's predicted region from a run's saved probability maps. It needs only numpy and OpenCV, so it runs on your PC next to the large Kaggle zips.
   - 5 new tests (82 in all), all passing.
2. **SLG-Net ablation analysis, the ablation chain** (`results/analysis/C07_paperA_ablation_chain/report.md`):
   - only the mask task helps significantly (ConvNeXt U-Net vs ConvNeXt-T classifier: macro-F1 +.042, Holm within the chain p = .022);
   - **SLG-Net is not more accurate than ConvNeXt U-Net out of fold:** macro-F1 .806 vs .825 (p = .17), Dice .774 vs .777 (p = .08). On the test set it is ahead (+.041, 186 vs 182 correct), not significantly;
   - Geometry model (geometry) has the best out-of-fold macro-F1 (.838), but SLG-Net was named the final model before any result, so the geometry model is exploratory only;
   - folds 1–4 alone move every value by .009 or less, so the fold-0 development did not inflate the results.
3. **SLG-Net interpretability analysis, interpretability** (`results/analysis/C08_paperA_interpretability/report.md`):
   - **deletion:** removing SLG-Net's predicted region loses 64.7% of its correct fractured decisions; the same shape elsewhere loses 1.3% (p < .001). Location and grade depend on the region; the fracture decision does not;
   - **oracle:** the released mask fixes 8 of SLG-Net's 130 wrong fractured femurs and breaks 3, so better masks would help little;
   - **risk–coverage:** the 10% least confident femurs hold 32–40% of the errors for every model; SLG-Net (32.4%) is not better than ConvNeXt U-Net (35.5%);
   - **geometry:** done for ConvNeXt U-Net (its decided grades follow its own region, AUC .92 for Garden height). SLG-Net waits for its maps.
4. **SLG-Net main-table analysis, the main table** (`results/analysis/C09_paperA_main_table/report.md`, Holm across 8 comparisons):
   - out of fold, SLG-Net beats the base article's model YOLOv8s-seg (macro-F1 +.061, Holm p = .006; Dice +.034) and EfficientNet-B4, and has a higher Dice than U-Net, DeepLabV3+ and SegFormer;
   - it is not significantly different from DenseNet-121, ConvNeXt-T, U-Net, DeepLabV3+, SegFormer or ConvNeXt U-Net in macro-F1;
   - test set: no macro-F1 difference survives Holm; SLG-Net has the most correct femurs (186 of 210).
5. **Trackers:** Analysis/06 section 12 (results and how Holm was applied), Analysis/08 section 9 (the tag `B-v1-frozen`), decisions on register lines 22–26, `EXPERIMENTS.md`, `PROJECT_TRACKER.md`, `README.md`, `kaggle/README.md`.

**Next**
- You:
  1. merge this PR;
  2. choose how Paper A presents SLG-Net (the decision in our thread);
  3. send `A6_slgnet.zip`, the full Kaggle output of the SLG-Net version (it holds `work/A6_slgnet/prob_maps/`), for the geometry test;
  4. keep launching the Paper B final runs from `B-v1-frozen`, and send their zips.
- Me: SLG-Net's geometry test when its maps arrive; the RefFrac analyses as the R runs arrive.

---

## 2026-11-27 · Step 18: 11 runs filed; the SLG-Net second-seed check (Paper A's freeze stands); the RefFrac development analysis (Paper B's settings frozen)

**Done (you)**
- Merged PR #12 and created the tag `A-v1-frozen`, then merged PR #13.
- Ran eight Kaggle sessions:
  - `A_dev_seed2` from `main`;
  - the five final runs `A2_region` … `A6_slgnet` from the tag;
  - `R_dev_round1` and `R_dev_round2` from `main`.
- Put the zips and notebooks in `results\_inbox\filed\`.

**Done (me)**
1. **Verified the tag and the launches:**
   - `A-v1-frozen` points at `f96f84c`, the merge of PR #12;
   - each final run's log shows that commit, and all five trained 5 of 5 folds with exit code 0 (2.38–2.91 h each);
   - `A_dev_seed2` cloned `f96f84c`, and the R development groups cloned `2619b39` (the merge of PR #13).
2. **Filed 11 runs** (register lines 20–30): the eight zips hold 11 runs, because each group zip holds two. Every run was checked:
   - all folds present;
   - every out-of-fold femur predicted once, by the model that did not train on it;
   - `metrics.json` equal to a re-evaluation of the per-case files.
   The second-seed runs were filed and judged first; **no final result was opened before the SLG-Net second-seed check.**
3. **SLG-Net second-seed check, Paper A's second-seed check** (`results/analysis/C11_paperA_seed2/report.md`), by the rule of Analysis/06 section 10:
   - over the two seeds, pooling at 1/32 only beats the base by **+.054 macro-F1** (.827 vs .773), with Dice +.016 and .827 ≥ .79;
   - all three conditions hold, so **the freeze stands** and the five final runs are valid;
   - seed noise: macro-F1 moved by at most .004 between seeds, and Dice by .010.
4. **RefFrac development analysis, Paper B's fold-0 development** (`results/analysis/C12_paperB_dev_fold0/report.md`), by the rule of Analysis/08 section 4:
   - **go / no-go passes:** the base (mean of two seeds) has Dice .770 on fractured femurs (ConvNeXt U-Net .749) and macro-F1 .818 (ConvNeXt U-Net .822);
   - Whole-reference question (attention over the whole reference): Dice +.009, below .01 and within the seed noise N = .009, and macro-F1 −.022, so the local window stays;
   - Margin-loss question (AASN's margin loss): Dice −.014, so there is no margin loss;
   - **the model uses its references:** with the target as its own reference, Dice falls by .090 and P(fracture) on fractured femurs by .49. A random healthy reference instead of the 3 nearest changes Dice by only .004–.005 (a first hint for the reference question);
   - the difference map hits the fracture in 64% and 92% of fractured femurs (two seeds), against 8% by chance.
5. **Paper B's freeze, ready** (Analysis/08 section 8): no setting changes.
   - The eight final runs are in `kaggle/runs.json`: `R4_refrac`, `R3_nearest_ref`, `R2_random_ref`, `R7_partner`, `R1_aasn`, `R5_concat`, `R6a_no_align` and `R6b_affine`.
   - The training code is unchanged since the development runs (`2619b39`).
   - Measured cost: an RefFrac fold takes 81 min on one T4. So the k = 3 runs take about 4.2 h each, the k = 1 runs about 3 h: **about 29 h in all.**
6. **Notes and trackers:** run notes for all 11 runs; register decisions; addenda Analysis/06 section 11 and Analysis/08 section 8; `kaggle/README.md` (measured times, the R final runs, the steps for the tag `B-v1-frozen`), `EXPERIMENTS.md`, `PROJECT_TRACKER.md`, `README.md`.

**Next**
- You:
  1. merge this PR;
  2. create the tag `B-v1-frozen` on `main` (GitHub → Releases, as for `A-v1-frozen`);
  3. launch `R4_refrac` with `BRANCH = "B-v1-frozen"`; then `R3_nearest_ref` and `R2_random_ref`, `R7_partner`, `R1_aasn`, and `R5_concat`, `R6a_no_align`, `R6b_affine`, as your GPU quota allows;
  4. send the zips as they finish.
- Me: the SLG-Net analyses, the analyses of Paper A's final runs (Step 19); then the RefFrac analyses as the R runs arrive.

---

## 2026-11-27 · Step 17: Paper B step 2 of Paper B: the RefFrac protocol, the model and the fold-0 development runs

**Done (you)**
- Merged PR #12 (`f96f84c`) and created the tag `A-v1-frozen` on it, so Paper A's final runs start from the frozen code.

**Done (me)**
1. **The Paper B step 2 protocol, written before any R run** (`Analysis/08_Step5_PaperB_RefFrac_Protocol.md`):
   - **the eight reference runs** (section 1): each differs from RefFrac (the main method) in one component, and all use ConvNeXt U-Net's recipe unchanged;
   - **the model exactly** (section 2):
     - the references go through the same encoder, without gradients;
     - alignment at 1/16 and 1/32: local cross-attention, none, or a global affine transform;
     - fusion [T, T − R̃, |T − R̃|] or concatenation, started as the identity, so the untrained network computes ConvNeXt U-Net's function;
     - AASN-style model = AASN adapted to femur crops (its margin loss on projected features);
     - Own-hip model = the patient's own healthy hip, tested with five kinds of reference to measure the pairing shortcut;
   - **the reference tests** every run records (section 2.6): the target as its own reference (`self`) and a random healthy femur (`random`); the own-hip model instead `blind`, `retrieved`, `random` and `fractured`; and a pointing game for the difference map;
   - **a fact from the reference table alone:** fractured femurs get less similar references than healthy ones (nearest centred cosine .574 vs .612 out of fold), the signal RefFrac is meant to use;
   - the honesty rules (section 3), the fold-0 development and its decision rule (section 4), the final runs, the RefFrac analyses and compute (section 5), and the known limitations (section 6).
2. **The code** (`src/femurseg/refnet.py`, new; `--net ref:<timm model>:R1..R7` in `scripts/train_net.py`):
   - the reference table is checked against the fold file and the bank rules before training;
   - the references are loaded and mirrored as the table says, flipped with the target, and augmented on their own;
   - each reference test writes its own per-case files and probability maps; the summary adds the tests and the pointing game.
   - **ConvNeXt U-Net and SLG-Net are untouched:** on the smoke data their outputs are byte-identical to `main` (`f96f84c`). So `A_dev_seed2`, launched from `main`, trains the same code before or after this PR.
3. **Tests on the CPU:**
   - 11 new unit tests (`tests/test_refnet.py`): the untrained RefFrac equals ConvNeXt U-Net, no gradient reaches the references, the attention window, the alignments, the losses, the reference policies, bad tables refused, the references flipped with the target, and the pointing game. **All 73 unit tests pass** (every file except `tests/test_data.py`, which needs the dataset);
   - **the end-to-end smoke test passed** (`tests/smoke_train_refnet.py`, 9 min): the pre-flight of all 8 variants with their references; a 5-fold RefFrac run and a 5-fold the own-hip model run with their reference tests; a development group run through the Kaggle launcher, filed by `register_run.py` and compared with ConvNeXt U-Net by `run_stats.py --folds 0`.
4. **Fold-0 development runs** in `kaggle/runs.json` (Analysis/08 section 4), about 80 min per session, `BRANCH = "main"`:
   - `R_dev_round1` = `R4_dev_base` (GPU 0) + `R4_dev_base_s2` (the same with seed 2027, GPU 1);
   - `R_dev_round2` = `R4_dev_global` (whole-reference question: attention over the whole reference) + `R4_dev_margin` (margin-loss question: plus AASN's margin loss).
   - **The rule was written before the runs** (RefFrac development analysis):
     - base = the mean of the two seeds; go/no-go: Dice on fractured femurs ≥ .739 and macro-F1 ≥ .79 (ConvNeXt U-Net's fold 0: .749 and .822);
     - an alternative is adopted only if its Dice beats the base by ≥ .01 and by more than the seed noise, with macro-F1 at most .02 lower.
5. **Trackers:** `kaggle/README.md`, `results/EXPERIMENTS.md` (planned runs; the RefFrac analyses), `PROJECT_TRACKER.md` (Paper B step 2 in progress, Paper A milestone 2 reached with the tag, two decisions), `README.md`.

**Next**
- You:
  1. merge this PR;
  2. keep Paper A first: `A_dev_seed2` (`BRANCH = "main"`) and the five final runs (`BRANCH = "A-v1-frozen"`);
  3. then launch `R_dev_round1` and `R_dev_round2` (`BRANCH = "main"`), as your GPU quota allows;
  4. send the zips as they finish.
- Me:
  - SLG-Net second-seed check as soon as `A_dev_seed2` is filed, then the SLG-Net analyses when the final runs are in;
  - RefFrac development analysis when both R_dev rounds are filed; then the freeze of RefFrac (tag `B-v1-frozen`, made by you) and the final the eight reference runs in `kaggle/runs.json`.

---

## 2026-11-27 · Step 16: SegFormer-B2 and R00_r2 filed; the segmenter analysis; baseline table v1 (baseline table); Paper A's freeze approved; second-seed check

**Done (you)**
- Merged PR #11 (`d3d73af`). `R00_reference_bank_r2` and the relaunched `S09_segformer_b2` finished, and you sent both zips.
- Approved the freeze of Paper A's settings and the five final runs. You also asked for the second-seed check of the base and of 1/32 pooling, to run at the same time.

**Done (me)**
1. **Filed** the two runs (register lines 18 and 19). SegFormer-B2 was checked like the earlier runs: all 5 folds, every out-of-fold femur predicted once by the model that did not train on it, `metrics.json` equal to a re-evaluation of the per-case files.
2. **R00_reference_bank_r2, Paper B:** check 1 = **804 of 810 (99.3%)**, exactly as the review predicted, and the figure shows every reference with the pelvis on the target's side. **Step 1 of Paper B is complete** (Analysis/07 section 9). Compared with version 1, the rule changed mainly the orientation of the references (same nearest femur in 87.1% of rows, same orientation in 57.6%).
3. **Segmenter analysis, the segmenters vs YOLO** (`results/analysis/C04_segmenters_vs_yolo/report.md`), research the segmentation question:
   - **ConvNeXt U-Net has the best Dice** in every view (OOF .777, test ensemble .744). Out of fold it beats YOLO (+.037), SegFormer (+.011), U-Net (+.029) and DeepLabV3+ (+.028), all Holm p ≤ .0003.
   - **On the 210 test femurs** ConvNeXt U-Net beats U-Net and DeepLabV3+ (Holm p ≤ .0005), but its lead over YOLO (+.018, p = .36) and SegFormer (+.006, p = .44) is not significant.
   - YOLO's Dice deficit comes mostly from missed fractures (51 of 680 out of fold, against 16–28): on the fractures it finds, its masks are as good as ConvNeXt U-Net's.
   - **SegFormer (SegFormer-B2) is the best standard segmenter** and classifies like ConvNeXt U-Net. U-Net and DeepLabV3+ are no better than YOLO.
   - All five models draw the test neck fractures 1.7–2.0 times larger than the test masks (the annotation shift of the YOLO resolution analysis).
4. **Baseline table v1 = the baseline-table milestone** (`results/analysis/M1_baseline_table/report.md`): all ten baselines side by side, with intervals, test fold models and calibration. Planned for 13 Dec, reached on 27 Nov.
5. **Paper A's freeze** (Analysis/06 section 10):
   - The tag `A-v1-frozen` goes on `main` after this PR. GitHub refused my push of the tag (this session may push only its own branch), so you create it on GitHub in one step.
   - The training code at that commit is identical to `f342b8a`, which trained the development runs.
6. **Second-seed check** (`kaggle/runs.json`, group `A_dev_seed2`, about 55 min, `BRANCH = "main"`): `A6_dev_base_s2` and `A6_dev_scale32_s2` repeat the two development runs with seed 2027. **The rule was written before the runs** (Analysis/06 section 10, analysis the SLG-Net second-seed check):
   - 1/32 pooling stays if, on the mean of the two seeds, it beats the base by ≥ .02 macro-F1, loses ≤ .01 Dice and reaches macro-F1 ≥ .79;
   - otherwise the freeze goes back to you before any final-run result is opened.
7. **Notes and checks:** run notes for SegFormer-B2 and R00_r2, register decisions, the protocol addenda (Analysis/06 section 10, Analysis/07 section 9). Only `runs.json` changed among the code files; its tests pass (6 of 6).

**Next**
- You:
  1. merge this PR;
  2. create the tag `A-v1-frozen` on `main` (GitHub → Releases);
  3. launch `A_dev_seed2` (`BRANCH = "main"`) and `A6_slgnet` (`BRANCH = "A-v1-frozen"`); then `A2_region`, `A3_geometry`, `A4_hierarchy` and `A5_shared_grade` (same tag), two sessions at a time, as your GPU quota allows;
  4. send the zips as they finish.
- Me:
  - SLG-Net second-seed check (second seed) as soon as `A_dev_seed2` is filed, then the SLG-Net analyses when the final runs are in;
  - Paper B step 2's protocol: the Siamese RefFrac model and the eight reference runs.

---

## 2026-11-27 · Step 15: seven runs filed; the classifier analysis and the SLG-Net development analysis; Paper B's orientation rule reviewed

**Done (you)**
- Merged PR #10 (`dc152a9`). Seven Kaggle sessions finished: `S04_densenet121`, `S05_efficientnet_b4`, `S07_unet_r34`, `S08_deeplabv3p_r34`, `A_dev_round1`, `A_dev_round2` and `R00_reference_bank`.
- Relaunched `S09_segformer_b2` with the dataset attached. It is still running.

**Done (me)**
1. **Filed** the seven zips as nine runs (register lines 9–17; each group zip holds two development runs). Every run was checked:
   - all folds present;
   - every out-of-fold femur predicted once, by the model that did not train on it;
   - `metrics.json` equal to a re-evaluation of the per-case files.
2. **SLG-Net development analysis, Paper A's fold-0 development** (`results/analysis/C06_paperA_dev_fold0/report.md`), by the fixed rule of Analysis/06 section 4:
   - **go / no-go fails:** `A6_dev_base` has macro-F1 .776 < .79 (ConvNeXt U-Net .822). Accuracy is the same (184/208); two of the 7 subtrochanteric femurs make the gap (p = .25);
   - Teacher-forcing question: teacher forcing stays (+.008);
   - Detached-mask question: the end-to-end mask stays (+.019, short of .02);
   - **Pooling-scale question: region pooling at 1/32 only** (+.052, Dice +.006). With it the heads match ConvNeXt U-Net (.827);
   - design review: the 1/16 region features caused the shortfall, not the heads. The proposed freeze is teacher forcing 30 epochs, end-to-end mask, pooling at 1/32 (Analysis/06 section 9). The five final runs `A2_region` … `A6_slgnet` are in `kaggle/runs.json` and wait for your approval of the freeze.
3. **Classifier analysis, the classifiers vs YOLO** (`results/analysis/C03_classifiers_vs_yolo/report.md`):
   - both article classifiers are reproduced (DenseNet121 84.8 ± 2.0% against 83.8%; EfficientNet-B4 80.6 ± 1.5% against 79.0%);
   - out of fold, DenseNet121 and ConvNeXt-T beat YOLO (DenseNet121: accuracy +3.5 points, macro-F1 +.058, Holm p = .002), mostly by half as many detection errors;
   - on the test set YOLO's ensemble is ahead (88.1%), not significantly, thanks to better location (2 errors against 8–9).
4. **Reference bank, Paper B's reference bank:** check 1 failed (mirror check 58.4% < 60%). The ImageNet features hardly see left and right, because ImageNet training uses random flips. So the rule required a review of the orientation rule.
   - **Review** (`scripts/check_orientation.py`, run on your PC's images, no labels; `results/analysis/C10_paperB_orientation_review/`): a femur's pelvis side, read as the brighter half of the upper image, gives the two femurs of an x-ray opposite sides in 402 of 405 x-rays (99.3%). It agrees with pixel alignment for 99.2% of random pairs of different patients.
   - **Version 2** (Analysis/07 section 8): a reference is mirrored when its pelvis side differs from the target's. Code `refbank.py` and `build_reference_bank.py` changed; new run `R00_reference_bank_r2` (about 3 min).
5. **Calibration fix:** `run_stats.py` now fits a temperature for network runs whose per-case file writes a true-class probability as 0 (below 8 decimals). This affected one femur each of EfficientNet-B4 and A6_dev_detach. YOLO stays "not applicable", and no earlier value changed.
6. **Notes and tests:**
   - run notes for the nine runs;
   - 3 new unit tests (pelvis side, given orientation, the calibration of a written 0): 66 unit tests in all, and the 62 that need no data pass;
   - the reference-bank smoke test passes.

**Next**
- You:
  1. merge this PR;
  2. run `R00_reference_bank_r2` (`BRANCH = "main"`, about 3 min);
  3. say whether Paper A's settings may be frozen. If yes, I tag `A-v1-frozen` and you launch `A2_region` … `A6_slgnet` with `BRANCH = "A-v1-frozen"` (about 13 h in all);
  4. send SegFormer-B2's zip when it finishes.
- Me:
  - Segmenter analysis when SegFormer-B2 is filed;
  - the checks of `R00_reference_bank_r2`, then Paper B step 2's protocol (the Siamese model).

---

## 2026-11-27 · Step 14: Paper B step 1 of Paper B, the pair index and the bank of healthy reference femurs

**Done (you)**
- Merged PR #9 (`b35eb97`): the launcher's data check and calibration.

**Done (me)**
1. **Protocol** `Analysis/07_Step4_PaperB_Reference_Bank_Protocol.md`, fixed before any feature is computed:
   - the bank of fold model k is the healthy femurs of its 4 training folds (290 or 291); held-out and test femurs are never in it;
   - a femur never gets a reference from its own group (its x-ray, its partner, the duplicate x-ray 00262);
   - similarity is the cosine of frozen ImageNet ConvNeXt-T features (ConvNeXt U-Net's starting weights), centred on the mean of the fold model's training femurs; each bank femur is tried as released and mirrored, and used in the better orientation;
   - kept per femur and fold model: the 5 nearest, one random healthy femur (run the random-reference model, swap test a) and one random fractured femur (swap test b), drawn with a seed made from the file name;
   - seven checks before Paper B step 2, with a decision rule for the mirror check (≥ 80% as written, 60–80% stated as a limitation, below 60% review).
2. **Code:** `src/femurseg/refbank.py` (the rules) and `scripts/build_reference_bank.py` (the run). Run `R00_reference_bank` is in `kaggle/runs.json` (about 10 min, one T4). The launcher's data check covers it too.
3. **Checks:**
   - 6 new unit tests (`tests/test_refbank.py`): the counts of the real fold file (banks of 291, 290, 290, 291 and 290 femurs; 334 + 64 fractured femurs with a healthy partner), the exclusion of the own group, the orientation rule, centring on training femurs only, the seeded draws and the checks. All 63 unit tests pass.
   - A smoke test (`tests/smoke_reference_bank.py`) runs the whole run through `kaggle/run.py` on the synthetic data, on the CPU, in under a minute. It passed.

**Next**
- You: run `R00_reference_bank` (`BRANCH = "main"`, about 10 min) in any free session once this PR is merged. It does not depend on the baselines or the development rounds.
- Me: file it and read the checks of section 4, then Paper B step 2's protocol (the Siamese model).

---

## 2026-11-27 · Step 13: SegFormer-B2's failed launch, a data check in the launcher, and calibration

**Done (you)**
- Merged PR #8 (`f342b8a`). Started six Kaggle sessions at the same time: `S07_unet_r34`, `S04_densenet121`, `S08_deeplabv3p_r34`, `S05_efficientnet_b4`, `A_dev_round1` and `A_dev_round2`.
- `S09_segformer_b2` stopped at once with "no folder with train/images and test/images found under /kaggle/input" (exit code 1, 0.0 min, commit `4820f6b`).

**Done (me)**
1. **Why SegFormer-B2 failed:** that session found no dataset under `/kaggle/input`, most likely because no dataset was attached to its notebook. The code is not at fault: the other sessions find the data, and nothing was trained. The zip holds only `run_meta.json`. It is renamed `results/_inbox/filed/results_S09_segformer_b2_failed_no_data.zip` and not filed, so the name `S09_segformer_b2` stays free for the relaunch.
2. **The launcher now checks the data first** (`kaggle/run.py`):
   - before installing anything, a training run (or a parallel group) looks for `train/images` and `test/images`;
   - if they are missing, the log shows **NO DATASET FOUND**, what `/kaggle/input` holds, and how to attach the dataset; the run stops within seconds with exit code 2, and `run_meta.json` records the reason;
   - `scripts/register_run.py` does not file a run that never started; in a parallel group, the other run is still filed;
   - 6 new tests (`tests/test_kaggle_run.py`).
3. **Calibration** (`scripts/run_stats.py`, protocol `Analysis/06_…` section 6):
   - one temperature per run, fitted on its out-of-fold femurs, then applied unchanged to the test set;
   - ECE, Brier score and NLL are reported before and after, for the OOF femurs, the test ensemble and the fold models;
   - it is reported only: no threshold or decision uses it, and each femur keeps its most probable class.
4. **First calibration values** (from the filed runs, no new training):

   | Run | Temperature | ECE, OOF | ECE, test ensemble | ECE, test fold models |
   |---|---|---|---|---|
   | ConvNeXt-T classifier | 3.43 | .127 → .046 | .102 → .066 | .156 → .066 |
   | ConvNeXt U-Net | 3.14 | .108 → .040 | .103 → .064 | .131 → .062 |

   - Both models are over-confident by about the same factor, and one temperature fitted on OOF also works on the test set.
   - Not applicable to the YOLO runs: YOLO gives probability 0 to every class without a detected instance. For 73–99 of the 1,043 OOF femurs that is the true class, so the NLL is undefined. Their ECE and Brier are reported before calibration only.
5. **Checks:**
   - 8 new unit tests (6 launcher, 2 calibration); all 57 unit tests pass.
   - The CPU smoke test now also checks calibration in both statistics steps, and every step passed. One new check was too strict (it did not allow the note for a temperature at the end of its search range); it was corrected and holds on the same outputs.

**Next**
- You: in the SegFormer-B2 notebook, open the right panel → **Input** → **Add Input**, add `utopianstar/dataset`, keep `RUN = "S09_segformer_b2"` and `BRANCH = "main"`, and Save Version (about 3.3 h). Put each zip in `results/_inbox/` as it finishes.
- Me: file each zip; the classifier analysis and the segmenter analysis → **the baseline table**; the SLG-Net development analysis from the two development rounds; meanwhile Paper B step 1 of Paper B (protocol for the pair index and the retrieval bank).

---

## 2026-11-27 · Step 12: Paper A's protocol (Step 3) and SLG-Net code, tested on the CPU

**Done (you)**
- Merged PR #7 (`4820f6b`), which filed YOLO11s-seg, ConvNeXt-T classifier and ConvNeXt U-Net with the YOLO version analysis and the mask-task analysis. The baselines ResNet-34 U-Net, DenseNet-121, ResNet-34 DeepLabV3+, SegFormer-B2 and EfficientNet-B4 are next on Kaggle.

**Done (me)**
1. **Protocol** `Analysis/06_Step3_PaperA_Protocol.md`, fixed before any SLG-Net result:
   - what each of the five SLG-Net chain runs adds on top of ConvNeXt U-Net, with the Step 2 recipe unchanged;
   - three fold-0 development questions: the teacher-forcing question forcing, the detached-mask question a detached mask, the pooling-scale question region pooling at 1/32 only;
   - their decision rule against ConvNeXt U-Net's own fold-0 model, the freeze (tag `A-v1-frozen`), the interpretability tests, and the final runs and the SLG-Net analyses.
2. **SLG-Net code** `src/femurseg/slg.py`, used as `--net slg:convnext_tiny.fb_in22k_ft_in1k:<A2..A6>` in `scripts/train_net.py`:
   - region pooling inside the predicted mask at 1/16 and 1/32, weighted by the mask confidence;
   - 8 geometry numbers of the mask (area, centroid, height, width, orientation, confidence);
   - fracture → location → grade heads whose 6-class probabilities come from the chain rule; one grade trunk per location (hierarchy model) or a shared one (shared-trunk model, SLG-Net); logit adjustment with the training fold's priors (SLG-Net, training only);
   - teacher forcing: the heads get the released mask with a probability that falls from 1 to 0 over the first 30 epochs.
3. **Interpretability tests inside the training run** (`--extra-tests oracle,deletion`): every held-out and test femur is predicted again with the released mask (oracle), with the predicted region blurred out (deletion), and with the same shape blurred elsewhere (control). Each test gets its own per-case files and metrics.
4. **Kaggle:** `kaggle/run.py` can start two runs in one session, one per T4 (a *parallel group*, for example `A_dev_round1`). Their image cache is built once. `register_run.py` files the group's zip as separate runs, and `run_stats.py --folds 0` compares runs on fold 0 alone.
5. **Checks:**
   - 10 new unit tests (`tests/test_slg.py`): chain-rule probabilities, the geometry of a drawn ellipse, region pooling, logit adjustment, teacher forcing, a detached mask, the deletion images. The 39 earlier unit tests still pass.
   - The CPU smoke test now also trains SLG-Net on 5 folds with both tests, runs a parallel group of two fold-0 runs, files the group's zip and compares the runs with ConvNeXt U-Net on fold 0. It passed.
6. **ConvNeXt U-Net's fold-0 reference** (from the filed ConvNeXt U-Net, no new run): macro-F1 .822 (.735–.889), accuracy 88.5% (184 of 208), Dice on fractured femurs .749.

**Next**
- You: continue the baselines (ResNet-34 U-Net + DenseNet-121, then ResNet-34 DeepLabV3+ + SegFormer-B2, then EfficientNet-B4). After this PR is merged, run `A_dev_round1` and then `A_dev_round2` (about 55 min each) whenever a session is free; they do not depend on the baselines.
- Me: file each zip; the classifier analysis and the segmenter analysis → **the baseline table**; the SLG-Net development analysis decides the three development questions → freeze → **Paper A milestone 2**.

---

## 2026-11-27 · Step 11: YOLO11s-seg, ConvNeXt-T classifier and ConvNeXt U-Net filed; the YOLO version analysis and the mask-task analysis

**Done (you)**
- Merged PR #6 (`18e4774`) and ran `S03_yolo11s_seg_1024` (from `b1a2719`, 178 min), `S10_m0_convnext_unet` (140 min) and `S06_convnext_tiny` (88 min) on Kaggle. All 5 folds of each finished with exit code 0.

**Done (me)**
1. Filed the three runs with `scripts/register_run.py` (register lines 6–8) and wrote their `NOTES.md`. Checked each run: every training femur is predicted once, by the model that did not train on it, and `metrics.json` equals a re-evaluation of the per-case files.
2. **YOLO version analysis, YOLO11s-seg vs YOLOv8s-seg** (`results/analysis/C02_yolov8_vs_yolo11/report.md`): no difference on any endpoint (smallest Holm-corrected p = .72). YOLOv8s-seg stays the YOLO baseline.
3. **Mask-task analysis, does learning the mask help the classifier? (ConvNeXt-T classifier vs ConvNeXt U-Net)** (`results/analysis/C05_mask_task_s06_vs_s10/report.md`):
   - Yes on the 1,043 OOF femurs: accuracy 86.4% → 88.4% (Holm p = .026), macro-F1 .784 → .825 (Holm p = .013). ConvNeXt U-Net is better on all 5 held-out folds.
   - Same direction on the 210 test femurs (fold models 83.5% → 86.0%), not significant.
   - The gain comes from fewer detection and location errors. Grade errors are unchanged (65 of ConvNeXt U-Net's 121 OOF errors), with Garden I-II the weakest class.
   - ConvNeXt U-Net's mask is already better than YOLO's: Dice on fractured femurs .777 against .740 OOF (formal test in the segmenter analysis).
   - Both ConvNeXt models are over-confident (ConvNeXt U-Net's OOF threshold .018), so calibration matters.
4. `scripts/run_breakdown.py` now reports classifier and segmenter runs cleanly. Their header names the network, they are compared with the article's final model (and with its own DenseNet121 or EfficientNet-B4 where it has one), and "n/a" replaces "nan". The YOLO resolution analysis's report is unchanged.

**Next**
- You: run the remaining 5 baselines, two at a time: `S07_unet_r34` and `S04_densenet121` first, then `S08_deeplabv3p_r34` and `S09_segformer_b2`, then `S05_efficientnet_b4` (about 10 h in all). Put each zip in `results/_inbox/`.
- Me: file them, then the classifier analysis (classifiers vs YOLO) and the segmenter analysis (segmenters vs YOLO), which complete the baseline table (the baseline-table milestone). Meanwhile, Step 3 code: Paper A's SLG-Net heads on top of ConvNeXt U-Net (five SLG-Net chain runs, tested on the CPU).

---

## 2026-11-26 · Step 10: S00_net_check filed; measured run times for the seven other baselines

**Done (you)**
- Merged PR #5 (`a15364b`) and ran `S00_net_check` on Kaggle (3.5 min, exit code 0).

**Done (me)**
1. Filed it with `scripts/register_run.py` (`results/S00_net_check/`, register line 5) and wrote its `NOTES.md`.
2. Result: all 7 networks downloaded their ImageNet weights and trained on a T4.
   - Micro-batch 16: DenseNet121, ConvNeXt-T, U-Net, DeepLabV3+ and ConvNeXt U-Net.
   - Micro-batch 8 with 2 accumulated steps (still 16 images per update): EfficientNet-B4 (16 needed 14.6 GB) and SegFormer (16 ran out of memory).
3. Set the measured run times in `kaggle/runs.json`: DenseNet-121 1.6 h, EfficientNet-B4 2.1 h, ConvNeXt-T classifier 1.7 h, ResNet-34 U-Net 1.7 h, ResNet-34 DeepLabV3+ 1.5 h, SegFormer-B2 3.3 h, ConvNeXt U-Net 2.8 h (about 14.6 h in all).
4. Added the result to the protocol as an addendum (`Analysis/05_Step2_Baselines_Protocol.md` section 7). The recipe is unchanged.
5. `scripts/register_run.py` now writes "Tesla T4 x2" for a net check that used both GPUs.

**Next**
- You: run `S10_m0_convnext_unet` (about 2.8 h) and `S06_convnext_tiny` (about 1.7 h), in two sessions if two are free. Put each zip in `results/_inbox/`.
- Me: file each run; with both in, the mask-task analysis (ConvNeXt-T classifier vs ConvNeXt U-Net: does learning the mask help the classifier?). When YOLO11s-seg finishes: file it and write the YOLO version analysis (YOLOv8s-seg vs YOLO11s-seg).

---

## 2026-11-26 · Step 9: Step 2 code, one training script for the seven other baselines (classifiers, segmenters, ConvNeXt U-Net)

**Done (you)**
- Merged PR #4 (`b1a2719`) and started `S03_yolo11s_seg_1024` on Kaggle.

**Done (me)**
1. `scripts/train_net.py`: one script for the 7 remaining shared runs:
   - DenseNet-121, EfficientNet-B4 and ConvNeXt-T classifier image classifiers;
   - ResNet-34 U-Net, ResNet-34 DeepLabV3+ (ResNet34) and SegFormer-B2 (MiT-B2) segmenters;
   - the core model ConvNeXt U-Net.
   It trains 5 folds, two at a time on the two T4s, with the same rules as YOLOv8s-seg: fixed length, final weights, OOF threshold, test mean ± SD and ensemble.
2. A pre-flight before training: it downloads the weights, finds the largest batch that fits the GPU (otherwise smaller batches with gradient accumulation to 16) and times a step. `S00_net_check` runs only this, for all 7 networks.
3. Shared modules:
   - `src/femurseg/evaluation.py`: the per-case files and scores, now used by every model. It re-scores YOLOv8s-seg and YOLOv8s-seg at 640 px to exactly their `metrics.json`, and records NSD at 10 and 20 px as well.
   - `runner.py`: parallel folds with the time guard, also used by the YOLO script.
   - `torchdata.py`: every image read once into a resized cache.
   - `nets.py`: networks, losses and the decision rule.
4. Tests:
   - `tests/test_nets.py`: ConvNeXt U-Net's class output is identical to the ConvNeXt-T classifier's with the same weights; decision rules, losses and the cache.
   - `tests/smoke_train_net.py`: full 5-fold CPU runs of a classifier, a segmenter and ConvNeXt U-Net, plus both analysis scripts.
   - A learning check on synthetic data reached Dice 0.97.
   - The image cache was built from the real local data (1,253 femurs, 43.5 s). Every mask holds only its femur's class, and the smallest fracture mask has 1,722 pixels at 768 × 512 (median 23,045), well above the 500 pixels the segmenters' fracture score averages.
   - The YOLO smoke test still passes.
5. `run_stats.py` and `run_breakdown.py` handle runs without masks: classifiers get no Dice, not Dice 0.
6. The full protocol is written down before any result: `Analysis/05_Step2_Baselines_Protocol.md`.
7. Sent everything as PR #5 and synced your local folder.

**Next**
- You: merge PR #5, then run `S00_net_check` (about 15 min) in a second session on your main account with `BRANCH = "main"` (before the merge, `"claude/project-thread-kges8j"`). Put the zip in `results/_inbox/`.
- Me: file it and set the measured batch sizes and run times in `kaggle/runs.json`. The first training runs are then ConvNeXt-T classifier and ConvNeXt U-Net.
- When YOLO11s-seg finishes: I file it and write the YOLO version analysis (YOLOv8s-seg vs YOLO11s-seg).

---

## 2026-11-26 · Step 8: YOLO baselines YOLOv8s-seg and YOLOv8s-seg at 640 px filed and analysed

**Done (you)**
- Merged PR #3 and ran `S01_yolov8s_seg_1024` and `S02_yolov8s_seg_640` with Save Version, in two parallel sessions (commit `29e1852`). Both finished all 5 folds with exit code 0: YOLOv8s-seg in 176 min, YOLOv8s-seg at 640 px in 81 min.

**Done (me)**
1. Filed both runs with `scripts/register_run.py` (`results/S01_yolov8s_seg_1024/`, `results/S02_yolov8s_seg_640/`, register lines 3 and 4) and wrote their `NOTES.md`.
2. 95% intervals and paired YOLOv8s-seg vs YOLOv8s-seg at 640 px tests with `scripts/run_stats.py` → `results/analysis/C01_yolo_1024_vs_640/stats.md`.
3. New `scripts/run_breakdown.py` → `breakdown.md` in the same folder:
   - recall, precision and Dice per class;
   - every metric as mean ± SD over the 5 held-out folds and over the 5 fold models on the test set;
   - errors split like the article (detection, location, grade);
   - mask areas, and Dice under several definitions;
   - side by side with the article.
4. New `src/femurseg/reference.py`: the article's numbers (Table 2, Table 3, Fig. 3 confusion matrix). `tests/test_reference.py` checks that the typed confusion matrix gives every number the article derives from it (181/210, sensitivity, specificity, PPV, NPV, 8/6/15 errors). `tests/test_breakdown.py` checks the breakdown code; the smoke test now also runs both analysis scripts.
5. Wrote the interpretation: `results/analysis/C01_yolo_1024_vs_640/report.md`.

**Result**
- **Classification reproduces the article.** YOLOv8s-seg fold models on the test set: AUC .985 ± .005 and 6-class accuracy 84.6 ± 2.1%, against .986 ± .008 and 84.4 ± 2.5% (article, 6 runs). YOLOv8s-seg at 640 px: 82.2 ± 2.1% against 82.0 ± 3.0%.
- **The 5-model ensemble of YOLOv8s-seg is the strongest baseline:** 88.1% (185/210, 95% CI 82.9–92.1), AUC .994, 25 errors against the article's 29.
- **Dice is .02 to .04 lower than the article's** (detected fractures: .741 at both sizes vs .761 and .780). The article's "640 px gives better masks" is not reproduced: YOLOv8s-seg and YOLOv8s-seg at 640 px do not differ on any endpoint after the Holm correction.
- **Errors are mostly grades:** location is right for 96.6% of found fractures, the grade for 86.1% of those. Weak spots: Garden I–II (recall .44 ± .12) and Evans III–V called Evans I–II.
- **Finding:** the test masks of neck fractures are 35–40% smaller than the training ones (the article's test labels were reviewed by a committee). The models draw the same mask size on both, so they over-segment test neck fractures about 2 times. This explains most of the OOF-to-test Dice drop (.800 → .741).

**Decisions**
- YOLOv8s-seg is the reference YOLO baseline for both papers: fold models mean ± SD, ensemble, and OOF for development.
- Dice is reported per location, OOF and test side by side. Nothing learned from the test set is used to correct it.
- New training code records NSD at 10 and 20 px as well (2 px is uninformative: about .05).
- YOLO11s-seg at 1024 px with YOLOv8s-seg's protocol (added to `kaggle/runs.json`).

**Next**
- You: merge PR #4, then run `S03_yolo11s_seg_1024` with Save Version (about 3 h). Check how much GPU quota Kaggle shows as used this week: it tells us whether a T4 × 2 session counts once or twice.
- Me: Step 2, one training script for the three classifiers, the three segmenters and the core model ConvNeXt U-Net (768 × 512 input), tested on the CPU first.

---

## 2026-11-26 · Step 7: Kaggle check confirmed (ConvNeXt U-Net reached); Step 1 code: data loader, metrics, YOLO baselines

**Done (you)**
- Merged PR #2 and ran `S00_env_check_r2` on main (commit `2758d45`, 3.7 min, exit 0).

**Result** (`results/S00_env_check_r2/`, register line 2)
- Same data True, same folds True, all 1,253 files found, and the 104 femurs of Kaggle's val/ pooled into train.
- So the Kaggle data and folds are exactly the local ones. **Milestone ConvNeXt U-Net reached.**

**Done (me): Step 1 code, shared by both papers**
1. `src/femurseg/data.py`:
   - reads the fold file into records;
   - `fold_split` gives the training and held-out femurs of each fold;
   - `ImageStore` finds every file on any copy of the data and keeps images and masks in RAM.
2. `src/femurseg/metrics.py`:
   - segmentation: Dice, IoU, HD95 and normalised surface Dice, with the empty-mask conventions stated;
   - classification: AUC, sensitivity and specificity, 6-class accuracy, macro-F1, balanced accuracy, kappa;
   - also: the paper's error breakdown (detection, location, grade), calibration (ECE, Brier) and the Youden threshold. Ties go to the higher sensitivity.
3. `scripts/train_yolo_seg.py`, for baselines YOLOv8s-seg and YOLOv8s-seg at 640 px:
   - training: YOLOv8-seg from COCO weights, 100 epochs, Ultralytics 8.4.219 defaults, final weights. The held-out fold is never used to pick an epoch.
   - prediction: the paper's rule (fracture = any instance, class and mask of the top instance).
   - threshold: fitted on the out-of-fold predictions only, and also reported at Ultralytics' default 0.25.
   - test set: mean ± SD of the 5 fold models, and their ensemble.
   - Kaggle: two folds run at a time, one per T4, with an 11-hour time guard.
   - outputs: `metrics.json`, `summary.md` (with the paper's numbers alongside), and per-case CSVs for the statistics later.
4. `tests/`:
   - 13 metric checks against brute-force definitions and scikit-learn;
   - 4 checks of the fixed folds;
   - a CPU smoke test of the whole YOLO pipeline on a synthetic dataset with Kaggle's folder layout (val/ pooling, 5 folds two at a time, export, time guard).
   - All pass.
5. `kaggle/runs.json`: added `S01_yolov8s_seg_1024` (about 5–6 h) and `S02_yolov8s_seg_640` (about 2–3 h). `ultralytics==8.4.219` is pinned.
6. **Correction:** the paper's best-Dice setting is YOLOv8-*small* at 640 px (test Dice .780), not nano. YOLOv8s-seg at 640 px is now `S02_yolov8s_seg_640`, and Reports 03 and 04 are fixed.
7. `src/femurseg/stats.py` (statistics module) and `scripts/run_stats.py`:
   - 95% intervals: bootstrap over whole x-rays, because the two femurs of an x-ray are not independent. AUC also gets a DeLong interval, and accuracy an exact one.
   - Paired tests between runs on the same femurs: DeLong for AUC, McNemar for right/wrong decisions, a randomisation test for macro-F1, and Wilcoxon for Dice. Holm correction is applied.
   - Results go to `results/analysis/<name>/`, so run folders stay untouched.
   - 9 checks pass. One of them reproduces the paper's accuracy interval exactly: 181 of 210 correct gives 80.77–90.55 (exact Clopper–Pearson). So our intervals and the paper's are directly comparable.

**Differences from the paper** (stated in each run's NOTES and later in the papers)
- We use final weights, where the paper kept the best-validation checkpoint.
- We train 5 fold models, where the paper trained 6 seeds on one split.
- We use Ultralytics 8.4 defaults; the paper did not report its version or hyper-parameters.
- Our fracture threshold comes from out-of-fold predictions.

**Next**
- You: merge PR #3, then run `S01_yolov8s_seg_1024` with Save Version (guide in the thread), then `S02_yolov8s_seg_640`.
- Me, while YOLOv8s-seg runs: the next baselines (YOLO11s-seg, the three classifiers). When YOLOv8s-seg is back: file it and add 95% intervals with `scripts/run_stats.py`.

---

## 2026-11-26 · Step 6: Setup merged; first Kaggle run (environment check)

**Done (you)**
- Merged PR #1 into `main` and made `main` the default branch.
- Created the Kaggle notebook `hipfx-launcher` and ran `S00_env_check` on main (commit `37d8d0f`).

**Result** (`results/S00_env_check/`, register line 1)
- Kaggle gives 2 × Tesla T4 (15.6 GB each, about 23–24 fp16 TFLOPs), 4 CPU cores and 32 GB RAM, with Python 3.13, torch 2.11 and CUDA 13.0. timm and albumentations are installed; ultralytics and segmentation-models-pytorch are not.
- **Surprise:** Kaggle's `val/` folder is not empty. It holds 104 femurs, so train has 939 instead of 1,043, and the split check said "same data False".
- File-by-file comparison showed:
  - all 939 Kaggle train files and all 210 test files are pixel- and label-identical to the local copy;
  - the 104 local training femurs missing from Kaggle's train match Kaggle's val/ in count and labels.
  - So Kaggle's val/ is part of the official training set, not the paper's missing validation set.
  - It also splits 57 x-rays between train and val, which would leak if used for validation.
- Reading an image from Kaggle's input folder takes 98 ms, against 17 ms locally.

**Fix**
- All code now pools `val/` back into train (`src/femurseg/paths.py`).
- `scripts/make_splits.py` and `kaggle/env_check.py` use it. The env check also confirms that every file in `splits/folds_v1.csv` is found.
- Tested on the local data: the CSV is byte-identical to `splits/folds_v1.csv`.
- Tested on a copy of Kaggle's exact folder layout: same data True, same folds True, all files found True.

**Next**
- You: merge PR #2, then run `S00_env_check_r2` with Save Version to confirm on the real Kaggle files.
- Me: Step 1. The data loader caches all images in RAM because of the slow reads. Also the metrics and statistics modules, and the YOLO reproduction runs YOLOv8s-seg and YOLOv8s-seg at 640 px with `ultralytics` installed through `kaggle/runs.json`.

---

## 2026-11-26 · Step 5: Decision for Papers A and B in parallel; execution plan; documentation tools

**Decided (by you)**
- Run **Option A (SLG-Net)** and **Option B (RefFrac)** in parallel, as two papers.
- No radiologist or other clinician is available.
- Every experiment and its result must be documented in the local folder and in the repository.

**Done**
1. Wrote `Analysis/04_Execution_Plan_A_and_B.md`:
   - **Shared foundation:** split, loader, metrics, the nine baselines and the core model ConvNeXt U-Net. ConvNeXt U-Net is the second step of the SLG-Net ablation chain and the "no reference" starting point of RefFrac, so it is trained once and used twice.
   - **No-clinician plan:** no reader study, re-annotation or clinical claims. Interpretability is shown by five measurable tests (oracle, region deletion, geometry consistency, pointing game, risk–coverage). Technical and informatics journals are the targets.
   - **5-fold out-of-fold validation** explained step by step, with four honesty rules.
   - **Track B:** research the reference question to the alignment-and-fusion question. Main method: retrieved healthy references, k = 3, from the fold's own training bank. The eight reference runs, with the contralateral shortcut study and swap tests. Primary endpoints: Dice on fractured femurs and Garden I–II recall.
   - **Compute:** A + B ≈ 120–135 GPU-h (A alone ≈ 65–72), about 4–4.5 weeks of free quota spread over 10 weeks, with a peak of about 20 h per week.
   - **Timeline:** Paper A submission about 21 Feb 2027, Paper B about 14 Mar 2027, each with a 2-week buffer.
2. Updated Report 03: decision banner, new run names for the nine baselines, and validation wording matching Report 04.
3. Documentation tools:
   - `results/RUN_NOTES_TEMPLATE.md`, the per-run notes: why, what changed, result, what we learnt, decision.
   - `results/_inbox/` for zips downloaded from Kaggle.
   - `scripts/register_run.py`, which files a zip into `results/<RUN>/`, creates `NOTES.md`, appends the register line and moves the zip to `_inbox/filed/`. It was tested on a mock run zip.
   - `results/EXPERIMENTS.md` restructured: planned runs on top, the register at the bottom.
4. Kaggle: the environment check is now run `S00_env_check`. Updated the launcher, `runs.json` and `kaggle/README.md`.
5. Updated README, `results/README.md` and `PROJECT_TRACKER.md` (shared / Track A / Track B phases, milestones for both papers, decisions log).
6. Created an empty `main` branch as the base, and opened a pull request with the whole setup for your review.

**Next**
- You: review and merge the pull request, then run `S00_env_check` on Kaggle and put `results_S00_env_check.zip` in `results/_inbox/`.
- Me (Step 1, shared): data loader, metrics and statistics modules, then the YOLO reproduction runs YOLOv8s-seg and YOLOv8s-seg at 640 px.

---

## 2026-11-26 · Step 4: Ranking the directions, research plan, repository set-up

**Done**
1. Scored the nine directions on novelty, evidence in our data, chance of a clear result, Kaggle feasibility and reviewer value. Ranking: the hierarchical-grading direction > the uncertainty direction > the segmentation-first direction > the healthy-femur-comparison direction > the benchmark direction > the rare-class direction = external-test direction > the foundation-model direction > the label-noise direction (`Analysis/03_Idea_Ranking_and_Research_Plan.md` section 2).
2. Checked the literature behind the top directions:
   - Hierarchical proximal femur classification exists only as classifier cascades or boxes, without fracture masks (Tanzi 2020; Jiménez-Sánchez 2019).
   - Left-right comparison exists only for pelvic fracture detection (AASN, ECCV 2020).
   - No hip paper we could read combines fracture masks with location → grade decisions, or uses the contralateral femur for segmentation or grading.
3. New evidence from the ground-truth masks:
   - Mask height alone separates Garden I–II vs III–IV with AUC 0.81 (train) / 0.84 (test).
   - Mask area separates Evans I–II vs III–V with AUC 0.80 / 0.75.
   - Centroid height alone predicts the location of test fractures with 80% accuracy.
4. Designed two options:
   - **A, SLG-Net (Segment, Locate, Grade), recommended.**
   - **B, RefFrac** (healthy reference femur), higher risk; suggested as Paper 2.
   - Wrote the full experiment plan: the nine baselines, ablations the SLG-Net ablation chain and an oracle study, metrics, statistics, pre-specified endpoints, Kaggle compute (about 70–80 GPU-h core), and a 12-week timeline.
5. Wrote and ran `scripts/make_splits.py` on the local data. It produced `splits/folds_v1.csv`: 5 folds of 208–209 femurs, grouped by x-ray, stratified by class, with the duplicate pair merged. Class counts match the paper exactly.
6. Read the dataset's own `data.yml` and `readme.md`. Class codes are `2AB, 2CD, 3AB, 3CDE, 4`: the location digit plus grade letters, so the labels are hierarchical. `data.yml` points val to `valid/images` while the folder is `val/`. This is harmless, because we write our own YOLO data files.
7. Set up the repository: README (workflow local ↔ GitHub ↔ Kaggle), `.gitignore`, `requirements.txt`, `src/femurseg/` (class table, data finder), `kaggle/` (launcher notebook, run registry, `env_check.py`), `results/` (experiment register), and updated trackers.

**Next**
- You choose Option A, B, or A then B (Report 03 section 11).
- Run `env_check` on Kaggle (Step 0) and log it in `results/EXPERIMENTS.md`.
- Step 1: data loader, metrics module and the YOLOv8-seg baseline reproduction (identical for both options).

---

## 2026-11-26 · Step 3: Guided walkthrough and dataset-usage directions

**Done**
1. Gave a full step-by-step walkthrough of the article (7 parts) and the dataset (4 parts) in the project thread.
2. Wrote `Analysis/02_How_to_Use_the_Dataset.md`: why the dataset is worth using, what to avoid, and 9 evidence-backed directions (nine directions), cited from our EDA, the base paper and the literature review.

**Next**
- Choose the core novelty (likely among the segmentation-first direction, the hierarchical-grading direction grading, the healthy-femur-comparison direction contralateral comparison, the label-noise direction), plus supporting pieces the rare-class direction, the uncertainty direction, the benchmark direction.

---

## 2026-11-26 · Step 1 and Step 2: Base article reading and dataset EDA

**Done**
1. Read the base article (González et al. 2025) page by page and extracted every method detail, number, limitation and stated future work.
2. Inspected the local dataset folder `Femoral Fractures/` and decoded the label format.
3. Wrote and ran `EDA/eda_femoral.py` (works locally and on Kaggle). Produced `EDA/per_image_stats.csv`, `EDA/summary.json`, `EDA/figures/01..07_*.png`.
4. Wrote the combined report `Analysis/01_Base_Article_and_EDA_Report.md`.

**Key findings**
- Local data matches the paper's train (1043) and test (210) femur counts exactly; class counts match Table 1 exactly.
- The validation split (201 femurs) is **missing** (empty `val/`, also reported on IEEE DataPort).
- One pixel-identical image pair in train has two different masks (IoU 0.70): evidence of annotation variability.
- Test neck-fracture masks are 35–40% smaller than train ones (committee-reviewed test labels): a train/test annotation shift.
- 398 x-rays contain a fractured femur plus the healthy contralateral femur; no x-ray has two fractured femurs.
- Left and right femurs are not mirrored to one side.
- Labels: YOLO-seg polygons, class 0–4; masks store class+1; no-fracture femurs have no label file.

**Next**
- Confirm whether the Kaggle copy has `val/`, and read `data.yml` / `readme.md`.
- Combine with the literature-search thread, then move to gap analysis and idea selection.
