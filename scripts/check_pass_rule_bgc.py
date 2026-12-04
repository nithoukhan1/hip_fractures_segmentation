"""Pass-rule check of the Boundary-Guided Consensus Network runs (Analysis/13 sections 13.4 and 14).

Paired percentile bootstrap over whole x-rays (2,000 resamples, seed 2026) of the difference in mean Dice and mean
IoU on fractured femurs (a fracture the run does not call counts 0; each run's own out-of-fold threshold), out of
fold and on the test ensemble, for both new runs against the two ConvNeXt U-Net runs and against each other.
Reads only filed run folders.

    python scripts/check_pass_rule_bgc.py   # writes results/analysis/N2_bgc_vs_mask_baselines/pass_rule_bootstrap.json
"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import run_stats as RS
from femurseg import stats as S

def load(run, scope):
    d = REPO / "results" / run
    met = json.loads((d / "metrics.json").read_text()); tau = met["thresholds"]["oof_youden"]
    rows = RS.read_cases(d / RS.SCOPES[scope])
    dec = RS.decisions(rows, tau)
    iou = np.array([(RS._num(r["iou_top"]) if p > 0 else 0.0) if t > 0 else np.nan
                    for r, t, p in zip(rows, dec["y"], dec["pred"])])
    dec["iou"] = iou
    return dec

GROUP = {(r.split, r.file): r.group for r in RS.load_records(str(REPO / "splits" / "folds_v1.csv"))}
def groups_of(files, scope):
    split = "test" if scope.startswith("test") else "train"
    return np.array([GROUP[(split, f)] for f in files])

out = {}
for scope in ("oof", "test_ensemble"):
    for a in ("N2_bgc_full", "N2_bgc_train"):
        da = load(a, scope)
        order = np.argsort(da["file"])
        for b in ("S10_m0_convnext_unet", "A1_m0_deletion", "N2_bgc_train"):
            if a == b: continue
            db = load(b, scope)
            ob = np.argsort(db["file"])
            assert (da["file"][order] == db["file"][ob]).all()
            y = da["y"][order]; fx = y > 0
            g = groups_of(da["file"][order], scope)[fx]
            for m in ("dice", "iou"):
                xa, xb = da[m][order][fx], db[m][ob][fx]
                r = S.bootstrap_diff(lambda yy, v: float(np.mean(v)), y[fx], xa, xb, n_boot=2000, groups=g, seed=2026)
                r["a"], r["b"] = float(xa.mean()), float(xb.mean())
                out[f"{scope}|{a}|{b}|{m}"] = r
                print(f"{scope:14s} {a:13s} vs {b:22s} {m:4s} A {xa.mean():.4f} B {xb.mean():.4f} diff {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] p {r['p']:.4f}")
dst = REPO / "results" / "analysis" / "N2_bgc_vs_mask_baselines" / "pass_rule_bootstrap.json"
dst.write_text(json.dumps(out, indent=1))
print("written:", dst)
