"""Label-limit check (Analysis/14 section 1): who decides a femur's Dice, the femur or the network?

Reads only filed per-femur files. Part 1: out-of-fold outline Dice of every fractured femur from every 5-fold run that
draws masks, split into femur, network and residual shares (two-way decomposition). Part 2: reference and predicted
outline sizes by class, training (out of fold) against test. Part 3: the same split on FracAtlas, and each model's
specificity and sensitivity there.

    python scripts/label_limit_check.py > results/analysis/label_limit/report.txt
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import csv, json, sys, numpy as np
from pathlib import Path
R=Path("results")
runs=[d.name for d in sorted(R.iterdir()) if (d/"per_case_oof.csv").exists() and (d/"metrics.json").exists()
      and not d.name.startswith(("N_","A6_dev","R4_dev","R00","S00","A_dev","R_dev"))]
def load(run, fn="per_case_oof.csv"):
    rows=list(csv.DictReader(open(R/run/fn)))
    return {r["file"]:r for r in rows}
data={}
for r in runs:
    d=load(r)
    any_mask=any(v["dice_top"] not in ("",None) for v in d.values() if int(v["cls6_true"])>0)
    if any_mask: data[r]=d
runs=list(data); print("== Part 1: out of fold, %d mask runs:"%len(runs), ", ".join(runs))
files=sorted(f for f,v in data["S10_m0_convnext_unet"].items() if int(v["cls6_true"])>0)
cls=np.array([int(data["S10_m0_convnext_unet"][f]["cls6_true"]) for f in files])
def dt(run):
    return np.array([float(data[run][f]["dice_top"]) if data[run][f]["dice_top"] else np.nan for f in files])
D=np.vstack([dt(r) for r in runs])   # runs x femurs; outline quality where an outline was drawn
ok=~np.isnan(D).any(0); print("femurs with an outline from every run:", ok.sum(), "of", len(files))
X=D[:,ok]
# two-way decomposition (femur, run)
gm=X.mean(); fe=X.mean(0)-gm; re=X.mean(1)-gm
resid=X-gm-fe[None,:]-re[:,None]
tot=((X-gm)**2).sum()
print("variance share: femur %.3f  run %.3f  residual %.3f"%(((fe**2).sum()*X.shape[0])/tot, ((re**2).sum()*X.shape[1])/tot, (resid**2).sum()/tot))
# correlations
i10=runs.index("S10_m0_convnext_unet"); ia1=runs.index("A1_m0_deletion")
c=lambda a,b: np.corrcoef(X[a],X[b])[0,1]
print("corr ConvNeXt U-Net vs its identical retrain: %.3f"%c(i10,ia1))
for r in ["S09_segformer_b2","S07_unet_r34","S01_yolov8s_seg_1024","N2_bgc_full","N1_segzoom","A6_slgnet","R4_refrac"]:
    if r in runs: print("corr ConvNeXt U-Net vs %-24s %.3f"%(r,c(i10,runs.index(r))))
# oracle and mean
print("mean over runs of mean Dice(outlined): %.3f; per-femur best run: %.3f; per-femur median run: %.3f"%(X.mean(), X.max(0).mean(), np.median(X,0).mean()))
# femurs where ALL runs are below .6 / above .85
m=X.mean(0)
print("femurs with mean Dice over all runs <.6: %d (%.1f%%), >=.85: %d"%((m<.6).sum(),100*(m<.6).mean(),(m>=.85).sum()))
# by class, femur-mean dice and its spread over runs
for k,n in {1:"Garden I-II",2:"Garden III-IV",3:"Evans I-II",4:"Evans III-V",5:"Subtroch"}.items():
    s=cls[ok]==k; print("%-14s n %3d  mean %.3f  sd across femurs %.3f  mean sd across runs %.3f"%(n,s.sum(),X[:,s].mean(),m[s].std(),X[:,s].std(0).mean()))
# relative to area
a_gt=np.array([float(data["S10_m0_convnext_unet"][f]["area_gt"]) for f in files])[ok]
print("corr femur-mean Dice vs log reference area: %.3f"%np.corrcoef(m,np.log(a_gt))[0,1])

print()
print("== Part 2: reference and predicted outline size by class (pixels of 1024 x 1536)")
tr=list(csv.DictReader(open(R/"S10_m0_convnext_unet"/"per_case_oof.csv"))); te=list(csv.DictReader(open(R/"S10_m0_convnext_unet"/"per_case_test_ensemble.csv")))
for k,n in {1:"Garden I-II",2:"Garden III-IV",3:"Evans I-II",4:"Evans III-V",5:"Subtroch"}.items():
    a=np.array([float(r["area_gt"]) for r in tr if int(r["cls6_true"])==k]); b=np.array([float(r["area_gt"]) for r in te if int(r["cls6_true"])==k])
    pb=np.array([float(r["area_top"]) for r in te if int(r["cls6_true"])==k and r["area_top"]])
    print("%-14s reference train %.1fk test %.1fk (test/train %.2f); ConvNeXt U-Net predicted on test %.1fk"%(n,np.median(a)/1e3,np.median(b)/1e3,np.median(b)/np.median(a),np.median(pb)/1e3))
print()
print("== Part 3: FracAtlas (results/N_fracatlas_zero_shot)")
F=R/"N_fracatlas_zero_shot"
fr=["S01_yolov8s_seg_1024","S03_yolo11s_seg_1024","S07_unet_r34","S08_deeplabv3p_r34","S09_segformer_b2","S10_m0_convnext_unet","A6_slgnet"]
H={r:{x["hip"]:x for x in csv.DictReader(open(F/r/"per_hip.csv"))} for r in fr}
fx=sorted(h for h,x in H["S10_m0_convnext_unet"].items() if x["y"]=="1")
Y=np.array([[float(H[r][h]["dice_top"]) for h in fx] for r in fr])
gm=Y.mean(); fe=Y.mean(0)-gm; re2=Y.mean(1)-gm; rs=Y-gm-fe[None]-re2[:,None]; tt=((Y-gm)**2).sum()
print("variance share: femur %.3f  run %.3f  residual %.3f (%d fractured hips)"%((fe**2).sum()*Y.shape[0]/tt,(re2**2).sum()*Y.shape[1]/tt,(rs**2).sum()/tt,len(fx)))
for r in fr:
    a=[float(H[r][h]["area_pred"])/float(H[r][h]["area_gt"]) for h in fx if H[r][h]["area_pred"] not in ("","0","0.0")]
    print("  %-22s outline Dice %.3f, predicted/reference area %.2f"%(r,Y[fr.index(r)].mean(),np.median(a)))
for r in fr+["S04_densenet121","S05_efficientnet_b4","S06_convnext_tiny"]:
    rows=list(csv.DictReader(open(F/r/"per_hip.csv"))); y=np.array([int(x["y"]) for x in rows]); c=np.array([int(x["called"]) for x in rows])
    print("  %-22s specificity %.3f (%d healthy)  sensitivity %.3f (%d fractured)"%(r,(c[y==0]==0).mean(),(y==0).sum(),(c[y==1]==1).mean(),(y==1).sum()))
