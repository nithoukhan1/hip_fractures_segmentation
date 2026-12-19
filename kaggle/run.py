#!/usr/bin/env python3
"""Start one named run on Kaggle. The runs are listed in kaggle/runs.json.

The launcher notebook clones the repository and calls, for example:
    python kaggle/run.py env_check
Each run writes into /kaggle/working/results/<run-name>/ and gets a run_meta.json with the git commit,
command, start time, runtime and exit code, so every result can be traced back to its code.

Parallel groups: a runs.json entry with "parallel": [run, run] starts those runs at the same time, one per GPU of
the session (GPU 0, 1, ...), for example two fold-0 development runs on Kaggle's two T4s. Their results go into
/kaggle/working/results/<group>/<run>/ (so the launcher's zip of the group holds all of them) and their weights into
/kaggle/working/work/<run>/; scripts/register_run.py files each run of the group separately. The runs of a group
must accept --gpus, --workers and --work (scripts/train_net.py does).

Data check: a run of a script that reads the dataset (scripts/train_*.py, scripts/build_*.py) first checks that its
data root (--data-root, default /kaggle/input) holds train/images and test/images. If not, for example because the dataset is not attached to the notebook, it
stops within seconds, before any package install, with a message that says how to attach the dataset, and its
run_meta.json records the error (exit code 2).

FracAtlas after training (Step 50): a runs.json entry with "fracatlas": true also tests the trained run on the
FracAtlas hips once training has finished with exit code 0 (scripts/eval_fracatlas.py on the run's own 5 fold models
in work/<run>/ and its own out-of-fold threshold; results in results/<run>/fracatlas/). It needs the FracAtlas crops
(cases.csv, images/, masks/) attached as an input: like the dataset, they are checked first, and without them the run
stops within seconds. The FracAtlas step never changes the run's exit code; run_meta.json records its own
(fracatlas_exit_code).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = "/kaggle/input"  # the default --data-root of the scripts that read the dataset
DATA_SCRIPTS = ("scripts/train_", "scripts/build_")  # those scripts (training runs, Paper B's reference bank)
NO_DATA_EXIT = 2
FRACATLAS_ROOT = "/kaggle/input"  # where the FracAtlas crops are looked for (runs.json "fracatlas_root" for tests)
FRACATLAS_HELP = ("Fix: in the Kaggle notebook editor, open the right panel -> Input -> Add Input and add the dataset "
                  "with the FracAtlas crops (the PC folder FracAtlas_kaggle/crops: cases.csv, images/, masks/). Then "
                  "click Save Version -> Save & Run All (Commit) again.")
ATTACH_HELP = ("Fix: in the Kaggle notebook editor, open the right panel -> Input -> Add Input, search for "
               "'utopianstar/dataset' and add it. Then click Save Version -> Save & Run All (Commit) again.")


def data_problem(spec: dict, extra: str) -> str:
    """'' if a run that reads the dataset finds it, otherwise why not (other scripts are not checked)."""
    if not str(spec.get("script", "")).startswith(DATA_SCRIPTS):
        return ""
    args, root = [*spec.get("args", []), *shlex.split(extra)], DEFAULT_DATA_ROOT
    for i, a in enumerate(args):
        if a == "--data-root" and i + 1 < len(args):
            root = args[i + 1]
        elif a.startswith("--data-root="):
            root = a.split("=", 1)[1]
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    from femurseg.paths import find_data_root

    try:
        find_data_root(root)
    except FileNotFoundError as e:
        return str(e)
    return ""


def find_fracatlas_crops(spec: dict) -> Path | None:
    """The folder holding cases.csv with images/ and masks/ beside it (as scripts/eval_fracatlas.py looks for it)."""
    root = Path(spec.get("fracatlas_root", FRACATLAS_ROOT))
    if not root.is_dir():
        return None
    for p in sorted(root.rglob("cases.csv")):
        if (p.parent / "images").is_dir() and (p.parent / "masks").is_dir():
            return p.parent
    return None


def fracatlas_problem(spec: dict) -> str:
    """'' if the run needs no FracAtlas test or its crops are attached, otherwise why not."""
    if not spec.get("fracatlas") or find_fracatlas_crops(spec) is not None:
        return ""
    return (f"no FracAtlas crops (cases.csv with images/ and masks/) under {spec.get('fracatlas_root', FRACATLAS_ROOT)}"
            "; this run tests the trained model on FracAtlas after training.")


def option(args: list[str], name: str) -> str | None:
    """The value of --name in an argument list (the last one wins), or None."""
    val = None
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            val = args[i + 1]
        elif a.startswith(name + "="):
            val = a.split("=", 1)[1]
    return val


def fracatlas_after(run: str, spec: dict, out: Path, extra: str) -> tuple[int, float]:
    """Test the run's 5 trained fold models on FracAtlas (zero-shot, its own threshold); returns (exit code, minutes)."""
    args = [*spec.get("args", []), *shlex.split(extra)]
    work = Path(option(args, "--work") or out.parent.parent / "work" / run)  # train_net.py's default work folder
    gpu = (option(args, "--gpus") or "0").split(",")[0]
    crops = find_fracatlas_crops(spec)
    cmd = [sys.executable, str(REPO / "scripts" / "eval_fracatlas.py"), run, "--results", str(out.parent),
           "--weights", str(work), "--crops", str(crops), "--out", str(out / "fracatlas"), "--gpus", gpu]
    print(f"\nFracAtlas test of '{run}': {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    return rc, round((time.time() - t0) / 60, 2)


HF_HELP = """MedSigLIP (google/medsiglip-448) is gated on Hugging Face. Once, by you:
  1. On huggingface.co, signed in, open google/medsiglip-448 and accept the Health AI Developer Foundations terms.
  2. Settings > Access Tokens > create a token with "Read" access.
  3. In the Kaggle notebook: Add-ons > Secrets > Add secret, label HF_TOKEN, value = the token; tick it for this
     notebook. Then save a new version again."""


def hf_token_problem(spec: dict) -> str:
    """Runs with "hf_token": true (Step 71, MedSigLIP) need the Kaggle secret HF_TOKEN of an account that has accepted
    the model's terms. Sets os.environ["HF_TOKEN"] for the training script; '' when everything is in place."""
    if not spec.get("hf_token"):
        return ""
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as e:  # not on Kaggle, or the secret is not attached to the notebook
            return f"no Hugging Face token: the Kaggle secret HF_TOKEN is not available ({type(e).__name__})"
    if not token:
        return "no Hugging Face token: the Kaggle secret HF_TOKEN is empty"
    os.environ["HF_TOKEN"] = token
    repo = spec.get("hf_repo", "google/medsiglip-448")
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo, "config.json", token=token)
    except Exception as e:
        return f"no Hugging Face access to {repo} with this token ({type(e).__name__}: {str(e)[:200]})"
    return ""


def no_data_banner(problem: str, help_text: str = ATTACH_HELP) -> str:
    line = "=" * 100
    return "\n".join([line, "NO DATASET FOUND: nothing was trained.", problem, help_text, line])


def run_group(name: str, spec: dict, runs: dict, results: Path, extra: str, runs_file: Path) -> int:
    """Start the runs of a parallel group, one per GPU, and wait for all of them."""
    subs = list(spec["parallel"])
    unknown = [s for s in subs if s not in runs or runs[s].get("parallel")]
    if unknown:
        sys.exit(f"group '{name}': {unknown} are not single runs in runs.json")
    out = results / name
    out.mkdir(parents=True, exist_ok=True)
    problem = next((p for p in (data_problem(runs[s], extra) or fracatlas_problem(runs[s]) for s in subs) if p), "")
    if problem:  # the same data for every run of the group: stop before installing or starting anything
        meta = {"run": name, "step": spec.get("step"), "parallel": subs, "exit_codes": {s: NO_DATA_EXIT for s in subs},
                "git_commit": git_commit(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "runtime_minutes": 0.0, "group_of_runs": True, "error": f"no dataset found: {problem}"}
        (out / "group_meta.json").write_text(json.dumps(meta, indent=2))
        print(no_data_banner(problem, FRACATLAS_HELP if problem.startswith("no FracAtlas") else ATTACH_HELP), flush=True)
        return NO_DATA_EXIT
    pip = sorted({p for s in subs for p in runs[s].get("pip", [])})
    if pip:  # once for the whole group, so the runs do not install at the same time
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pip], check=True)
    nodeps = sorted({p for s in subs for p in runs[s].get("pip_nodeps", [])})
    if nodeps:  # packages whose pinned requirements would replace Kaggle's own torch or timm (Step 69: mambavision)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *nodeps], check=True)
    gpus = [str(g) for g in spec.get("gpus", range(len(subs)))]
    workers = max(1, (os.cpu_count() or 2) // len(subs))
    t0 = time.time()
    procs = []
    for sub, gpu in zip(subs, gpus):
        work = results.parent / "work" / sub
        sub_extra = f"--gpus {gpu} --workers {workers} --work {shlex.quote(str(work))} {extra}".strip()
        cmd = [sys.executable, str(Path(__file__).resolve()), sub, "--results", str(out), "--group", name,
               "--no-pip", "--runs", str(runs_file), "--extra", sub_extra]
        print(f"[{name}] starting {sub} on GPU {gpu}", flush=True)
        procs.append((sub, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))

    def stream(sub: str, proc: subprocess.Popen) -> None:
        (out / sub).mkdir(parents=True, exist_ok=True)
        with open(out / sub / "controller_log.txt", "w") as fh:  # filed with the run
            for line in proc.stdout:
                fh.write(line)
                print(f"[{sub}] {line}", end="", flush=True)

    threads = [threading.Thread(target=stream, args=(s, p)) for s, p in procs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    codes = {s: p.wait() for s, p in procs}
    meta = {"run": name, "step": spec.get("step"), "parallel": subs, "gpus": gpus[:len(subs)], "exit_codes": codes,
            "git_commit": git_commit(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
            "runtime_minutes": round((time.time() - t0) / 60, 2), "group_of_runs": True}
    (out / "group_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\ngroup '{name}' finished in {meta['runtime_minutes']} min; exit codes {codes}; outputs in {out}")
    return max(codes.values()) if codes else 1


def git_commit() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a run name from kaggle/runs.json")
    ap.add_argument("--extra", default="", help="extra arguments passed to the run's script")
    ap.add_argument("--results", default="/kaggle/working/results")
    ap.add_argument("--group", default="", help=argparse.SUPPRESS)        # set when started by a parallel group
    ap.add_argument("--no-pip", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--runs", default=str(REPO / "kaggle" / "runs.json"), help=argparse.SUPPRESS)  # tests only
    args = ap.parse_args()
    runs = json.loads(Path(args.runs).read_text())
    if args.run not in runs:
        sys.exit(f"unknown run '{args.run}'. Available: {', '.join(runs)}")
    spec = runs[args.run]
    if spec.get("parallel"):
        sys.exit(run_group(args.run, spec, runs, Path(args.results), args.extra, Path(args.runs).resolve()))
    out = Path(args.results) / args.run
    out.mkdir(parents=True, exist_ok=True)
    problem = data_problem(spec, args.extra) or fracatlas_problem(spec)
    hf_problem = "" if problem else hf_token_problem(spec)
    if problem or hf_problem:
        meta = {"run": args.run, "step": spec.get("step"), "git_commit": git_commit(),
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runtime_minutes": 0.0,
                "exit_code": NO_DATA_EXIT, "error": f"no dataset found: {problem}" if problem else hf_problem}
        if args.group:
            meta["group"] = args.group
        (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
        if hf_problem:
            line = "=" * 100
            print("\n".join([line, "NO MODEL ACCESS: nothing was trained.", hf_problem, HF_HELP, line]), flush=True)
        else:
            print(no_data_banner(problem, FRACATLAS_HELP if problem.startswith("no FracAtlas") else ATTACH_HELP),
                  flush=True)
        sys.exit(NO_DATA_EXIT)
    if spec.get("hf_token"):
        print(f"Hugging Face access ok: {spec.get('hf_repo', 'google/medsiglip-448')}", flush=True)

    if spec.get("pip") and not args.no_pip:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *spec["pip"]], check=True)
    if spec.get("pip_nodeps") and not args.no_pip:  # installed without their pinned requirements (Step 69)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *spec["pip_nodeps"]], check=True)

    cmd = [sys.executable, str(REPO / spec["script"]), *spec.get("args", []), "--out", str(out), *shlex.split(args.extra)]
    meta = {"run": args.run, "step": spec.get("step"), "git_commit": git_commit(), "command": " ".join(cmd),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if args.group:
        meta["group"] = args.group
    print(json.dumps(meta, indent=2), flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    meta.update(runtime_minutes=round((time.time() - t0) / 60, 2), exit_code=rc)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    if spec.get("fracatlas"):
        if rc == 0:
            frc, fmin = fracatlas_after(args.run, spec, out, args.extra)
            meta.update(fracatlas_exit_code=frc, fracatlas_minutes=fmin)
        else:
            meta.update(fracatlas_exit_code=None, fracatlas_note="not run: training did not finish with exit code 0")
        (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nrun '{args.run}' finished with exit code {rc} in {meta['runtime_minutes']} min; outputs in {out}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
