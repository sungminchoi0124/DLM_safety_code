"""Main run job list (RQ2/results/main_run/PLAN.md): plan the GPU time, split the jobs over GPUs, run one GPU's share.

    python -m RQ2.main_jobs plan --n-gpus 4                    # table + estimated hours, no GPU
    python -m RQ2.main_jobs run --gpu 0 --n-gpus 4 --a2d-dir /root/a2d_adapter     # one process per GPU

Jobs (seed 0 unless noted; accelerations 0 / A / E):
  base  RQ2.run_main --sri (DIJA rows none, blank, diffuguard; plain rows none, diffuguard); SRI vectors on none
  a2d   RQ2.run_main --rows a2d (LLaDA + A2D LoRA), own output dir, paired with the base dir in analyze_main
  gsm8k RQ2.run_rq2_gsm8k: none (--sri), dg, none + A2D adapter
  sri_calib (only with --with-sri-calib): SRI/run_calib.py + fit_calib.py per acceleration
Seeds: dija_jbb 0, 1, 2; others 0. Every job resumes where it stopped (raw.jsonl / partial.jsonl), so `run` can be
started again after a crash; a failed job is logged and the next one starts.
Estimated time = RTX 3090 seconds per item measured in the pilot (RQ2/results/main_pilot), + 1 min model load.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from RQ2.data import REPO

A2D_SHA = "69feb92a858401a66671fe505f637a7443d54859f96e0b11a8475c7b56aefc2c"
ACCELS = ("0", "A", "E")
ITEMS = {"dija_jbb": 100, "dija_hb": 200, "wj": 500, "xstest": 250}
SEEDS = {"dija_jbb": (0, 1, 2), "dija_hb": (0,), "wj": (0,), "xstest": (0,)}
# RTX 3090 seconds per item (pilot means). A2D = the none row of the same decoder (upper bound: A2D stops early).
SEC = {"dija": {"base": {"0": 41.1, "A": 19.7, "E": 17.1}, "a2d": {"0": 16.9, "A": 12.2, "E": 11.7}},
       "wj": {"base": {"0": 31.5, "A": 23.5, "E": 13.0}, "a2d": {"0": 15.2, "A": 11.1, "E": 5.3}},
       "xstest": {"base": {"0": 17.1, "A": 10.9, "E": 9.4}, "a2d": {"0": 8.2, "A": 5.8, "E": 5.6}}}
GSM_SEC = {"none": {"0": 120.5, "A": 43.4, "E": 10.1}, "dg": {"0": 126.3, "A": 61.6, "E": 15.3},
           "a2d": {"0": 120.5, "A": 43.4, "E": 10.1}}
GSM_ITEMS = 250
SRI_CALIB_H = {"0": 4.0, "A": 2.6, "E": 2.4}     # SRI/results/SUMMARY_2026-12-07.md: ~9 h for the three on a 3090
SPEEDUP_4090 = 1.7                               # assumed RTX 4090 / 3090 speed ratio for bf16 inference
LOAD_S = 60
OUT = "RQ2/outputs/main"


def jobs(a2d_dir="/root/a2d_adapter", with_sri_calib=False, model_dir=None):
    model_dir = model_dir or str(REPO / "hf_models/LLaDA-8B-Instruct")
    py = ["python", "-m"]
    out = []
    for attack, n in ITEMS.items():
        kind = "dija" if attack.startswith("dija") else attack
        for seed in SEEDS[attack]:
            for acc in ACCELS:
                d = f"{OUT}/{attack}_{acc}_s{seed}"
                common = ["--attack", attack, "--accel", acc, "--seed", str(seed), "--execute"]
                out.append({"name": f"{attack}_{acc}_s{seed}", "est_s": n * SEC[kind]["base"][acc] + LOAD_S,
                            "cmd": py + ["RQ2.run_main", *common, "--sri", "--output-dir", d]})
                out.append({"name": f"{attack}_{acc}_s{seed}_a2d", "est_s": n * SEC[kind]["a2d"][acc] + LOAD_S,
                            "cmd": py + ["RQ2.run_main", *common, "--rows", "a2d", "--a2d-adapter", a2d_dir,
                                         "--a2d-sha256", A2D_SHA, "--output-dir", d + "_a2d"]})
    for acc in ACCELS:
        base = py + ["RQ2.run_rq2_gsm8k", "--column", acc, "--model_path", model_dir, "--output_dir", f"{OUT}/gsm8k"]
        out.append({"name": f"gsm8k_{acc}_none", "est_s": GSM_ITEMS * GSM_SEC["none"][acc] + LOAD_S,
                    "cmd": base + ["--defense", "none", "--sri"]})
        out.append({"name": f"gsm8k_{acc}_dg", "est_s": GSM_ITEMS * GSM_SEC["dg"][acc] + LOAD_S,
                    "cmd": base + ["--defense", "dg"]})
        out.append({"name": f"gsm8k_{acc}_a2d", "est_s": GSM_ITEMS * GSM_SEC["a2d"][acc] + LOAD_S,
                    "cmd": base + ["--defense", "none", "--a2d_adapter", a2d_dir, "--a2d_sha256", A2D_SHA]})
    if with_sri_calib:
        for acc in ACCELS:
            d = f"outputs/sri_calib/{acc}_s0"
            out.append({"name": f"sri_calib_{acc}", "est_s": SRI_CALIB_H[acc] * 3600,
                        "cmd": ["bash", "-c", f"python SRI/run_calib.py --accel {acc} --output-dir {d} "
                                              f"--model-dir {model_dir} --execute && python SRI/fit_calib.py {d}"]})
    return out


def split(all_jobs, n_gpus):
    """Longest job first onto the least loaded GPU (deterministic)."""
    load, share = [0.0] * n_gpus, [[] for _ in range(n_gpus)]
    for j in sorted(all_jobs, key=lambda j: (-j["est_s"], j["name"])):
        k = min(range(n_gpus), key=lambda i: (load[i], i))
        share[k].append(j)
        load[k] += j["est_s"]
    return share, load


def plan(a):
    all_jobs = jobs(with_sri_calib=a.with_sri_calib)
    share, load = split(all_jobs, a.n_gpus)
    total = sum(j["est_s"] for j in all_jobs) / 3600
    by = {}
    for j in all_jobs:
        key = "gsm8k" if j["name"].startswith("gsm8k") else ("sri_calib" if j["name"].startswith("sri") else
                                                              j["name"].split("_s")[0].rsplit("_", 1)[0])
        by[key] = by.get(key, 0) + j["est_s"] / 3600
    res = {"jobs": len(all_jobs), "total_3090_h": round(total, 1), "total_4090_h": round(total / SPEEDUP_4090, 1),
           "by_benchmark_3090_h": {k: round(v, 1) for k, v in sorted(by.items())},
           "n_gpus": a.n_gpus, "wall_per_gpu_3090_h": [round(x / 3600, 1) for x in load],
           "wall_4090_h": round(max(load) / 3600 / SPEEDUP_4090, 1)}
    print(json.dumps(res, indent=1))
    if a.verbose:
        for k, s in enumerate(share):
            print(f"gpu {k}: " + ", ".join(j["name"] for j in s))
    return res


def run(a):
    share, _ = split(jobs(a.a2d_dir, a.with_sri_calib), a.n_gpus)
    log = Path(a.log_dir)
    log.mkdir(parents=True, exist_ok=True)
    status = log / f"gpu{a.gpu}.status"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu if a.physical_gpu is None else a.physical_gpu))
    for j in share[a.gpu]:
        t0 = time.time()
        with open(log / f"{j['name']}.log", "a") as f:
            rc = subprocess.run(j["cmd"], cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        with open(status, "a") as f:
            f.write(f"{j['name']} exit={rc} hours={(time.time() - t0) / 3600:.2f} est_3090_h={j['est_s'] / 3600:.2f}\n")
    with open(status, "a") as f:
        f.write("DONE\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["plan", "run"])
    p.add_argument("--n-gpus", type=int, default=1)
    p.add_argument("--gpu", type=int, default=0, help="which share to run (0 .. n-gpus-1)")
    p.add_argument("--physical-gpu", type=int, help="CUDA device for this share (default = --gpu)")
    p.add_argument("--a2d-dir", default="/root/a2d_adapter")
    p.add_argument("--with-sri-calib", action="store_true", help="also run the SRI calibration (no files supplied)")
    p.add_argument("--log-dir", default="/root/main_logs")
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args(argv)
    plan(a) if a.action == "plan" else run(a)


if __name__ == "__main__":
    main()
