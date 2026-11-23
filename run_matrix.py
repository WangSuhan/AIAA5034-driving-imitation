"""Run independent training seeds on separate GPUs, then merge measured results."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pandas as pd
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--out", default="runs/baseline")
    parser.add_argument("--expert", default="runs/ppo_expert/expert.zip")
    parser.add_argument("--gpus", nargs="+", default=["0", "1", "2"])
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    configs = root / "worker_configs"
    configs.mkdir(exist_ok=True)
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    for seed in cfg["seeds"]:
        selected = dict(cfg, seeds=[seed])
        (configs / f"seed_{seed}.yaml").write_text(yaml.safe_dump(selected))

    def run_gpu(index):
        gpu = args.gpus[index]
        for seed in cfg["seeds"][index::len(args.gpus)]:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2",
                       SDL_VIDEODRIVER="dummy", MPLCONFIGDIR=str(Path('.runtime/matplotlib').resolve()),
                       HF_HOME=str(Path('.runtime/huggingface').resolve()))
            cmd = [sys.executable, "experiment.py", "--config", str(configs / f"seed_{seed}.yaml"),
                   "--out", str(root / f"seed_{seed}"), "--expert", args.expert, "--device", "cuda"]
            if args.resume:
                cmd.append("--resume")
            print(f"START seed={seed} GPU={gpu}", flush=True)
            with (logs / f"seed_{seed}.log").open("a" if args.resume else "w") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"DONE seed={seed} GPU={gpu}", flush=True)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(run_gpu, range(len(args.gpus))))

    frames, manifests = [], {}
    first = root / f"seed_{cfg['seeds'][0]}"
    for seed in cfg["seeds"]:
        worker = root / f"seed_{seed}"
        manifest = json.loads((worker / "manifest.json").read_text())
        manifests[str(seed)] = manifest
        results = pd.read_csv(worker / "results.csv")
        frames.append(results if worker == first else results[results.algorithm != "expert"])
        for algo in ("bc", "dagger", "gail"):
            for budget in cfg["budgets"]:
                name = f"{algo}_n{budget}_seed{seed}"
                link = root / name
                if not link.exists():
                    link.symlink_to(worker / name, target_is_directory=True)
    for name in ("expert", "demonstrations"):
        link = root / name
        if not link.exists():
            link.symlink_to(first / name, target_is_directory=True)
    assert len({m["expert_sha256"] for m in manifests.values()}) == 1
    pd.concat(frames, ignore_index=True).to_csv(root / "results.csv", index=False)
    (root / "config.yaml").write_text(yaml.safe_dump(cfg))
    (root / "manifest.json").write_text(json.dumps(dict(
        config=cfg, physical_gpus=args.gpus, workers=manifests,
        source="ppo_expert_baseline", expert=args.expert), indent=2))
    subprocess.run([sys.executable, "plot_results.py", "--run", str(root)], check=True)


if __name__ == "__main__":
    main()
