"""GPU training worker for the controlled BC / GMM / Flow study."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import yaml
from flow_study.data import load_episodes, windows
from flow_study.models import fit_policy, ActionPolicy
from flow_study.evaluation import evaluate, density_audit


def job_name(task, regime, kind, chunk, budget, seed):
    return f"{task}_{regime}_{kind}_k{chunk}_n{budget}_seed{seed}"


def run_job(root, cfg, task, regime, kind, chunk, budget, seed, pilot=False):
    name = job_name(task, regime, kind, chunk, budget, seed)
    folder = root / (cfg.get("pilot_tag", "pilot") if pilot else "models") / name
    folder.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes(root, task, budget, regime)
    x, y = windows(episodes, chunk, decision_repeat=cfg["decision_repeat"] if task == "free" else 1)
    fingerprint = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
    meta_path = folder / "metadata.json"
    if (folder / "policy.pt").exists() and meta_path.exists():
        policy, _ = ActionPolicy.load_checkpoint(folder / "policy.pt")
        metadata = json.loads(meta_path.read_text())
        assert metadata["training_data_sha256"] == fingerprint
    else:
        print(f"TRAIN {name} windows={len(x)}", flush=True)
        policy, metadata = fit_policy(kind, x, y, seed, cfg["free_updates"] if task == "free" else cfg["goal_updates"],
                                      folder, width=cfg["width"], nfe=cfg["nfe"], device="cuda")
        metadata.update(id=name, task=task, regime=regime, budget=budget,
                        expert_trajectories=budget, valid_expert_labels=sum(len(e["acts"]) for e in episodes),
                        decision_repeat=cfg["decision_repeat"] if task == "free" else 1,
                        distinct_action_windows=sum(len(e["acts"]) - chunk + 1 for e in episodes),
                        training_data_sha256=fingerprint, padding_excluded=True, pilot=pilot,
                        sampling="conditional_mean" if kind == "gaussian" else "persistent_noise_and_component_quantile")
        meta_path.write_text(json.dumps(metadata, indent=2))
    reference = np.concatenate([e["obs"] for e in episodes]) if task == "goal" else None
    if not (folder / "evaluation.csv").exists():
        df = evaluate(policy, cfg, folder, task, seed, reference,
                      maps=cfg["validation_maps"] if pilot else None,
                      repeats=4 if pilot and task == "free" else None, stress=not pilot)
        print(f"EVAL {name} success={df.success.mean():.3f}", flush=True)
    if task == "free" and not (folder / "action_density.json").exists():
        d = density_audit(policy, root, folder, map_seed=cfg["validation_maps"][0] if pilot else cfg["test_maps"][0],
                          split="validation" if pilot else "test")
        print(f"DENSITY {name} between_modes={d['between_modes_fraction']:.3f}", flush=True)
    if not pilot and task == "free" and budget == max(cfg["budgets"]) and chunk == 10 and kind in ("gmm", "flow"):
        fresh = folder / "fresh_noise"
        if not (fresh / "evaluation.csv").exists():
            df = evaluate(policy, cfg, fresh, task, seed, fresh=True)
            print(f"FRESH_NOISE {name} success={df.success.mean():.3f}", flush=True)
    print(f"DONE {name}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/flow_study")
    p.add_argument("--config", default="flow_study/config.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--extra", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    assert torch.cuda.is_available(), "GPU access required for training"
    cfg, root = yaml.safe_load(Path(args.config).read_text()), Path(args.root)
    lock_root = root / 'logs'
    lock_root.mkdir(exist_ok=True, parents=True)
    with (lock_root / f'supervised_seed{args.seed}_pilot{args.pilot}_extra{args.extra}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_matrix(args, cfg, root)


def run_matrix(args, cfg, root):
    if args.pilot:
        for kind in ("gaussian", "gmm", "flow"):
            run_job(root, cfg, "free", "clean", kind, 10, 8, args.seed, pilot=True)
        for kind in ("gaussian", "flow"):
            run_job(root, cfg, "goal", "clean", kind, 1, 2, args.seed, pilot=True)
        return
    if args.extra:
        for kind in ("gaussian", "gmm", "flow"):
            run_job(root, cfg, "free", "clean", kind, 10, cfg["additional_multimodal_budget"], args.seed)
        return
    for budget in cfg["budgets"]:
        for chunk in cfg["chunks"]:
            for kind in ("gaussian", "gmm", "flow"):
                run_job(root, cfg, "free", "clean", kind, chunk, budget, args.seed)
        for regime in ("clean", "mixed"):
            for chunk in cfg["chunks"]:
                for kind in ("gaussian", "flow"):
                    run_job(root, cfg, "goal", regime, kind, chunk, budget, args.seed)


if __name__ == "__main__":
    main()
