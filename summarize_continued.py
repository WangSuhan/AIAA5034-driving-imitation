"""Compare fixed-budget GAIL continuation to the original baseline, without selecting test-best checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="runs/baseline")
    p.add_argument("--run", default="runs/gail_continued")
    args = p.parse_args()
    torch.set_num_threads(2)
    source, root = Path(args.source), Path(args.run)
    results = pd.read_csv(root / "results.csv")
    old = pd.read_csv(source / "results.csv")
    # The independent expert-distribution audit is identical for old and continued policies.
    with np.load(source / "offline_validation.npz") as data:
        obs, acts = data["obs"].copy(), data["acts"].copy()
    original_audit = pd.read_csv(source / "policy_audit.csv")
    audit = original_audit[original_audit.algorithm != "gail"].to_dict("records")
    stages = []
    final_gail = results[results.algorithm == "gail"]
    runtime_notes = json.loads((root / "runtime_notes.json").read_text()) if (root / "runtime_notes.json").exists() else {}
    for (budget, seed), _ in final_gail.groupby(["budget", "seed"]):
        folder = root / f"gail_n{budget}_seed{seed}"
        if folder.name in runtime_notes:
            stats_path = folder / "training_stats.json"
            stats = json.loads(stats_path.read_text())
            stats["last_continuation_session_seconds"] = stats.get("last_continuation_session_seconds", stats.get("continuation_seconds"))
            stats["continuation_seconds"] = None
            stats["training_seconds"] = None
            stats["wall_clock_note"] = runtime_notes[folder.name]["reason"]
            stats_path.write_text(json.dumps(stats, indent=2))
        policy = PPO.load(folder / "policy.zip", device="cpu").policy
        action = policy.predict(obs, deterministic=True)[0]
        audit.append(dict(algorithm="gail", budget=int(budget), seed=int(seed),
                          offline_action_rmse=float(np.sqrt(np.mean((action - acts) ** 2)))))
        original = old[(old.algorithm == "gail") & (old.budget == budget) & (old.seed == seed)]
        stages.append(dict(budget=int(budget), seed=int(seed), steps=32768,
                           success=float(original.success.mean()),
                           off_center_success=float(original[original.condition == "off_center"].success.mean())))
        for record in json.loads((folder / "learning_curve.json").read_text()):
            stages.append(dict(budget=int(budget), seed=int(seed), **record))
    pd.DataFrame(audit).to_csv(root / "policy_audit.csv", index=False)
    for name in ("offline_validation.npz", "offline_validation.json"):
        if not (root / name).exists():
            (root / name).symlink_to((source / name).resolve())
    stages = pd.DataFrame(stages)
    stages.to_csv(root / "learning_checkpoints.csv", index=False)
    budgets = sorted(final_gail.budget.unique())
    fig, axes = plt.subplots(1, len(budgets), figsize=(5.3 * len(budgets), 4.6), squeeze=False)
    for ax, budget in zip(axes.flat, budgets):
        group = stages[stages.budget == budget]
        for seed, data in group.groupby("seed"):
            data = data.sort_values("steps")
            ax.plot(data.steps / 1000, data.off_center_success, marker="o", alpha=.55, lw=1.5, label=f"Seed {seed}")
        means = group.groupby("steps").off_center_success.mean()
        ax.plot(means.index / 1000, means, color="black", marker="o", lw=2.6, label="Seed mean")
        ax.axvline(32.768, color="gray", linestyle="--", alpha=.7)
        ax.set(title=f"{budget} initial PPO demonstrations", xlabel="Total generator steps (thousands)",
               ylabel="Off-center route success", ylim=(-.05, 1.05))
        ax.grid(alpha=.2)
        ax.legend()
    fig.suptitle("GAIL continuation: all measured checkpoints; fixed-budget final evaluation")
    fig.tight_layout()
    (root / "plots").mkdir(exist_ok=True)
    fig.savefig(root / "plots" / "gail_learning_curves.png", dpi=170)
    plt.close(fig)
    subprocess.run([sys.executable, "plot_results.py", "--run", str(root)], check=True)
    target = int(stages.steps.max())
    report = ["# GAIL 续训结果", "", f"已将 2 / 4 / 8 条示范 × 3 个训练种子的 9 个 GAIL 模型从 32768 步续训至 {target} 步。",
              "原始 BC、DAgger 与 PPO 专家保持原模型，旧基线位于 `../baseline/`，没有覆盖。", "",
              "|初始示范条数|原 GAIL 正常成功率|续训后正常成功率|原 GAIL 偏心成功率|续训后偏心成功率|续训后偏心恢复率|",
              "|---|---:|---:|---:|---:|---:|"]
    for budget in budgets:
        previous = old[(old.algorithm == "gail") & (old.budget == budget)]
        current = final_gail[final_gail.budget == budget]
        pc, po = previous[previous.condition == "centered"], previous[previous.condition == "off_center"]
        cc, co = current[current.condition == "centered"], current[current.condition == "off_center"]
        report.append(f"|{budget}|{pc.success.mean():.1%}|{cc.success.mean():.1%}|{po.success.mean():.1%}|"
                      f"{co.success.mean():.1%}|{co.recovery_success.mean():.1%}|")
    report.extend(["", "训练轨迹可能非单调；上表使用固定训练预算的最终检查点，没有选择最终测试集上表现最好的阶段。"
                   "每阶段检查点和逐回合结果均保留，可从曲线查看波动。", "",
                   "初始示范、环境、固定时域、PPO 配置与判别器结构均延续原基线。"
                   "恢复了生成器权重及 PPO 优化器、判别器权重及归一化统计。原始基线没有保存判别器优化器和生成器重放缓存，"
                   "所以第一次续训重建了这两项，属于权重与可用优化器状态的续训；新检查点包含这些状态和随机数状态。"
                   "继续使用判别器奖励，未切换到专家的设计奖励，也没有加入 BC 预训练。", "",
                   "共享 GPU 争用时，尚未完成的模型在阶段检查点后改用 CPU 逐步推理、CUDA 梯度更新。"
                   "网络、损失和超参数不变；CPU/CUDA 使用不同 Torch 随机数流，训练轨迹不承诺逐位相同。"
                   "已经完成的检查点没有重训；各模型启动记录见 sessions.jsonl 和 continuation.json。", "",
                   "![阶段学习曲线](plots/gail_learning_curves.png)", "",
                   "[完整三算法对比与分布偏移](report.md)", "",
                   "[五段成功/失败视频](../videos/ppo_bc_dagger_y_junction.mp4)", "",
                   "DAgger 视频中的失败是额外压力测试，不属于原始基线失败；具体条件见 ../videos/README.md。"])
    (root / "continuation_summary.md").write_text("\n".join(report))
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["final_code_sha256"] = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
                                     for name in ("continue_gail.py", "hybrid_gail.py", "summarize_continued.py", "video_cases.py", "render_video.py")}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("\n".join(report[:12]))


if __name__ == "__main__":
    main()
