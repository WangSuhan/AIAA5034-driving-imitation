"""Make seed-level summaries and diagnostic figures from measured rollouts."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"bc": "#377eb8", "dagger": "#4daf4a", "gail": "#e41a1c"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    root = Path(args.run)
    plots = root / "plots"
    plots.mkdir(exist_ok=True)
    df = pd.read_csv(root / "results.csv")
    measured = df[df.algorithm != "expert"]
    metrics = ["success", "failed", "wrong_branch", "reached_branch", "lateral_mae",
               "route_completion", "recovery_success", "recovery_seconds", "state_ood_fraction",
               "lateral_wasserstein_m", "speed_mps"]
    per_seed = measured.groupby(["algorithm", "budget", "seed", "condition"])[metrics].mean().reset_index()
    per_seed.to_csv(root / "per_seed.csv", index=False)
    summary = per_seed.groupby(["algorithm", "budget", "condition"])[metrics].agg(["mean", "std", "count"])
    summary.columns = ["_".join(x) for x in summary.columns]
    summary.reset_index().to_csv(root / "summary.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    panels = [("centered", "success", "Route success (centered)"),
              ("off_center", "success", "Route success (off-center)"),
              ("off_center", "recovery_success", "Recovery within deadline"),
              ("off_center", "lateral_mae", "Lateral MAE (m)"),
              ("off_center", "state_ood_fraction", "State OOD fraction"),
              ("off_center", "route_completion", "Mean route completion")]
    for ax, (condition, metric, title) in zip(axes.flat, panels):
        for algo, color in COLORS.items():
            group = per_seed[(per_seed.algorithm == algo) & (per_seed.condition == condition)]
            if group.empty:
                continue
            grouped = group.groupby("budget")[metric]
            mean, sd, count = grouped.mean(), grouped.std().fillna(0), grouped.count()
            # 95% normal-approximation CI across independent training seeds.
            ci = 1.96 * sd / np.sqrt(count)
            error = (np.vstack([np.minimum(ci, mean), np.minimum(ci, 1 - mean)])
                     if metric != "lateral_mae" else ci)
            ax.errorbar(mean.index, mean, yerr=error, label=algo.upper(), color=color, marker="o", capsize=3)
        ax.set(title=title, xlabel="Initial expert trajectories")
        if metric != "lateral_mae":
            ax.set_ylim(-.05, 1.05)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle("MetaDrive Y junction: PPO-expert baseline (95% seed CIs)")
    fig.tight_layout()
    fig.savefig(plots / "comparison.png", dpi=170)
    plt.close(fig)
    budgets = sorted(measured.budget.unique())
    seed = int(measured.seed.min())
    map_seed = int(measured.map_seed.min())
    fig, axes = plt.subplots(2, len(budgets), figsize=(5 * len(budgets), 7), squeeze=False)
    for col, budget in enumerate(budgets):
        for algo, color in COLORS.items():
            path = root / f"{algo}_n{budget}_seed{seed}" / "traces.csv"
            if not path.exists():
                continue
            trace = pd.read_csv(path)
            example = trace[(trace.map_seed == map_seed) & (trace.branch == 1) & (trace.offset > 0) & trace.active]
            if len(example):
                axes[0, col].plot(example.step * .1, example.lateral_m, color=color, label=algo.upper())
                fail = example[example.failed]
                if len(fail):
                    axes[0, col].axvline(float(fail.step.min()) * .1, color=color, linestyle=":", alpha=.5)
            live = trace[trace.active & (trace.offset == 0)]
            axes[1, col].hist(live.lateral_m, bins=np.linspace(-1.8, 1.8, 46), density=True,
                              histtype="step", color=color, label=algo.upper())
        expert_lat = []
        for i in range(budget):
            with np.load(root / "demonstrations" / f"episode_{i:03d}.npz") as data:
                expert_lat.extend(data["lateral_m"][data["active"]])
        axes[1, col].hist(expert_lat, bins=np.linspace(-1.8, 1.8, 46), density=True,
                          histtype="step", color="black", linestyle="--", label="Expert train")
        axes[0, col].axhspan(-.25, .25, color="gray", alpha=.12)
        axes[0, col].set(title=f"{budget} demos; map {map_seed}; branch 1; positive offset",
                         xlabel="Time (s)", ylabel="Signed lateral error (m)")
        axes[1, col].set(title=f"{budget} demos: centered-rollout state distributions",
                         xlabel="Signed lateral error (m)", ylabel="Density")
        axes[0, col].legend()
        axes[1, col].legend()
    fig.tight_layout()
    fig.savefig(plots / "shift_and_recovery.png", dpi=170)
    plt.close(fig)
    geometry = json.loads((root / "expert" / "map_geometry.json").read_text())
    expert_trace = pd.read_csv(root / "expert" / "traces.csv")
    fig, axes = plt.subplots(1, len(budgets), figsize=(5 * len(budgets), 6), squeeze=False)
    for ax, budget in zip(axes.flat, budgets):
        for path in geometry:
            xy = np.array(path)
            ax.plot(xy[:, 0], xy[:, 1], color=".85", lw=13, zorder=0)
            ax.plot(xy[:, 0], xy[:, 1], color="white", linestyle="--", lw=.8)
        expert = expert_trace[(expert_trace.map_seed == map_seed) &
                              (expert_trace.branch == 1) & (expert_trace.offset > 0) & expert_trace.active]
        ax.plot(expert.x, expert.y, color="black", linestyle="--", label="Expert target")
        for algo, color in COLORS.items():
            path = root / f"{algo}_n{budget}_seed{seed}" / "traces.csv"
            if not path.exists():
                continue
            trace = pd.read_csv(path)
            selected = trace[(trace.map_seed == map_seed) & (trace.branch == 1) &
                             (trace.offset > 0) & trace.active]
            ax.plot(selected.x, selected.y, color=color, lw=1.8, label=algo.upper())
            if len(selected):
                ax.scatter(selected.x.iloc[-1], selected.y.iloc[-1], color=color, marker="x")
        ax.set(title=f"{budget} initial demonstrations", xlabel="World x (m)", ylabel="World y (m)")
        ax.set_aspect("equal")
        ax.legend()
    fig.suptitle(f"Measured Y-junction trajectories: seed {seed}, map {map_seed}, branch 1, positive offset")
    fig.tight_layout()
    fig.savefig(plots / "y_trajectories.png", dpi=170)
    plt.close(fig)
    report = ["# Y 路口 PPO 专家基线结果", "", "初始示范和 DAgger 在线标注均来自同一个通过验证的 PPO 专家。",
              "", f"PPO 专家在最终测试地图的路线成功率：{df[df.algorithm == 'expert'].success.mean():.1%}。",
              "", "误差条按训练种子计算，95% 正态近似区间；比例指标与 [0,1] 相交。少量种子时仅作探索性参考。",
              "DAgger 额外查询专家，不能解释成相同总标注预算。", "",
              "|算法|初始示范条数|正常路线成功率|偏心路线成功率|偏心恢复率|偏心横向 MAE (m)|",
              "|---|---:|---:|---:|---:|---:|"]
    for (algo, budget), group in per_seed.groupby(["algorithm", "budget"]):
        centered, off = group[group.condition == "centered"], group[group.condition == "off_center"]
        report.append(f"|{algo.upper()}|{budget}|{centered.success.mean():.1%}|{off.success.mean():.1%}|"
                      f"{off.recovery_success.mean():.1%}|{off.lateral_mae.mean():.3f}|")
    lowest = min(budgets)
    bc_center = per_seed[(per_seed.algorithm == "bc") & (per_seed.budget == lowest) &
                         (per_seed.condition == "centered")]
    bc_off = per_seed[(per_seed.algorithm == "bc") & (per_seed.budget == lowest) &
                      (per_seed.condition == "off_center")]
    dagger_off = per_seed[(per_seed.algorithm == "dagger") & (per_seed.budget == lowest) &
                          (per_seed.condition == "off_center")]
    if len(bc_off) and len(dagger_off):
        report.extend(["", f"最低预算 {lowest} 条示范时，BC 正常起步成功率 {bc_center.success.mean():.1%}，"
                       f"偏心起步成功率 {bc_off.success.mean():.1%}；DAgger 偏心起步成功率 "
                       f"{dagger_off.success.mean():.1%}。这组对照显示，正常驾驶状态上的表现与偏离示范分布后的恢复能力存在差别。"
                       "DAgger 使用额外在线专家标注，因此不能把差异解释为相同总标注预算下的优势。"])
    gail = per_seed[per_seed.algorithm == "gail"]
    if len(gail) and gail.success.max() == 0:
        import yaml
        cfg = yaml.safe_load((root / "config.yaml").read_text())
        report.extend(["", f"本次 GAIL 每组只训练 {cfg['gail_steps']} 步，所有测试均未成功。"
                       "该结果说明当前训练配置尚未学会任务，不能用于推断 GAIL 充分训练后的能力上限，"
                       "也不能把失败单独归因于示范量。"])
    report.extend(["", "|算法|初始示范条数|初始有效专家标签数|额外专家查询数（种子均值）|",
                   "|---|---:|---:|---:|"])
    for (algo, budget), group in measured.groupby(["algorithm", "budget"]):
        statistics = [json.loads((root / f"{algo}_n{budget}_seed{int(s)}" / "training_stats.json").read_text())
                      for s in group.seed.unique()]
        report.append(f"|{algo.upper()}|{budget}|{statistics[0]['initial_label_count']}|"
                      f"{np.mean([s['additional_expert_queries'] for s in statistics]):.0f}|")
    report.extend(["", "恢复：连续指定步数满足横向误差 <0.25 m、航向误差 <0.05 rad、速度 >2.5 m/s，"
                   "且在配置截止步之前完成。恢复时间只对已恢复回合求均值，需结合恢复率阅读。",
                   "", "成功：到达目标分支终点且未失败；仅保持静止不会成功。",
                   "", "分布偏移：比较实际行驶状态与当前示范子集的横向误差 Wasserstein 距离；"
                   "OOD 使用横向位置/航向/速度最近邻，尺度为 0.25 m / 0.10 rad / 2 m/s，"
                   "距离大于 1 记为 OOD。吸收填充不计入状态分布与横向 MAE。",
                   "", "短程训练结果不保证 GAIL 收敛，也不预设算法排名。完整训练预算见 configs/full.yaml。",
                   "", "![算法对比](plots/comparison.png)",
                   "", "![Y 路口实际轨迹](plots/y_trajectories.png)",
                   "", "![分布偏移与恢复](plots/shift_and_recovery.png)"])
    if (root / "policy_audit.csv").exists():
        audit = pd.read_csv(root / "policy_audit.csv")
        report.extend(["", "## 独立专家状态上的离线动作误差", "",
                       "使用 600–604 地图上的 PPO 专家正常驾驶轨迹，与训练和最终测试地图分开。"
                       "转向取值 [-1,1]。离线动作误差和闭环恢复表现需同时阅读；离线预测好不保证偏心状态下稳定驾驶。", "",
                       "|算法|初始示范条数|离线转向 RMSE（种子均值）|", "|---|---:|---:|"])
        for (algo, budget), group in audit.groupby(["algorithm", "budget"]):
            report.append(f"|{algo.upper()}|{budget}|{group.offline_action_rmse.mean():.4f}|")
    (root / "report.md").write_text("\n".join(report))
    print(f"Saved plots and report to {root}")


if __name__ == "__main__":
    main()
