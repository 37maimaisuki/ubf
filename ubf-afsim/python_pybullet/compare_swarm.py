"""Audit saved paired evaluations and draw standalone figures from measured data."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from swarm import OPTIONS, dump, sha, write_csv

METHODS = ("rules", "frozen")
LABELS = {"rules": "规则方法", "frozen": "UBF + Q-learning"}
COLORS = {"rules": "#547a96", "frozen": "#bd7950"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_rows(path):
    with open(path, newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def bootstrap(values, seed=314159):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (5000, len(values)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


def save(fig, output, name):
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output/f"{name}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def audit(root):
    cfg = load(root/"config.json")
    current_q = {f.name: sha(f) for f in (root/"q_tables").glob("*.tsv")}
    assert current_q == load(root/"frozen_q_sha256.json"), "Frozen tables changed"
    assert len(current_q) == cfg["agents"] == 20
    training = csv_rows(root/"training.csv")
    train_seeds = {int(r["seed"]) for r in training}
    evaluation = csv_rows(root/"evaluation.csv")
    eval_seeds = sorted({int(r["seed"]) for r in evaluation})
    assert not train_seeds.intersection(eval_seeds)
    assert len(eval_seeds) == cfg["evaluation_pairs"]
    changed = 0
    entries, nonzero = 0, 0
    for f in (root/"q_tables").glob("*.tsv"):
        values = [float(line.rsplit(" ", 1)[-1]) for line in f.read_text().splitlines()]
        entries += len(values)
        nonzero += sum(abs(v) > 1e-12 for v in values)
    results = {method: [] for method in METHODS}
    used = Counter()
    for seed in eval_seeds:
        pair = [root/"evaluation"/f"{method}_{seed:05d}" for method in METHODS]
        assert sha(pair[0]/"scenario.json") == sha(pair[1]/"scenario.json"), "Unpaired scenarios"
        signatures = [[(r["time_s"], r["agent"], r["behavior"], r["goal_x_m"], r["goal_y_m"])
                       for r in csv_rows(directory/"actions.csv")] for directory in pair]
        changed += signatures[0] != signatures[1]
        for method, directory in zip(METHODS, pair):
            metrics = load(directory/"metrics.json")
            scenario = load(directory/"scenario.json")
            events = load(directory/"events.json")
            rows = csv_rows(directory/"trajectory.csv")
            assert {int(r["agent"]) for r in rows} == set(range(20))
            assert {int(r["group"]) for r in rows} == set(range(4))
            counts = Counter(r["time_s"] for r in rows)
            assert set(counts.values()) == {20}, "Incomplete swarm trajectory frame"
            detections = [event for event in events if event["type"] == "beacon_confirmed"]
            assert len(detections) == metrics["found_count"] == len({event["target"] for event in detections})
            for event in detections:
                target = np.array(scenario["targets"][event["target"]])
                distance = np.linalg.norm(np.array(event["position_m"])[:2]-target[:2])
                assert abs(distance-event["horizontal_range_m"]) < 1e-6
                assert distance <= cfg["sensor_footprint_m"]+1e-6
            if metrics["search_success"]:
                assert metrics["search_time_s"] == max(e["time_s"] for e in detections)
            with gzip.open(directory/"core_trace.jsonl.gz", "rt", encoding="utf-8") as stream:
                traces = [json.loads(line) for line in stream]
            if method == "frozen":
                assert not any(":UPDATE:" in d["trace"] or "EXPLORE=" in d["trace"] for d in traces)
                assert any(":Q=" in d["trace"] for d in traces)
                used.update(metrics["action_counts"])
            else:
                assert not any(":Q=" in d["trace"] for d in traces)
            results[method].append(metrics)
    assert nonzero > 0
    assert changed > 0, "Q values persisted but evaluated actions did not change; diagnose before claiming learning effects"
    audit_result = dict(status="PASS", training_episodes=len(training), held_out_paired_seeds=len(eval_seeds),
                        agents=20, groups=4, q_tables=len(current_q), q_entries=entries, nonzero_q_entries=nonzero,
                        pairs_with_different_action_logs=changed, frozen_action_counts=dict(used),
                        checks=["identical paired scenarios", "disjoint training/evaluation seeds", "all 20 agents in each frame",
                                "detections inside sensor footprint", "frozen Q hashes unchanged", "no evaluation updates or exploration",
                                "real action differences"])
    dump(root/"verification.json", audit_result)
    return cfg, training, eval_seeds, results, audit_result


def main(root):
    cfg, training, seeds, results, audit_result = audit(root)
    figures = root/"figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
                         "legend.frameon": False})
    font_manager.findfont("Microsoft YaHei", fallback_to_default=False)
    summary = dict(n_paired_scenarios=len(seeds), training_episodes=len(training), training_replicates=1,
                   bootstrap="5000 resamples of held-out scenario pairs; 95% percentile interval",
                   methods={}, paired_differences={}, representative_seed=cfg["representative_seed"])
    for method in METHODS:
        items = results[method]
        summary["methods"][method] = dict(search_successes=sum(r["search_success"] for r in items),
                                         mission_successes=sum(r["mission_success"] for r in items),
                                         mean_search_time_s=float(np.mean([r["search_time_s"] for r in items])),
                                         mean_mission_time_s=float(np.mean([r["mission_time_s"] for r in items])),
                                         mean_search_distance_m=float(np.mean([r["search_distance_m"] for r in items])),
                                         contact_steps=sum(r["contact_steps"] for r in items))
    paired_success = np.array([a["search_success"] and b["search_success"] for a, b in zip(results["rules"], results["frozen"])])
    for key in ("search_time_s", "search_distance_m", "mission_time_s"):
        mask = paired_success if key != "mission_time_s" else np.array([a["mission_success"] and b["mission_success"] for a, b in zip(results["rules"], results["frozen"])])
        left = np.array([r[key] for r in results["rules"]])[mask]
        right = np.array([r[key] for r in results["frozen"]])[mask]
        summary["paired_differences"][key] = dict(n=int(mask.sum()), mean_q_minus_rules=float(np.mean(right-left)) if len(left) else None,
                                                 ci95_q_minus_rules=bootstrap(right-left) if len(left) else None,
                                                 reduction_pct=100*float((left.mean()-right.mean())/left.mean()) if len(left) else None)
    dump(root/"comparison_summary.json", summary)

    # Contract: standalone paired-comparison plot; points are scenarios, never time samples.
    fig, ax = plt.subplots(figsize=(5.8, 4.0), layout="constrained")
    for a, b in zip(results["rules"], results["frozen"]):
        ax.plot([0, 1], [a["search_time_s"], b["search_time_s"]], color="0.78", lw=0.7, zorder=1)
    for x, method in enumerate(METHODS):
        values = np.array([r["search_time_s"] for r in results[method]])
        lo, hi = bootstrap(values)
        ax.scatter(np.full(len(values), x), values, s=25, color=COLORS[method], alpha=0.75, zorder=2)
        ax.errorbar(x+0.11, values.mean(), yerr=[[values.mean()-lo], [hi-values.mean()]], color=COLORS[method],
                    marker="D", ms=6, capsize=5, lw=2, zorder=3)
    ax.set(xticks=[0, 1], xticklabels=[LABELS[m] for m in METHODS], ylabel="找到全部 3 个信标的时间（s）",
           title=f"20 架无人机 · {len(seeds)} 组独立配对场景", xlim=(-0.3, 1.4))
    ax.text(0.02, 0.02, "细线连接同一场景；菱形为均值及 95% bootstrap 区间\n未找到全部信标的场景按搜索时限记录", transform=ax.transAxes, fontsize=7.5, va="bottom")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin-0.25*(ymax-ymin), ymax)
    save(fig, figures, "search_time_comparison")

    # Scenario-level bootstrap curves; constant extension after discovery preserves cumulative counts.
    fig, ax = plt.subplots(figsize=(6.1, 3.8), layout="constrained")
    horizon = max(r["search_time_s"] for method in METHODS for r in results[method])
    timeline = np.arange(0, horizon+0.5, 0.5)
    curve_data = []
    for method in METHODS:
        matrix = []
        for seed in seeds:
            events = load(root/"evaluation"/f"{method}_{seed:05d}"/"events.json")
            discovery_times = [e["time_s"] for e in events if e["type"] == "beacon_confirmed"]
            matrix.append([sum(t >= detection for detection in discovery_times) for t in timeline])
        matrix = np.array(matrix)
        rng = np.random.default_rng(2718)
        resampled = matrix[rng.integers(0, len(seeds), (5000, len(seeds)))].mean(axis=1)
        low, high = np.percentile(resampled, [2.5, 97.5], axis=0)
        mean = matrix.mean(axis=0)
        ax.step(timeline, mean, where="post", color=COLORS[method], label=LABELS[method], lw=2)
        ax.fill_between(timeline, low, high, step="post", color=COLORS[method], alpha=0.12)
        curve_data.extend(dict(method=method, time_s=t, mean_found=m, ci95_low=l, ci95_high=h) for t, m, l, h in zip(timeline, mean, low, high))
    ax.set(xlabel="仿真时间（s）", ylabel="累计发现信标数（均值）", yticks=[0, 1, 2, 3], ylim=(-0.05, 3.1), title="搜索任务进度")
    ax.legend(loc="lower right")
    save(fig, figures, "discovery_progress")
    write_csv(figures/"discovery_progress_source.csv", curve_data)

    group_colors = ["#547a96", "#719b80", "#b89a60", "#937c9d"]
    seed = cfg["representative_seed"]
    for method in METHODS:
        directory = root/"evaluation"/f"{method}_{seed:05d}"
        rows = csv_rows(directory/"trajectory.csv")
        scene = load(directory/"scenario.json")
        metrics = load(directory/"metrics.json")
        events = load(directory/"events.json")
        fig, ax = plt.subplots(figsize=(6.5, 4.4), layout="constrained")
        for i in range(20):
            track = [r for r in rows if int(r["agent"]) == i and float(r["time_s"]) <= metrics["search_time_s"]]
            ax.plot([float(r["x_m"]) for r in track], [float(r["y_m"]) for r in track], color=group_colors[i//5], lw=0.9,
                    label=f"第 {i//5+1} 组" if i%5 == 0 else None)
        for x in (200, 400, 600):
            ax.axvline(x, ls="--", lw=0.7, color="0.8")
        for target, event in enumerate(sorted([e for e in events if e["type"] == "beacon_confirmed"], key=lambda e: e["target"])):
            x, y, _ = scene["targets"][event["target"]]
            ax.scatter(x, y, s=100, marker="*", color="#bd7950", edgecolor="white", zorder=5)
            ax.annotate(f"信标 {event['target']+1}\n{event['time_s']:g} s", (x, y), xytext=(-7 if x > 700 else 6, 7),
                        ha="right" if x > 700 else "left", textcoords="offset points", fontsize=8)
            px, py = event["position_m"][:2]
            ax.add_patch(plt.Circle((px, py), cfg["sensor_footprint_m"], fill=False, color="0.5", ls=":", lw=0.7))
        homes = np.array(scene["homes"])
        ax.scatter(homes[:, 0], homes[:, 1], s=12, marker="o", color="0.3", zorder=3)
        ax.set(xlim=(0, 800), ylim=(-20, 520), aspect="equal", xlabel="东向位置（m）", ylabel="北向位置（m）",
               title=f"{LABELS[method]}：20 机分组搜索轨迹")
        ax.legend(loc="upper center", ncol=4, fontsize=8)
        save(fig, figures, f"trajectory_{method}")

    fig, ax = plt.subplots(figsize=(6.1, 3.5), layout="constrained")
    returns = np.array([float(r["mean_agent_return"]) for r in training])
    ax.plot(np.arange(1, len(returns)+1), returns, color=COLORS["frozen"], alpha=0.35, lw=1, label="单回合平均个体回报")
    window = min(10, len(returns))
    ax.plot(np.arange(window, len(returns)+1), np.convolve(returns, np.ones(window)/window, mode="valid"), color=COLORS["frozen"], lw=2, label=f"{window} 回合移动均值")
    ax.set(xlabel="训练回合", ylabel="平均个体回报", title="训练记录（不同信标布局，单次训练过程）")
    ax.legend(fontsize=8)
    save(fig, figures, "training_return")

    rule, learned = (summary["methods"][m] for m in METHODS)
    difference = summary["paired_differences"]["search_time_s"]
    content = f"""# 20 架无人机分组搜索：规则与 UBF+Q-learning 实测对比

本实验采用 PyBullet 3.2.7。20 架无人机分为 4 组，每组 5 架，搜索 3 个静止搜救信标。评估任务要求全部信标被确认，并且全部无人机返回出发点附近。

## 实测结果

| 指标 | 规则方法 | UBF+Q-learning |
|---|---:|---:|
| 找齐三个信标 | {rule['search_successes']}/{len(seeds)} | {learned['search_successes']}/{len(seeds)} |
| 找齐并全员返航 | {rule['mission_successes']}/{len(seeds)} | {learned['mission_successes']}/{len(seeds)} |
| 平均搜索耗时（s） | {rule['mean_search_time_s']:.3f} | {learned['mean_search_time_s']:.3f} |
| 平均完整任务耗时（s） | {rule['mean_mission_time_s']:.3f} | {learned['mean_mission_time_s']:.3f} |
| 搜索阶段平均总航程（m） | {rule['mean_search_distance_m']:.3f} | {learned['mean_search_distance_m']:.3f} |
| 接触事件所在物理步数 | {rule['contact_steps']} | {learned['contact_steps']} |

在共同搜索成功的 {difference['n']} 对场景中，学习方法减去规则方法的平均搜索耗时为 {difference['mean_q_minus_rules']:.3f} 秒，95% 配对 bootstrap 区间为 {difference['ci95_q_minus_rules']} 秒。相对规则方法的耗时减少比例为 {difference['reduction_pct']:.2f}%。负比例表示耗时增加。该结果不应改写成预设的性能提升。

## 对照设计

两种方法复用同一个当前 C++ UBF 核心和同一份搜索任务 XML。规则方法关闭学习，按固定优先次序执行分区扫掠。学习方法在三个同优先级的可行飞行建议中选择。底层运动控制器相同。本对照主要检验学习选择的影响，无法单独估计 UBF 框架本身的贡献。

| 候选行为 | 作用 |
|---|---|
| FOLLOW_ROUTE | 固定航带扫掠 |
| SEARCH_NEAREST | 前往最近未覆盖区域 |
| SEARCH_GAIN | 前往预测新增覆盖较多的区域 |

原始 XML 保持不变。任务专用 XML 在原配置上增加两个搜索行为，并把 FOLLOW_ROUTE 的激活条件改为搜索阶段标志。原动作参数范围和资源仲裁继续生效。RETURN_HOME 对新增搜索行为具有抢占关系。原模型中的其余任务行为不属于本次覆盖范围。

训练使用种子 0 至 {cfg['train_episodes']-1}，共 {len(training)} 个完整蜂群搜索回合。每个回合均由 PyBullet 推进全部 20 个飞行体。训练在找齐信标或搜索超时后终止，通过空候选状态完成终止奖励更新。评估使用种子 10000 至 {10000+len(seeds)-1}，共 {len(seeds)} 组配对场景。评估阶段冻结 Q 表，探索率为 0。每组配对的初始条件与目标位置文件哈希一致。轨迹图固定选取首个评估种子 {seed}，未按效果挑选。

## 任务与模型参数

| 项目 | 设定 |
|---|---|
| 搜索区 | 800 × 500 m，四个等宽分区 |
| 编组 | 显式分区，每组 5 架，组内共享已覆盖网格和目的地预留 |
| 信标布局 | 随机选取三个不同分区，每个分区一个信标；位置不提供给决策器 |
| 初始位置 | 每架对应航带的南端，初始速度为零 |
| 高度 | 组内 40、43、46、49、52 m 分层 |
| 速度指令上限 | 20 m/s |
| 几何体与质量 | 0.6 m 半径球形刚体，1 kg |
| 动力学 | 外力驱动，重力补偿，9.80665 m/s² 加速度上限，0.6 s 速度响应 |
| 物理步长 | 1/30 s |
| 搜索传感器 | 每 0.5 s 采样，28 m 水平足迹，发现事件要求 PyBullet 射线视线可达 |
| 覆盖指标 | 20 m 网格中心被传感足迹覆盖的比例 |
| 决策间隔 | 2 s；阶段变化时立即更新 |
| 搜索 / 返航时限 | 各 80 s |
| 返回判定 | 每架距出发点不超过 3 m，且速度小于 1 m/s |

分组和高度分层为两种方法共有的显式配置。它们不构成自发编组或学习到的协同能力证据。传感器持续工作；UBF 在本任务中负责飞行行为选择。信息共享采用本地理想通信，没有网络时延与丢包模型。

## 学习定义

每架无人机保存自己的 Q 表。状态记录已覆盖比例的三级划分，以及两个候选相对扫掠的预期新增覆盖标志。全局已确认信标数也进入状态。状态不包含未发现信标的位置。动作索引使用三个搜索模板 ID。候选目标由已观察覆盖图和同组目的地预留产生。

相邻决策间的奖励为：0.15 × 新覆盖网格信用 − 0.01 × 实际航程（m）− 0.05 × 搜索时间（s）+ 4 × 本机新确认信标数 + 2 × 找齐全部信标事件。同一新网格由多架同时观察时，信用均分。初始覆盖不记为动作奖励。

复用现有更新式 Q ← Q + 0.2[r + 0.9 max Q′ − Q]。现有核心把 Q 限制在 [−20, 20]。候选分数仍为基础优先级加行为推荐值加 0.25Q。训练探索率为 0.2。没有基线动作标签或参考轨迹奖励。

共保存 {audit_result['q_tables']} 份 Q 表，包含 {audit_result['nonzero_q_entries']} 个非零条目。{audit_result['pairs_with_different_action_logs']}/{len(seeds)} 对评估具有不同动作日志。全部评估完成后，Q 表哈希保持不变。更新 Q 表、改变动作、改善任务指标是不同证据，应分别判断。

## 图表与证据边界

图表给出搜索耗时和发现进度。两种方法分别提供代表性轨迹。轨迹图包含最终发现时刻，虚线圆表示各次发现时的传感足迹。每个统计点对应一个场景。置信区间使用 5000 次场景级 bootstrap。任务耗时的改变量使用配对重采样。搜索超时按时限计入耗时图，任务成功率单独报告。航程改变量仅在共同成功场景上计算。

本次只有一个训练过程，尚未重复独立训练种子。评估区间描述该冻结策略在随机布局上的变化，不涵盖训练不确定性。飞行体为简化球形刚体，未使用旋翼或气动模型。场景无额外遮挡障碍物。结果支持这个明确任务的运行与方法对比，不能直接推广到实机或复杂环境。

所有原始 CSV、事件记录和压缩核心日志位于 training 与 evaluation 子目录。config.json 保存参数，source 目录保存运行代码，source_sha256.json 和 frozen_q_sha256.json 保存校验信息。verification.json 为自动核验结果。
"""
    (root/"实验报告.md").write_text(content, encoding="utf-8")
    dump(figures/"figure_contract.json", dict(backend="Python/matplotlib", archetype="standalone quantitative plots",
                                             conclusion="Measured differences without a prespecified winner", sample_unit="held-out scenario",
                                             n=len(seeds), uncertainty="paired scenario bootstrap", formats=["PNG", "SVG", "PDF"],
                                             representative_seed=seed, trajectory_scope="search phase only; return verified in raw records"))
    shutil.copy2(Path(__file__), root/"source"/Path(__file__).name)
    dump(root/"postprocessing_sha256.json", {Path(__file__).name: sha(__file__)})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
