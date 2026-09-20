"""Deliver a report from the locked experiment's audited results."""
from pathlib import Path
import hashlib,json,csv,shlex,statistics
from datetime import datetime

ROOT=Path(__file__).resolve().parent
result=json.loads((ROOT/'统计分析.json').read_text(encoding='utf-8'))
records=list(csv.DictReader((ROOT/'逐回合结果.csv').open(encoding='utf-8-sig')))
assert len(records)==210
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
asset_checks=[]
for row in records:
    folder=ROOT/'runs'/row['run']
    assert row['forced']=='-1'
    mode,seed,epsilon,forced=(folder/'learning_config.txt').read_text().split()
    assert forced=='-1'
    for name in ['controller.txt','platforms.txt','ubf_model.xml','route_policy.xml']:
        assert sha(folder/name)==sha(ROOT/name)
    if row['run'].startswith('test_'):
        assert mode=='0' and float(epsilon)==0
        q={a:float(v) for _,a,v in (shlex.split(line) for line in (folder/'q_before.txt').read_text().splitlines())}
        expected=max(['BALANCED','SHORT','CAUTIOUS'],key=lambda a:q.get(a,0))
        assert row['policy']==expected
    asset_checks.append(row['run'])
audits=[json.loads((ROOT/'runs'/r['run']/'audit.json').read_text()) for r in records]
assert all(a['passed'] for a in audits)
evidence=dict(verified_at=datetime.now().isoformat(),audited_runs=len(audits),
              identical_execution_assets=len(asset_checks),
              minimum_obstacle_clearance_m=min(a['minimum_segment_obstacle_clearance_m'] for a in audits),
              skipped_reassignment_feedback=sum(a['selected_reassignments_skipped_for_completed_area'] for a in audits),
              execution_rejections=sum(a['execution_rejections'] for a in audits),
              interrupted_attempts=len(list((ROOT/'interrupted_runs').glob('*/interruption.json'))))
(ROOT/'最终证据核验.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')

stages=result['stages']
metrics={x['metric']:x for x in result['paired_metrics']}
risk=metrics['risk_entries']
initial=stages['initial']
stage_labels={'initial':'初始模型','c1':'训练链 1，第 30 轮','c2':'训练链 2，第 30 轮','c3':'训练链 3，第 30 轮'}
policy_labels={'BALANCED':'均衡策略','SHORT':'最短航路策略','CAUTIOUS':'谨慎策略'}
rows=[]
for stage in ['initial','c1','c2','c3']:
    d=stages[stage]
    rows.append(f"| {stage_labels[stage]} | {policy_labels[d['policy'][0]]} | {d['runs']} | {d['risk_entries']:.3f} | {d['losses']:.3f} | {d['complete']*100:.1f}% | {d['duration_s']:.3f} |")
summary_table='\n'.join(rows)
delta_rows=[]
labels={'risk_entries':('风险区进入次数','次/回合'),'losses':('损毁数量','架/回合'),
        'duration_s':('任务耗时','s'),'complete':('完整任务完成率','比例')}
for key in ['risk_entries','losses','duration_s','complete']:
    m=metrics[key];lo,hi=m['change_ci95'];label,unit=labels[key]
    delta_rows.append(f"| {label} | {m['initial_mean']:.3f} | {m['learned_mean']:.3f} | {m['change']:+.3f} | [{lo:+.3f}, {hi:+.3f}] {unit} |")
delta_table='\n'.join(delta_rows)
qrows=[]
for chain in range(1,4):
    q={a:float(v) for _,a,v in (shlex.split(line) for line in (ROOT/'checkpoints'/f'chain{chain}_round030.txt').read_text().splitlines())}
    best=max(['BALANCED','SHORT','CAUTIOUS'],key=lambda a:q[a])
    qrows.append(f"| {chain} | {q['BALANCED']:.4f} | {q['SHORT']:.4f} | {q['CAUTIOUS']:.4f} | {policy_labels[best]} |")
qtable='\n'.join(qrows)
conditional = risk['change_ci95'][1]<0
conclusion=('独立测试支持本场景下的风险暴露改善。' if conditional else '本次独立测试尚不足以确认稳定的风险暴露改善。')
changed=result['changed_trajectory_pairs']
test=[r for r in records if r['run'].startswith('test_')]
paired_cases=[]
for seed in sorted({r['seed'] for r in test},key=int):
    group={r['run'].split('_')[1]:r for r in test if r['seed']==seed}
    for chain in ['c1','c2','c3']:
        a,b=group['initial'],group[chain]
        paired_cases.append(dict(seed=int(seed),chain=chain,
                                 risk_initial=int(a['risk_entries']),risk_learned=int(b['risk_entries']),
                                 risk_change=int(b['risk_entries'])-int(a['risk_entries']),
                                 losses_change=int(b['losses'])-int(a['losses']),
                                 duration_change_s=float(b['duration_s'])-float(a['duration_s']),
                                 trajectory_changed=a['trajectory_sha256']!=b['trajectory_sha256']))
with (ROOT/'逐种子变化.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=paired_cases[0]);w.writeheader();w.writerows(paired_cases)

report=f'''# UBF 航路策略学习实验结果

## 1. 结论

{conclusion} 三组独立训练后，平均风险区进入次数由 {risk['initial_mean']:.3f} 次/回合变为 {risk['learned_mean']:.3f} 次/回合，变化为 {risk['relative_change_percent']:.2f}%。对应的 95% 配对置信区间为每回合变化 {risk['change_ci95'][0]:+.3f} 至 {risk['change_ci95'][1]:+.3f} 次。

三组训练中有两组选择了谨慎策略，一组仍保留初始均衡策略。全部训练链均纳入统计。任务完成率保持 100%，平均损毁数量保持 0.967 架/回合，平均耗时保持 2545.116 s。改善结论限定于本场景的风险区进入次数。

## 2. 实验设计

场景包含 20 架无人机和 3 个静止目标。三个目标两两相距 50 km。无人机初始只知道搜索区域，通过传感器发现目标，并抵近目标 200 m 斜距范围。场景设置 8 个硬障碍和 3 个风险区，每次进入风险区以 10% 概率损毁。任务完成即结束仿真。

本次复用原有 C++ UBF 核心。学习对象是每次完整任务开始时的航路风险策略。学习器可选择风险代价为 0、5000 或 20000 m/次的策略，航路执行层仍在原生 AFSIM 中运行。目标真值未输入策略学习器。初始策略保留原运行的 5000 m/次风险代价。

每组训练包含 30 次完整任务，共设置 3 个独立训练随机种子序列。alpha=0.2，gamma=0，前 21 轮 epsilon=0.3，后 9 轮 epsilon=0.1。任务结束时提交奖励：

`r = -(风险区进入次数 + 5 × 损毁数量 + 任务耗时 / 5000 + 20 × 未完成目标数)`

该配置属于任务级航路策略的经验价值学习，采用 Q-learning 在 gamma=0 下的形式。每次任务内不更新策略，奖励也不用于改变避障的固定优先级。原核心将 Q 值限制在 [-20,20]。

独立测试采用预留的 30 个场景随机种子。初始模型和三个训练后模型各测试 30 次，共 120 次测试。所有模型使用对应相同的风险随机数表。测试关闭探索与参数更新。测试前后 Q 表的文件哈希保持一致。

目标坐标和地图在本实验中固定。测试随机性来自风险事件和原生仿真随机过程。本次未验证新地图或新目标分布下的泛化能力。

## 3. 独立测试结果

| 模型阶段 | 冻结测试策略 | 测试次数 | 风险进入 / 次每回合 | 损毁 / 架每回合 | 完整任务完成率 | 平均耗时 / s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{summary_table}

完整任务完成率以完成全部三个目标的回合数为分子，以全部测试回合数为分母。风险进入次数按 `RISK_ENTRY` 事件计数。损毁数量按 `DESTROYED` 事件计数。耗时取任务开始至任务结束的仿真时间。

先对同一测试种子的三个训练后模型结果求均值，再计算与初始模型的差值。以下置信区间通过 30 个测试种子的配对重采样得到，重采样 10000 次。

| 指标 | 初始均值 | 训练后跨三链均值 | 平均变化 | 变化的 95% 置信区间 |
| --- | ---: | ---: | ---: | --- |
{delta_table}

置信区间描述这三个已训练模型在保留测试种子上的变化。三个训练链重复使用同一批测试种子，独立测试条件数为 30。不得将训练后的 90 次运行表述为 90 个独立场景。

## 4. 学习确实影响决策的证据

90 次训练均保留了任务结束后的奖励与 Q 值更新记录。逐次复算结果满足原核心更新公式。第 30 轮的参数如下。

| 训练链 | 均衡策略 Q | 最短航路策略 Q | 谨慎策略 Q | 关闭探索后的选择 |
| --- | ---: | ---: | ---: | --- |
{qtable}

初始三个 Q 值均为 0，同值时选择原有均衡策略。冻结测试的实际选择与对应 Q 表最大值一致。90 个训练后与初始模型的配对中，{changed} 个配对的实际轨迹文件发生变化。其余配对保留原样，全部计入统计。

初始模型使用原实验随机种子 20260916 复跑。轨迹等五份日志均与原始 UBF 运行逐字节一致，核验明细见初始模型兼容性验证.json。初始模型保留了原运行行为。两份 C++ 核心源文件也与原运行版本一致。

## 5. 典型航路选择过程

测试种子 800004 下，UAV_18 在 720.149 s 调整中继位置。均衡策略选择了长 18740.551 m 的航路，规划阶段预计进入风险区 1 次。谨慎策略选择了长 27477.859 m 的绕行航路，规划阶段预计进入风险区 0 次。

实际日志中，初始模型的 UAV_18 分别在 761.149 s 和 1394.149 s 进入 R1。训练链 2 的冻结模型没有这两次进入事件。该回合全队风险进入次数由 8 次降至 6 次，两次运行均损毁 2 架无人机，均在 2699.149 s 完成全部三个目标。

这里的航路长度是所选航路的几何长度，实际风险进入次数由飞行轨迹触发。两者分别记录，不以规划预测代替执行结果。

![同一测试回合的 AFSIM 原生截图](D:/UBF/experiments/ubf_learning_20260917/学习效果_AFSIM态势.png)

图中为 1100 s 的 AFSIM Mystic 原始截图。只进行了相同范围裁剪与拼接。该例为按测试顺序发现的首个轨迹变化案例，用于解释决策机制，整体结论采用全部测试数据。为生成回放文件进行了两次复跑，两份复跑的轨迹、事件和航路日志均与对应正式测试逐字节一致，复跑不重复计入统计。

## 6. 核验记录与结论范围

本次完成 90 次训练和 120 次正式测试。所有回合均核对了风险事件与 10% 损毁判定的对应关系，完成抵近的空间距离也由轨迹坐标独立重算。核对了目标发现前的信息不可见性，并检查了障碍物与相邻轨迹线段的净距。

运行过程中发生 {evidence['interrupted_attempts']} 次外部中断，未完成记录保存在 `interrupted_runs`，同一随机种子已重跑。中断记录未作为完整回合计入均值，也未作为任务失败计数。

原有场景适配器还存在一个日志细节：区域目标已完成时，损毁事件仍可能生成任务重分配候选，随后执行层跳过重分配。本次共核对到 {evidence['skipped_reassignment_feedback']} 条此类无执行反馈记录，均有区域任务已完成的证据。它们不属于本次航路策略学习的决策或终局奖励。执行反馈中拒绝次数为 {evidence['execution_rejections']}，原始记录均保留。

本实验支持的能力范围为完整任务反馈驱动的航路风险策略学习。场景内其他行为仍按原有条件触发。本次没有据此声称搜索分工或中继部署位置本身已经通过学习优化。

## 7. 交付文件

| 文件 | 内容 |
| --- | --- |
| 实验方案.md | 训练前固定的设计、种子与结论规则 |
| 逐回合结果.csv | 210 次完整运行的原始汇总 |
| 逐种子变化.csv | 每个测试种子和训练链的变化 |
| 测试汇总.csv | 分训练链的均值与波动 |
| 学习参数演变.csv | 第 0、5、10、20、30 轮参数与策略 |
| 统计分析.json | 配对统计及置信区间 |
| 最终证据核验.json | 参数、日志与场景一致性核验 |
| 学习效果_AFSIM态势.png / .pdf | 原生截图拼接 |
| runs | 逐回合原始日志与审计记录 |
| checkpoints | 各训练阶段的 Q 表 |

## 8. 可用于论文的实验分析

本实验在既定搜索与抵近场景中检验 UBF 模型的任务级航路策略学习效果。三组模型分别经历 30 轮训练，随后在预留的 30 个随机种子下冻结参数进行测试。训练后的平均风险区进入次数由 {risk['initial_mean']:.3f} 次/回合变为 {risk['learned_mean']:.3f} 次/回合，降低 {-risk['relative_change_percent']:.2f}%。平均差值的 95% 配对置信区间为 [{risk['change_ci95'][0]:.3f}, {risk['change_ci95'][1]:.3f}] 次/回合。该区间反映本次三个冻结模型在测试种子上的差异。参数日志记录了任务反馈对航路策略价值的更新。两组模型转向谨慎策略，一组保持初始策略。轨迹记录确认了部分回合的风险绕行变化。{conclusion} 任务完成率保持 100%，平均损毁数量保持 0.967 架/回合，平均任务耗时保持 2545.116 s。本次未观察到这些指标的改善，结论限于固定地图下的风险暴露控制。
'''
(ROOT/'学习效果实验报告.md').write_text(report,encoding='utf-8')
print(json.dumps({'report':'学习效果实验报告.md','risk_reduction_percent':-risk['relative_change_percent'],
                  'risk_improvement_ci_excludes_zero':conditional,'audit':evidence},ensure_ascii=False,indent=2))
