from pathlib import Path
from shutil import copy2

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.shared import Pt
from docx.text.paragraph import Paragraph


BASE = Path(r"D:\Users\ubf\uav_swarm_project\outputs\paper_revision")
ORIGINAL = max(
    [p for p in BASE.glob("*.docx") if not p.name.endswith("_reviewer_revised.docx")],
    key=lambda p: p.stat().st_size,
)
OUT = BASE / f"{ORIGINAL.stem}_reviewer_revised.docx"


def set_text(paragraph, text, align=None, size=10.5):
    paragraph.text = text
    if align is not None:
        paragraph.alignment = align
    for run in paragraph.runs:
        run.font.size = Pt(size)


def set_formula(paragraph, text):
    set_text(paragraph, text, WD_ALIGN_PARAGRAPH.CENTER, 10.5)
    for run in paragraph.runs:
        run.font.name = "Times New Roman"


def insert_paragraph_after(paragraph, text="", style=None, align=None):
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    p = Paragraph(new_p, paragraph._parent)
    if style:
        p.style = style
    set_text(p, text, align)
    return p


def insert_table_after(doc, paragraph, rows):
    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    try:
        table.style = "Table Grid"
    except Exception:
        pass
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.text = str(value)
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (j != 0 or i == 0) else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.size = Pt(8.5)
                    if i == 0:
                        r.bold = True
    paragraph._p.addnext(table._tbl)
    return table


def remove_paragraph(paragraph):
    el = paragraph._element
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def find_para_start(doc, prefix):
    for p in doc.paragraphs:
        if p.text.startswith(prefix):
            return p
    raise ValueError(f"Paragraph not found: {prefix}")


def para_after(doc, paragraph, offset=1):
    for i, p in enumerate(doc.paragraphs):
        if p._p is paragraph._p:
            return doc.paragraphs[i + offset]
    raise ValueError("Paragraph object not found")


def main():
    copy2(ORIGINAL, OUT)
    doc = docx.Document(str(OUT))

    # Remove page-break-only paragraphs that produced oversized blank areas.
    for p in list(doc.paragraphs):
        if p.text.strip():
            continue
        br_types = [
            br.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type")
            for br in p._p.xpath(".//w:br")
        ]
        if "page" in br_types:
            remove_paragraph(p)

    set_text(doc.paragraphs[0], "基于UBF的无人蜂群自主协同行为离散事件仿真建模方法", WD_ALIGN_PARAGRAPH.CENTER)
    set_text(
        doc.paragraphs[1],
        "摘  要：针对无人蜂群CGF/离散事件仿真中协同关系动态变化、事件触发链复杂、规则维护成本高以及学习策略可解释性不足等问题，本文构建一种基于统一行为框架（Unified Behavior Framework，UBF）的无人蜂群自主协同行为离散事件建模方法。该方法将任务状态、节点状态、子群关系、事件缓存和约束状态整理为统一状态对象，将区域搜索、目标确认、通信中继、任务接替、安全保护等协同行为封装为行为对象，并在仲裁器中引入约束Q-Learning，用于在满足能力、通信、能量和安全等硬约束的候选动作集合内选择动作。基于PyBullet和Crazyflie 2.x模型构建区域侦察、目标确认、持续跟踪和异常重构场景，并与行为树+Q基线进行对比。实验结果表明，在本文设定的离散事件任务场景下，UBF+Q能够提高任务匹配、低能量处置和资源调度相关指标，同时保持动作约束可审查和决策日志可追溯。",
    )
    set_text(doc.paragraphs[2], "关键词：无人蜂群；离散事件仿真；计算机生成兵力；统一行为框架；约束Q-Learning；动作仲裁")

    p_contrib = find_para_start(doc, "综上所述，本文面向无人蜂群")
    set_text(
        p_contrib,
        "综上所述，本文面向无人蜂群离散事件仿真中的自主协同行为建模需求，提出一种基于UBF的任务级行为组织方法。该方法的创新边界不在于重新提出UBF、行为树或Q-Learning算法本身，而在于将UBF的State-Behavior-Action-Arbiter-Controller对象链映射到无人蜂群CGF事件级决策流程，并把硬约束过滤、候选动作池和学习型仲裁放在同一可审查接口内。",
    )
    insert_paragraph_after(
        p_contrib,
        "因此，本文贡献主要体现为工程建模与仿真实现：一是给出无人蜂群任务状态、协同行为和触发事件到UBF对象的映射关系；二是设计约束Q-Learning动作仲裁器，使学习只影响可行动作集合内部的选择偏好；三是构造可复现实验配置与对比基线，用于检验框架在任务匹配、异常处置、资源保护和日志追溯方面的作用。",
    )

    set_text(
        find_para_start(doc, "设无人蜂群由行为主体集合表示"),
        "设无人蜂群由行为主体集合 U={u_1,u_2,...,u_N} 表示，其中 u_i 表示第 i 架无人机，其下标表示其在集合中的编号；每架无人机主要包括任务负载、健康状态、通信状态、可用资源和历史动作等离散属性。",
    )
    set_text(
        find_para_start(doc, "任务集合由任务类型"),
        "任务集合 T={tau_1,tau_2,...,tau_M} 由任务类型、作用区域、前置条件、终止条件、优先级和资源需求组成。",
    )
    p_state_intro = find_para_start(doc, "对于仿真输入的某个事件")
    set_text(p_state_intro, "对于仿真输入事件 e_k，在事件时刻 t_k 的状态对象定义为：")
    set_formula(
        para_after(doc, p_state_intro),
        "X_k={TaskState_k, AgentState_k, GroupState_k, EventBuffer_k, ConstraintState_k, HistoryState_k, FeedbackState_k}    (1)",
    )
    set_text(
        find_para_start(doc, "其中，记录任务相关状态"),
        "其中，TaskState_k记录任务相关状态；AgentState_k记录各无人机节点能力、负载、健康和可用性；GroupState_k记录子群关系、协同关系、依赖关系和冲突关系；EventBuffer_k保存当前事件和待处理事件；ConstraintState_k保存能力、资源、通信、安全和时序约束；HistoryState_k保存近期行为序列、角色切换和仲裁日志；FeedbackState_k保存上一周期的效果评价、冲突惩罚和学习更新信号。",
    )
    p_decision = find_para_start(doc, "无人蜂群自主协同行为决策集用于描述")
    set_formula(
        para_after(doc, p_decision),
        "D={d_assign, d_search, d_report, d_confirm, d_track, d_relay, d_replace, d_reconf, d_conflict, d_degrade, d_safe, d_return}    (2)",
    )
    set_text(
        find_para_start(doc, "其中，表示区域分配"),
        "其中，d_assign表示区域分配，d_search表示分散搜索，d_report表示目标报告，d_confirm表示协同确认，d_track表示持续跟踪，d_relay表示通信中继，d_replace表示任务接替，d_reconf表示子群重构，d_conflict表示冲突消解，d_degrade表示任务降级，d_safe表示安全保护，d_return表示返航或任务终止。上述行为决策能够覆盖典型无人蜂群在区域搜索、目标确认、持续跟踪和异常恢复过程中的主要协同动作。",
    )
    p_event = find_para_start(doc, "离散事件是控制器读取外部仿真系统的输入接口")
    set_formula(para_after(doc, p_event), "e_k=<event_id, type, t_k, source, object, scope, priority, attributes>    (3)")
    p_ubf = find_para_start(doc, "面向离散事件仿真，UBF运行内核")
    set_formula(para_after(doc, p_ubf), "M_UBF=<X, B, A, Omega, C>    (4)")
    set_text(
        find_para_start(doc, "其中，X为状态对象集合"),
        "其中，X为状态对象集合，B为行为对象集合，A为动作对象集合，Omega为仲裁器集合，C为事件调度控制器。State解决“行为读取什么”的问题，Behavior解决“谁提出动作建议”的问题，Action解决“建议如何结构化表达”的问题，Arbiter解决“多个建议如何形成统一输出”的问题，Controller解决“事件处理顺序如何稳定执行”的问题。UBF核心组件及接口名称如表2所示：",
    )

    for i, p in enumerate(doc.paragraphs):
        if p.text.startswith("基于第1章定义的无人蜂群状态"):
            set_formula(doc.paragraphs[i + 1], "a_k=Pi(X_k, e_k, K, H; theta)    (5)")
            break
    set_text(
        find_para_start(doc, "式中，表示由控制器"),
        "式中，Pi表示由控制器、行为对象和仲裁器共同构成的事件响应映射；K提供任务知识、行为模板和协同规则；H为不可违反的硬约束集合；theta为学习得到的动作价值、仲裁权重、阈值和角色偏好参数。",
    )
    p_leaf_intro = find_para_start(doc, "叶行为在实现中可抽象为")
    set_formula(
        para_after(doc, p_leaf_intro),
        "b_l=<id, trigger, guard, input_fields, genAction, vote_rule, terminate, exception_handler>    (6)",
    )
    set_text(
        find_para_start(doc, "其中，用于标识行为来源"),
        "其中，id用于标识行为来源，trigger表示适用事件类型，guard用于判断事件和状态是否满足激活条件，input_fields列出行为读取的状态字段，genAction根据共享状态生成参数化动作建议，vote_rule计算推荐强度，terminate判断行为是否结束，exception_handler给出异常处理方式。既有无人蜂群规则行为通过适配器包装为UBF叶行为，其输出会转换为带参数投票的UBF动作对象。",
    )
    p_comp_intro = find_para_start(doc, "复合行为在实现中可抽象为")
    set_formula(
        para_after(doc, p_comp_intro),
        "b_c=<id, children, enter_condition, local_policy, local_arbiter, exit_condition>    (7)",
    )
    set_text(
        find_para_start(doc, "其中，为下级叶行为"),
        "其中，children为下级叶行为或复合行为集合，enter_condition给出进入条件，local_policy规定子行为调用顺序或触发规则，local_arbiter为局部仲裁器，exit_condition给出复合行为完成条件。复合行为调用全部子行为的统一接口，收集非空动作建议，并通过WTA、Activation Fusion或QVote等仲裁方式返回单一动作。",
    )
    set_text(
        find_para_start(doc, "仲裁器负责把候选动作集合转化为最终动作"),
        "仲裁器负责把候选动作集合A_cand转化为最终动作a*。基于约束Q-Learning的仲裁方法是在行为推荐强度基础上叠加Q值，用于根复合行为或实验回放中的学习型选择。该方法借鉴强化学习中的状态-动作价值更新思想[10][11]，但不直接生成连续控制量，而是在行为对象给出的可行动作集合中进行选择。",
    )
    p_z = find_para_start(doc, "在事件时刻对状态对象进行离散化")
    set_formula(
        para_after(doc, p_z),
        "z_k=phi(X_k,e_k)=<phase,event_type,target_level,comm_level,energy_level,conflict_flag,role_pattern>    (8)",
    )
    p_filter = find_para_start(doc, "随后由已激活叶行为")
    set_formula(para_after(doc, p_filter), "A_feas={a_i in A_cand | H(a_i,X_k)=1}    (9)")
    p_score = find_para_start(doc, "对每个可行动作")
    set_formula(
        para_after(doc, p_score),
        "J(a_i)=w_v Vote(a_i)+w_p Priority(a_i)+w_u Utility(a_i)+w_q Q(z_k,a_i)-w_c Cost(a_i)-w_r Risk(a_i)-w_s Switch(a_i)    (10)",
    )
    set_text(
        find_para_start(doc, "式中，表示由行为推荐强度"),
        "式中，Vote表示行为对象推荐强度，Priority表示知识工程给出的任务优先级，Utility表示协同收益，Q(z_k,a_i)表示学习得到的状态-动作价值，Cost和Risk表示代价与风险，Switch表示角色或任务频繁切换惩罚；w_v、w_p、w_u、w_q、w_c、w_r、w_s为仲裁权重。最终动作按下式选择：",
    )
    p_arg = find_para_start(doc, "式中，Vote表示")
    set_formula(para_after(doc, p_arg), "a*=argmax_{a_i in A_feas} J(a_i)    (11)")
    set_text(
        find_para_start(doc, "在训练或参数校准阶段，采用策略"),
        "在训练或参数校准阶段，采用epsilon-greedy策略在可行动作集合内进行有限探索；在验证和应用阶段，关闭探索并采用贪婪选择。事件执行后的奖励由任务匹配、冲突处置、通信恢复、能量处置、约束满足和动作稳定性共同决定。Q值只作为仲裁偏好的一部分，与UBF预设结构规则加权融合输出动作。",
    )
    p_q = find_para_start(doc, "在训练或参数校准阶段，采用epsilon-greedy")
    set_formula(
        para_after(doc, p_q),
        "Q(z_k,a_k)<-(1-alpha)Q(z_k,a_k)+alpha[r_{k+1}+gamma max_{a in A_feas(z_{k+1})} Q(z_{k+1},a)]    (12)",
    )
    set_text(
        find_para_start(doc, "其中，为学习率"),
        "其中，alpha为学习率，gamma为折扣因子，r_{k+1}为动作执行后的奖励反馈。硬约束过滤先于Q值评分执行，在该机制下，能力、资源、通信、安全和时序等约束作为动作可行性判定的前置条件，先于学习型仲裁过程生效。学习算法仅用于调节可行动作集合内部的选择偏好，其作用范围被限定在已满足约束条件的动作空间内，从而保持规则边界的一致性和可校验性。",
    )
    set_text(
        find_para_start(doc, "约束 Q-Learning仲裁器"),
        "约束Q-Learning仲裁器在决策过程中以离散状态键和候选动作集合为输入。每个事件时刻，系统首先根据状态对象提取任务状态、通信状态、能量状态、速度状态、碰撞告警和队形模式等特征，并将其编码为离散状态键；随后由叶行为、复合行为或实验回放逻辑生成候选动作集合。候选动作进入评分前需经过可行性筛选，通信、能量、安全及时序等约束用于限定可执行动作空间。对于满足约束条件的动作，仲裁器综合UBF结构先验和状态-动作值计算选择得分；训练阶段在可行动作集合内采用epsilon-greedy策略进行有限探索，测试阶段关闭探索并采用贪婪选择。",
    )

    set_text(
        find_para_start(doc, "实验面向无人蜂群在区域侦察"),
        "实验面向无人蜂群在区域侦察、目标确认、持续跟踪和任务重构等典型场景下的行为模拟。本实验采用Crazyflie 2.x级微型四旋翼作为蜂群个体模型，其中单机质量为0.027 kg，轴距参数为0.0397 m，推重比为2.25。实验在Windows系统上运行，仿真引擎采用PyBullet DIRECT模式；仿真频率为120 Hz，控制频率为20 Hz，每个输出步包含6个PyBullet子步。",
    )
    set_text(
        find_para_start(doc, "实验场景由一个基地"),
        "实验场景由一个基地、两个侦察区域、一个跟踪区域、三个目标点和一个弱通信区域组成。蜂群规模为15架无人机，划分为四个任务子群：G1、G2负责区域侦察与目标确认，G3负责目标跟踪与中继，G4作为备用与回收重构单元。每次仿真1000个离散输出步，共进行3次重复试验；原始PyBullet轨迹种子为17、18、19，策略回放种子为1017、1018、1019。",
    )
    p_track = find_para_start(doc, "侦察阶段轨迹集中")
    insert_paragraph_after(
        p_track,
        "可复现实验配置如下：基地中心为(-18,-16,1.4)，区域A中心为(-12,7,4.2)、区域B中心为(10,9,4.4)、跟踪区域中心为(13,-5,4.8)；目标T1、T2、T3的初始位置分别为(-15,8.5,4.2)、(7.5,10.5,4.4)、(13,-5,4.8)，其中T3按vx=0.012、vy=0.008移动；弱通信区域中心为(0.5,0)，半径为8，作用步段为620至930；低能量扰动作用于8至11号无人机，步段为640至930，额外耗能系数为0.07。Q-Learning训练轮数为80，学习率alpha=0.22，折扣因子gamma=0.86，epsilon初值为0.30，最小值为0.02，衰减系数为0.95；训练、验证、测试按时间戳0-699、700-849和850-999切分。",
    )
    p_base = find_para_start(doc, "对比方法包括行为树+Q学习")
    set_text(
        p_base,
        "对比方法包括行为树+Q学习和UBF+Q学习。为保证公平性，两类方法使用相同的状态字段、动作集合、奖励函数、训练轮数、Q-Learning超参数和PyBullet动力学回放条件；差异仅在候选动作组织方式与仲裁方式。行为树基线采用固定条件节点顺序：安全告警/超速优先触发SafeGuard或TaskDegrade，低电量或返航阶段触发ReturnOrTerminate、TaskDegrade或BuildRelay，弱通信触发BuildRelay或TaskDegrade，监视阶段触发TrackTarget，侦察阶段触发SearchArea或AssignRegion，其他状态保持队形。UBF+Q则先由任务、目标、恢复和协同复合行为生成更开放的候选动作池，再经硬约束过滤和Q值评分输出动作。",
    )
    insert_paragraph_after(
        p_base,
        "奖励函数按事件条件叠加：安全告警下选择SafeGuard奖励1.6，否则惩罚0.9；弱通信下选择BuildRelay奖励1.2，否则惩罚0.45；低电量下选择ReturnOrTerminate或TaskDegrade奖励1.1，否则惩罚0.5；返航、监视、侦察和投送阶段分别对ReturnOrTerminate、TrackTarget、SearchArea/AssignRegion和DeliverPayload给予阶段奖励，并对动作频繁切换施加0.03惩罚。",
    )

    set_text(
        find_para_start(doc, "指标体系分为两部分"),
        "指标体系分为两部分。第一部分是验证脚本直接统计的基础指标，包括平均奖励、目标成功率、约束满足率、冲突处置率、弱通信处置率、低能量处置率、任务匹配率、动作稳定率和Q表规模。第二部分是在基础指标上计算的六维综合指标，用于从任务效果、协同质量、自主性、安全鲁棒、资源效率和仿真可信度六个角度组织结果。综合指标权重依据任务目标优先级预先设定，用于工程对比展示，不作为独立显著性检验证据。",
    )
    p_cred = find_para_start(doc, "仿真可信度维度")
    set_text(
        p_cred,
        "各率值类基础指标均限定在[0,1]区间，平均奖励按本次验证集的最小值和最大值归一化，Q表规模按候选状态-动作覆盖度归一化。仿真可信度维度在各模型中均为1.0，是因为它评价的是本次实验的数据来源、时间切分、测试集隔离和参数可复现性；三类模型共享同一实验流程，因此该维度不参与算法优劣判断。为降低综合权重的主观性，后文同时给出基础指标和消融结果。",
    )
    cap = insert_paragraph_after(p_cred, "表5  基础指标与消融结果")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    insert_table_after(
        doc,
        cap,
        [
            ["指标", "行为树+Q", "UBF(无Q更新)", "UBF+Q"],
            ["平均奖励", "0.11387", "1.19458", "1.19458"],
            ["目标成功率", "0.36722", "1.00000", "1.00000"],
            ["任务匹配率", "0.00000", "0.63278", "0.63278"],
            ["弱通信处置率", "0.82043", "0.82043", "0.82043"],
            ["冲突处置率", "1.00000", "1.00000", "1.00000"],
            ["约束满足率", "1.00000", "1.00000", "1.00000"],
            ["低能量处置率", "0.00000", "0.72414", "0.72414"],
            ["动作稳定率", "0.97763", "0.97334", "0.97334"],
            ["Q表规模", "98", "0", "138"],
        ],
    )

    set_text(
        find_para_start(doc, "表3给出了行为树"),
        "表6给出了行为树+Q与UBF+Q在六个维度上的综合指标对比结果。该表应结合表5的基础指标理解，用于观察UBF对象组织、硬约束过滤和学习仲裁引入后对任务执行质量、资源利用和自主决策能力的影响。",
    )
    set_text(find_para_start(doc, "表5 行为树与UBF能力对比"), "表6  行为树与UBF六维综合指标对比")
    set_text(
        find_para_start(doc, "由表5可见"),
        "由表6可见，在本文验证集上，UBF+Q在任务效果、自主性和资源效率三个维度上的综合得分高于行为树+Q。其中，任务效果和资源效率的提升主要来自任务匹配率、低能量处置率和平均奖励的改善；自主性提升还受到Q表覆盖度影响。需要指出的是，表5中的UBF无Q更新结果已经明显改善部分基础指标，说明主要贡献来自UBF对象组织和集中仲裁，Q-Learning更多体现为可行动作集合内部的偏好校准。",
    )
    set_text(
        find_para_start(doc, "为了更直观展示六维指标差异"),
        "为了更直观展示六维指标差异，图9给出了柱状对比结果。该图与表6对应，用于观察不同指标提升幅度的分布。",
    )
    set_text(
        find_para_start(doc, "图9进一步说明"),
        "图9进一步说明，UBF+Q并非在所有维度上平均提升，而是主要改善与任务决策直接相关的任务效果、自主性和资源效率。安全鲁棒与仿真可信度保持不变，说明两类方法均满足本实验设置下的基本安全约束；因此，本文只将结果解释为“在所设离散事件场景中改善任务级决策指标”，不将其扩展为对所有蜂群场景的普遍证明。",
    )
    set_text(
        find_para_start(doc, "表4列出了原始数据"),
        "表7列出了原始PyBullet数据与UBF+Q驱动回放数据之间的一致性指标。该表用于验证学习策略生成的数据是否在关键统计量上接近原始仿真数据。",
    )
    set_text(find_para_start(doc, "表6 原始数据"), "表7  原始数据与UBF+Q驱动数据一致性指标")
    set_text(
        find_para_start(doc, "表6显示"),
        "表7显示，UBF+Q回放数据在平均电量、平均通信强度和平均高度上与原始数据保持较高相似度，说明策略没有脱离底层仿真约束。碰撞告警率相似度相对较低，是因为UBF+Q策略中的安全规避和中继动作会主动改变局部队形，导致在相同任务约束下生成不同但可行的响应。",
    )
    set_text(find_para_start(doc, "图7 实际轨迹"), "图11 实际轨迹与UBF+Q驱动轨迹对比")
    set_text(
        find_para_start(doc, "综上所述，UBF+Q-learning的主要优势"),
        "综上所述，UBF+Q-learning的主要优势体现在任务效果、自主性和资源效率三个方面。任务效果提升说明UBF能够将目标发现、确认、跟踪和重构阶段统一到同一决策框架中；自主性提升说明Q-Learning增强了动作选择的多样性和状态适应性；资源效率提升则表明低电量和返航/降级动作能够在更合适的时刻被触发。但受限于重复试验次数，本文不对统计显著性作强结论，后续应扩大随机种子数量并进行显著性检验。",
    )
    set_text(
        find_para_start(doc, "从仿真可信度看"),
        "从仿真可信度看，UBF+Q驱动回放在电量、通信和高度等关键变量上与原始数据保持较高一致性，说明学习策略没有脱离底层仿真约束。碰撞告警率相似度较低并不必然代表策略失效，因为安全规避、队形调整和中继重构本身会改变局部空间关系；该结果说明UBF+Q可以在任务约束和资源约束下生成可行的动作序列。",
    )
    set_text(
        find_para_start(doc, "本文针对无人蜂群离散事件仿真中的自主协同行为建模问题，首先构建了"),
        "本文针对无人蜂群离散事件仿真中的自主协同行为建模问题，首先构建了典型无人蜂群自主协同行为决策集及其触发事件，将连续物理过程抽象为事件输入；其次，基于UBF的状态、行为、动作、仲裁器和控制器流程，建立了无人蜂群自主协同行为决策模型；最后，基于PyBullet场景进行对比验证，对基于UBF的无人蜂群自主协同行为模型进行了实验分析。",
    )
    set_text(
        find_para_start(doc, "从实现结果看，基于UBF模型"),
        "从实现结果看，基于UBF的模型具备易扩展、可复用和日志可追溯的工程优势。知识工程用于定义任务知识、事件规则、行为模板和硬约束，学习算法用于在可行动作集合中调整动作价值和选择偏好。实验表明，与树形路径驱动的行为树+Q学习相比，UBF+Q能够在本文设定场景下提高目标成功率、低能量处置能力和综合奖励，同时保持硬约束不被突破；但该结论仍需在更多随机种子、更多任务规模和更强基线下继续验证。",
    )

    for table in doc.tables:
        if table.cell(0, 0).text.strip() == "指标" and "实际均值" in table.cell(0, 1).text:
            vals = [
                ["平均速度", "2.726809", "3.044570", "1.463337", "0.7940"],
                ["平均电量", "82.030435", "81.534616", "0.586408", "0.9846"],
                ["平均通信强度", "73.880064", "71.811728", "4.282139", "0.8617"],
                ["碰撞告警率", "0.297533", "0.381444", "0.254793", "0.7270"],
                ["平均高度", "4.034186", "4.496850", "0.776557", "0.7756"],
            ]
            for i, row in enumerate(vals, start=1):
                for j, v in enumerate(row):
                    table.cell(i, j).text = v
                    for p in table.cell(i, j).paragraphs:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
                        for r in p.runs:
                            r.font.size = Pt(8.5)

    ref_texts = [
        "[1] 李军, 陈士超. 无人机蜂群关键技术发展综述[J]. 兵工学报, 2023, 44(09): 2533-2545.",
        "[2] Phadke A, Medrano F A, Bhandari S. An analysis of trends in UAV swarm implementations in current research: simulation versus hardware[J]. Drone Systems and Applications, 2024, 12: 1-14.",
        "[3] Wang Z, Li H, Wu J, et al. A decentralized decision-making algorithm of UAV swarm for cooperative search mission under communication constraints[J]. Expert Systems with Applications, 2024, 238: 122014.",
        "[4] Toubman A, Poppinga G, Roessingh J J, et al. Modeling CGF behavior with machine learning techniques: requirements and future directions[C]//Proceedings of the 2015 Interservice/Industry Training, Simulation, and Education Conference. 2015: 2637-2647.",
        "[5] Arranz R, Carramiñana D, de Miguel G, Besada J A, Bernardos A M. Application of deep reinforcement learning to UAV swarming for ground surveillance[J]. Sensors, 2023, 23(21): 8766.",
        "[6] Tian Y, Lin F, Li Y, et al. UAVs meet LLMs: overviews and perspectives towards agentic low-altitude mobility[J]. Information Fusion, 2025, 122: 103158.",
        "[7] 张琪. 学习驱动的CGF决策行为建模方法研究[D]. 长沙: 国防科技大学, 2018.",
        "[8] Woolley B G, Peterson G L. Unified Behavior Framework for reactive robot control[J]. Journal of Intelligent & Robotic Systems, 2009, 55(2-3): 155-176.",
        "[9] Colledanche M, Ögren P. Behavior Trees in Robotics and AI: An Introduction[M]. Boca Raton: CRC Press, 2018.",
        "[10] Sutton R S, Barto A G. Reinforcement Learning: An Introduction[M]. 2nd ed. Cambridge: MIT Press, 2018.",
        "[11] Watkins C J C H, Dayan P. Q-learning[J]. Machine Learning, 1992, 8(3-4): 279-292.",
        "[12] Sargent R G. Verification and validation of simulation models[J]. Journal of Simulation, 2013, 7(1): 12-24.",
    ]
    ref_start = None
    for idx, p in enumerate(doc.paragraphs):
        if p.text.strip() == "参考文献":
            ref_start = idx + 1
            break
    if ref_start is not None:
        for i, txt in enumerate(ref_texts):
            if ref_start + i < len(doc.paragraphs):
                set_text(doc.paragraphs[ref_start + i], txt)
            else:
                doc.add_paragraph(txt)
        for j in range(ref_start + len(ref_texts), len(doc.paragraphs)):
            if doc.paragraphs[j].text.strip():
                set_text(doc.paragraphs[j], "")

    for table in doc.tables:
        for ri, row in enumerate(table.rows):
            for cell in row.cells:
                for p in cell.paragraphs:
                    if ri == 0:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    for r in p.runs:
                        if r.font.size is None:
                            r.font.size = Pt(8.5)
                        if ri == 0:
                            r.bold = True

    doc.save(str(OUT))
    print(OUT)


if __name__ == "__main__":
    main()
