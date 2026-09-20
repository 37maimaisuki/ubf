"""Refresh source-derived handoff tables. Does not modify the model or processor."""
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MODEL = PROJECT / 'config/ubf_model.xml'
PROCESSOR = PROJECT / 'plugin/WsfUbfProcessor.cpp'
root = ET.parse(MODEL).getroot()
source = PROCESSOR.read_text(encoding='utf-8-sig')
capture = source.split('ubf::CognitionInput WsfUbfProcessor::Capture', 1)[1].split('bool WsfUbfProcessor::Execute', 1)[0]
produced = {kind: set(re.findall(r'input\.' + field + r'\["([^"]+)"\]\s*=', capture))
            for kind, field in [('flag', 'flags'), ('value', 'values'), ('attribute', 'attributes')]}
handlers = set(re.findall(r'action\.standardActionType == "([^"]+)"', source))
actions = {a.get('id'): a for a in root.findall('./actions/action')}
leaves = root.findall('./behaviors/composite/leaf')
relations = root.findall('./behavior-relations/relation')
names = dict(pair.split(':', 1) for pair in '''EMERGENCY_AVOID:紧急规避
AVOID_COLLISION:碰撞规避
RETURN_HOME:返航
LOCAL_DECONFLICT:局部冲突消解
LAND:着陆
TAKEOFF:起飞
HOLD_POSITION:保持状态
MAINTAIN_FORMATION:保持编队
ORBIT_POINT:绕点飞行
FOLLOW_ROUTE:航路跟随
TRACK_TARGET:目标跟踪
IDENTIFY_TARGET:目标识别
DETECT_TARGET:目标检测
MEASURE_ENVIRONMENT:环境测量
SEARCH_AREA:区域搜索
EMERGENCY_REPORT:紧急状态报告
SHARE_TARGET_INFO:目标信息共享
RELAY_DATA:数据中继
ACCEPT_TASK:接受任务
REJECT_TASK:拒绝任务
REQUEST_TASK:请求任务
ANNOUNCE_RESOURCE:资源通告
CHECK_LINK:链路检查
REPORT_STATUS:状态报告
STORE_FORWARD_DATA:存储转发
STOP_PAYLOAD:停止载荷
RELEASE_PAYLOAD:释放载荷
LOCK_PAYLOAD_TARGET:锁定载荷目标
PREPARE_PAYLOAD:准备载荷
OBSERVE_EFFECT:效果观察
SWITCH_SAFE_MODE:切换安全模式
THREAT_WARNING:威胁告警
DETECT_FAULT:故障检测
MONITOR_ENERGY:能量监测
ASSIGN_TASK_TARGET:任务目标分配
REASSIGN_TASK:任务重分配
SPLIT_GROUP:群体拆分
MERGE_GROUP:群体合并
CHANGE_FORMATION:队形变换
ASSIGN_ROLE:角色分配
ASSIGN_AREA:区域分配
HOLD_SAFE:控制器回退'''.splitlines())
groups = dict(pair.split(':', 1) for pair in '''MOBILITY_BEHAVIORS:运动行为
PERCEPTION_BEHAVIORS:感知行为
COMMUNICATION_BEHAVIORS:通信行为
PAYLOAD_BEHAVIORS:载荷及效果行为
ASSURANCE_BEHAVIORS:安全保障行为
GROUP_COORDINATION_BEHAVIORS:群体协同行为'''.splitlines())
notes = {
    'AVOID_COLLISION':'读取全局平台真值；执行分支只发航向与速度命令，高度未发送。',
    'FOLLOW_ROUTE':'向 mover 发送目标点与速度；route_available 当前固定为 true。',
    'RETURN_HOME':'仅生命周期状态产生返航标志；400 m 阈值触发一次完成日志。',
    'HOLD_POSITION':'保持高度与速度；没有悬停位置保持保证。',
    'SEARCH_AREA':'开启已有传感器；未按 scan_azimuth 配置扫描指向。',
    'DETECT_TARGET':'要求本机存在可用主航迹；detection_range 未在执行分支使用。',
    'IDENTIFY_TARGET':'检查航迹目标类型可用；未按 confidence 参数执行概率识别。',
    'TRACK_TARGET':'将可用航迹设置为当前目标；没有按 interval 独立计时。',
    'REPORT_STATUS':'发送状态消息；发送调用接受不等于接收完成。',
    'EMERGENCY_REPORT':'复用 REPORT_STATUS 分支；当前缺少触发输入与目标来源。',
    'THREAT_WARNING':'复用 REPORT_STATUS 分支；当前缺少触发输入。',
    'STORE_FORWARD_DATA':'只维护待缓存标志并返回日志；没有实际消息队列。',
    'PREPARE_PAYLOAD':'现状为直接推进内部阶段，未兑现 duration 等待。',
    'LOCK_PAYLOAD_TARGET':'现状为检查航迹后推进阶段，未兑现 timeout 等待。',
    'RELEASE_PAYLOAD':'现状采用直接赋值的终端效果代理；delay 未在执行分支使用。',
    'OBSERVE_EFFECT':'读取真实毁伤状态确认效果；触发共享返航状态。',
    'ASSIGN_TASK_TARGET':'分配已在 Capture 中计算；执行分支确认结果并清标志。',
    'ASSIGN_ROLE':'角色已通过 AuxData 分配；执行分支确认并清标志。',
    'REASSIGN_TASK':'执行分支记录阶段重分配日志，没有重新求解。',
    'SWITCH_SAFE_MODE':'复用保持高度与速度分支；当前缺少触发输入。',
    'EMERGENCY_AVOID':'复用避障分支；当前缺少紧急标志和紧急航向来源。',
    'LOCAL_DECONFLICT':'复用避障分支；当前缺少局部冲突标志和消解航向来源。',
    'HOLD_SAFE':'Tick 的显式回退，非叶行为；仍需 safe-hold 能力及有效参数。'
}
def cell(value):
    return str(value).replace('|', '&#124;').replace('\n', '<br>')
def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in rows]) + '\n'
def condition(when):
    d = when.attrib
    op = d.get('op', 'present' if d['source'] in ('event', 'capability') else 'eq')
    return f"{d['source']}:{d.get('key', d['source'])} {op} {d['value']}"
def missing_inputs(leaf, action):
    absent = set()
    for when in leaf.findall('when') if leaf is not None else []:
        kind, key = when.get('source'), when.get('key')
        if kind in produced and key not in produced[kind]:
            absent.add(f'{kind}:{key}')
    if leaf is not None and leaf.get('target-source') and leaf.get('target-source') not in produced['attribute']:
        absent.add('attribute:' + leaf.get('target-source'))
    for parameter in action.findall('parameter'):
        if parameter.get('source') not in produced['value']:
            absent.add('value:' + parameter.get('source'))
    return sorted(absent)
def action_detail(action):
    return {'attributes': action.attrib, 'parameters': [p.attrib for p in action.findall('parameter')],
            'resources': [r.attrib for r in action.findall('resource')],
            'execute_branch_exists': action.get('afsim-type') in handlers}

out = ['# 现有行为、动作及关系清单\n',
       f'本清单从当前 XML 与处理器静态提取：{len(root.findall("./behaviors/composite"))} 个复合行为，{len(leaves)} 个叶行为，{len(actions)} 个动作模板，{len(relations)} 条关系。\n',
       '源码：[ubf_model.xml](D:/UBF/ubf-afsim/config/ubf_model.xml)。静态索引：[model_inventory.json](D:/UBF/ubf-afsim/handoff/model_inventory.json)。\n',
       '表中的状态缺口表示当前 Capture 未显式写入对应字段。执行分支存在只说明适配器有对应代码，不能代替运行验收。所有条件均按 AND 组合。\n',
       '## 1. 全部行为与动作映射\n']
inventory = {'composites': [], 'actions': [action_detail(a) for a in actions.values()], 'relations': [r.attrib for r in relations]}
for composite in root.findall('./behaviors/composite'):
    out.append(f"### {groups[composite.get('id')]} · {composite.get('id')}\n")
    rows = []
    group_data = {'attributes': composite.attrib, 'leaves': []}
    for leaf in composite:
        action = actions[leaf.get('template')]
        missing = missing_inputs(leaf, action)
        rows.append([leaf.get('id'), names[leaf.get('id')], '<br>'.join(condition(w) for w in leaf.findall('when')),
                     leaf.get('template') + ' → ' + action.get('afsim-type'),
                     leaf.get('recommendation', '0') + ' + ' + action.get('base-priority', '0') + ' = ' +
                     str(int(leaf.get('recommendation',0)) + int(action.get('base-priority',0))),
                     '存在' if action.get('afsim-type') in handlers else '缺失',
                     '<br>'.join(missing) if missing else '未发现显式字段缺口'])
        group_data['leaves'].append({'attributes': leaf.attrib, 'conditions': [w.attrib for w in leaf], 'missing_capture_inputs': missing})
    out.append(table(['行为编号','中文含义','激活条件','动作模板 → 执行类型','推荐 + 基础 = 优先级','执行分支','输入缺口'], rows))
    inventory['composites'].append(group_data)

out += ['## 2. 全部动作契约\n',
        '参数格式为：动作参数 ← 状态来源；范围；单位。资源格式为：资源名 / 模式 / 额度。SHARED 的额度是抽象容量，不是实测功耗。\n']
for ident, action in actions.items():
    out.append(f'### {ident} · {names[ident]}\n')
    owner = next((leaf for leaf in leaves if leaf.get('template') == ident), None)
    out.append(table(['属性','值'], [
        ['对应行为', owner.get('id') if owner is not None else '无；Controller 回退'],
        ['语义 / 执行类型', action.get('semantic-type') + ' / ' + action.get('afsim-type')],
        ['能力要求', action.get('capability')],
        ['目标要求 / 来源', action.get('target-required','false') + ' / ' +
         (owner.get('target-source', owner.get('target','无')) if owner is not None else '无')],
        ['基础优先级 / 排序号', action.get('base-priority','0') + ' / ' + action.get('order','0')],
        ['有效期声明', action.get('valid-for','1') + ' s；当前未实现完整到期停止机制'],
        ['学习标签 / 奖励', action.get('learning-label', ident) + ' / ' + action.get('reward','0.05')],
        ['执行状态', ('分支存在。' if action.get('afsim-type') in handlers else '没有执行分支，进入该类型会返回 unsupported-standard-action。') + notes.get(ident,'')]
    ]))
    params = [[p.get('name'),p.get('source'),p.get('min') + ' ～ ' + p.get('max'),p.get('unit')] for p in action.findall('parameter')]
    if params:
        out.append(table(['参数','状态来源','合法范围','单位'],params))
    else:
        out.append('无数值参数声明。\n')
    out.append(table(['资源','模式','额度'], [[r.get('id'), r.get('mode'),r.get('amount','1')] for r in action.findall('resource')]))

out += ['## 3. 全部行为关系\n',
        '箭头按 XML 的 from → to 顺序。PRECEDES 表示声明的先后语义；FALLBACK_FOR 的 from 是替代行为。当前这两类关系均不会自动维护执行阶段。\n']
relation_notes = {'PREEMPTS':'校验优先级与共同资源；仲裁落实资源取舍',
                  'COMPETES_WITH':'共同资源声明；实际互斥取决于模式与额度',
                  'PARALLEL_WITH':'检查资源兼容；不创建并行线程',
                  'PRECEDES':'记录先后语义；顺序依赖状态条件',
                  'FALLBACK_FOR':'记录替代语义；无自动失败切换'}
out.append(table(['序号','类型','from → to','资源','运行含义'],
                 [[i,r.get('type'),r.get('from')+' → '+r.get('to'),r.get('resource','无'),relation_notes[r.get('type')]] for i,r in enumerate(relations,1)]))
out += ['## 4. 输入与执行接口索引\n', '以下字段名从当前 Capture 显式赋值中提取。字段出现不代表每种场景都会给出有效值。\n']
for kind, values in produced.items():
    out.append(table([kind + ' 字段'], [[v] for v in sorted(values)]))
out.append(table(['已有 Execute 类型'], [[v] for v in sorted(handlers)]))
out.append('未实现的标准动作类型：\n')
out.append(table(['XML 执行类型'],[[v] for v in sorted({a.get('afsim-type') for a in actions.values()} - handlers)]))
(HERE/'行为动作关系清单.md').write_text('\n'.join(out),encoding='utf-8')
(HERE/'model_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf-8')
paths = [MODEL, PROCESSOR, PROJECT/'plugin/WsfUbfProcessor.hpp',PROJECT/'src/ubf_core.cpp',PROJECT/'src/ubf_core.hpp',
         PROJECT/'src/self_test.cpp',PROJECT/'build_core.cmd',PROJECT/'build_plugin.cmd',PROJECT/'run_tests.ps1']
manifest = {'generated_at_utc':datetime.now(timezone.utc).isoformat(),'files':[
    {'path':str(p.relative_to(PROJECT)).replace('\\','/'),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths],
    'counts':{'composites':len(inventory['composites']),'leaves':len(leaves),'actions':len(actions),'relations':len(relations)},
    'capture_fields':{k:sorted(v) for k,v in produced.items()},'execute_types':sorted(handlers)}
(HERE/'source_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
assert len({l.get('id') for l in leaves}) == len(leaves)
assert set(actions) == {l.get('template') for l in leaves} | {'HOLD_SAFE'}
print(json.dumps(manifest['counts']))
