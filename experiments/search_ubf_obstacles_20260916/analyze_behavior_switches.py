"""Read-only analysis of the natural UBF run; preserve source log row numbers."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'behavior_analysis'
OUT.mkdir(exist_ok=True)


def read(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for line, row in enumerate(rows, 2):
        row['source_line'] = line
        row['time_s'] = float(row['time_s'])
    return rows


def save(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


events = read('events.csv')
execution = read('execution.csv')
decisions = read('decisions.csv')
trajectory = read('trajectory.csv')
messages = read('messages.csv')
states = [r for r in events if r['event'] == 'STATE']
groups = defaultdict(list)
current = {}
for row in states:
    old, new = row['detail'].split('->')
    assert current.get(row['agent'], 'INITIAL') == old, row
    assert old != new
    current[row['agent']] = new
    groups[(old, new)].append(row)
state_stats = [dict(from_state=a, to_state=b, events=len(rows),
                    unique_agents=len({r['agent'] for r in rows}),
                    agents=';'.join(sorted({r['agent'] for r in rows})),
                    source_lines=';'.join(str(r['source_line']) for r in rows))
               for (a, b), rows in groups.items()]
save('状态切换统计.csv', state_stats)
save('状态切换明细.csv', states)
duration_by_state = Counter()
state_agents = defaultdict(set)
finish = max(r['time_s'] for r in events)
for agent in current:
    sequence = [r for r in states if r['agent'] == agent]
    for index, row in enumerate(sequence):
        end = sequence[index+1]['time_s'] if index+1 < len(sequence) else finish
        state = row['detail'].split('->')[1]
        duration_by_state[state] += end-row['time_s']
        state_agents[state].add(agent)
state_duration_total = sum(duration_by_state.values())
assert abs(state_duration_total - 20*(finish-min(r['time_s'] for r in states))) < 1e-6
duration_stats = [dict(state=s, cumulative_agent_seconds=n,
                       share_percent=100*n/state_duration_total,
                       unique_agents=len(state_agents[s]), denominator_agent_seconds=state_duration_total)
                  for s, n in duration_by_state.most_common()]
save('实际状态持续时间统计.csv', duration_stats)

motion = {'COVER_SEARCH', 'RELAY_ORBIT', 'ORBIT_POINT', 'APPROACH_TARGET', 'AVOID_COLLISION'}
nav = [r for r in execution if r['behavior'] in motion]
assert len(nav) == len({(r['time_s'], r['agent']) for r in nav})
counts = Counter(r['behavior'] for r in nav)
nav_stats = [dict(behavior=b, execution_cycles=n, share_percent=100*n/len(nav),
                  unique_agents=len({r['agent'] for r in nav if r['behavior'] == b}),
                  denominator=len(nav)) for b, n in counts.most_common()]
save('机动行为执行周期统计.csv', nav_stats)
last = {}
nav_changes = []
for r in nav:
    old = last.get(r['agent'])
    if old and old != r['behavior']:
        nav_changes.append(dict(time_s=r['time_s'], agent=r['agent'],
                                from_behavior=old, to_behavior=r['behavior'],
                                source_line=r['source_line']))
    last[r['agent']] = r['behavior']
save('机动动作切换明细.csv', nav_changes)

avoid = []
for start in (r for r in events if r['event'] == 'AVOID_OBSTACLE'):
    end = next(r for r in events if r['event'] == 'AVOIDANCE_CLEARED'
               and r['agent'] == start['agent'] and r['time_s'] > start['time_s'])
    occupied = [r for r in nav if r['agent'] == start['agent']
                and start['time_s'] <= r['time_s'] < end['time_s']]
    assert all(r['behavior'] == 'AVOID_COLLISION' for r in occupied)
    samples = [r for r in trajectory if r['agent'] == start['agent']
               and start['time_s'] <= r['time_s'] <= end['time_s']]
    avoid.append(dict(agent=start['agent'], obstacle=end['detail'],
                      start_s=start['time_s'], cleared_s=end['time_s'],
                      duration_s=end['time_s']-start['time_s'], cycles=len(occupied),
                      minimum_sampled_clearance_m=min(float(r['nearest_obstacle_clearance_m']) for r in samples),
                      start_source_line=start['source_line'], end_source_line=end['source_line']))
save('避障过程统计.csv', avoid)

targets = []
for detect in (r for r in events if r['event'] == 'DETECT_TARGET'):
    target = detect['detail'].split()[0]
    end = next(r for r in events if r['event'] == 'TARGET_COMPLETE' and r['detail'].startswith(target+' '))
    shifted = [r for r in states if r['time_s'] == detect['time_s']]
    targets.append(dict(target=target, detector=detect['agent'], executor=end['agent'],
                        discovered_s=detect['time_s'], complete_s=end['time_s'],
                        elapsed_s=end['time_s']-detect['time_s'],
                        completed_slant_m=float(end['detail'].split('slant_m=')[1]),
                        search_to_reserve=sum(r['detail']=='SEARCH->RESERVE_ORBIT_TRANSIT' for r in shifted),
                        detect_source_line=detect['source_line'], complete_source_line=end['source_line']))
save('目标发现与抵近统计.csv', targets)

relocations = [r for r in events if r['event'] == 'RELAY_REPOSITION']
sent = {r['message_id'] for r in messages if r['event'].startswith('SENT_')}
received = {r['message_id'] for r in messages if r['event']=='RECEIVED' and r['platform']=='BASE'}
forwarded = {r['message_id'] for r in messages if r['event'].startswith('FORWARDED_')}
message_types = Counter(r['event'] for r in messages)
rejected = [r for r in decisions if r['selected'] == '0']
selected = [r for r in decisions if r['selected'] == '1']
assert Counter((r['time_s'], r['agent'], r['behavior']) for r in selected) == Counter((r['time_s'], r['agent'], r['behavior']) for r in execution)
assert all(r['accepted'] == '1' for r in execution)
result = dict(
    source_directory=str(ROOT), run_kind='natural_risk_run',
    duration_s=max(r['time_s'] for r in events),
    event_counts=dict(Counter(r['event'] for r in events)),
    state_events=len(states), initialization_events=sum(r['detail'].startswith('INITIAL->') for r in states),
    operational_state_changes=sum(not r['detail'].startswith('INITIAL->') for r in states),
    state_transition_types=len(groups), state_statistics=state_stats,
    state_duration_statistics=duration_stats,
    operational_changes_per_agent=dict(sorted(Counter(r['agent'] for r in states if not r['detail'].startswith('INITIAL->')).items())),
    navigation_execution_cycles=len(nav), navigation_action_changes=len(nav_changes), navigation_statistics=nav_stats,
    navigation_change_types=dict(Counter(r['from_behavior']+'->'+r['to_behavior'] for r in nav_changes)),
    avoidance=avoid, targets=targets, mean_detection_to_completion_s=mean(r['elapsed_s'] for r in targets),
    relay_assignments=[r for r in events if r['event']=='ASSIGN_RELAY'],
    relay_repositions_per_agent=dict(Counter(r['agent'] for r in relocations)),
    relay_repositions_with_gap=sum('gap=1' in r['detail'] for r in relocations),
    link_events=[r for r in events if r['event'] in ('LINK_LOST','LINK_RECOVERED')],
    message_event_types=dict(message_types), unique_sent_messages=len(sent),
    unique_base_received=len(received), relayed_base_received=len(received & forwarded),
    rejected_candidates=dict(Counter(r['behavior']+'|'+r['rejection'] for r in rejected)),
    execution_counts=dict(Counter(r['behavior'] for r in execution)),
    source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                   for name in ['events.csv','execution.csv','decisions.csv','trajectory.csv','messages.csv']})
(OUT/'统计结果.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
