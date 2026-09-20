"""Audit the real UBF selection/execution chain and matched FSM inputs."""
from pathlib import Path
import json,hashlib,sys
import pandas as pd
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
experiment=Path(__file__).resolve().parent
base=experiment.parent/'search_fsm_obstacles_20260916'
if root.name=='fault_check':base=base/'fault_check'
selected=pd.read_csv(root/'decisions.csv');execution=pd.read_csv(root/'execution.csv')
trajectory=pd.read_csv(root/'trajectory.csv');events=pd.read_csv(root/'events.csv')
choice=selected[selected.selected==1]
keys=['time_s','agent','behavior']
assert not choice.duplicated(keys).any()
assert not execution.duplicated(keys).any()
audit=choice[keys].merge(execution,on=keys,how='outer',indicator=True)
assert audit._merge.eq('both').all(), 'Selected actions and feedback do not match'
assert audit.accepted.eq(1).all(), 'An action was rejected by the native executor'
nav=['AVOID_COLLISION','RELAY_ORBIT','APPROACH_TARGET','ORBIT_POINT','COVER_SEARCH']
movement=choice[choice.behavior.isin(nav)]
assert movement.groupby(['time_s','agent']).size().eq(1).all()
live=trajectory[(trajectory.alive==1)&(trajectory.time_s>.1)]
bound=movement.merge(live,on=['time_s','agent'],how='outer',indicator=True)
assert bound._merge.eq('both').all(), 'Movement was not authorized by a UBF selection'
checks={
 'AVOID_COLLISION':{'AVOID_OBSTACLE'},
 'RELAY_ORBIT':{'RELAY_ORBIT','RELAY_ORBIT_TRANSIT'},
 'APPROACH_TARGET':{'APPROACH','TARGET_COMPLETE'},
 'ORBIT_POINT':{'RESERVE_ORBIT','RESERVE_ORBIT_TRANSIT'},
 'COVER_SEARCH':{'SEARCH','RESERVE_ORBIT','RESERVE_ORBIT_TRANSIT'},
}
for behavior,states in checks.items():
    assert bound[bound.behavior==behavior].state.isin(states).all(), behavior
avoids=choice[choice.behavior=='AVOID_COLLISION'][['time_s','agent']]
competition=avoids.merge(selected[selected.selected==0],on=['time_s','agent'])
assert len(competition)>0 and competition.rejection.str.contains('exclusive-conflict').all()
assert not events.event.isin(['ROUTE_REJECTED','NO_PATH','OBSTACLE_COLLISION']).any()
assert {'ASSIGN_AREA','ASSIGN_TASK_TARGET','ASSIGN_ROLE','SEARCH_AREA','REPORT_STATUS',*nav}<=set(choice.behavior)
if root.name=='fault_check':
    assert 'REASSIGN_TASK' in set(choice.behavior)
    reassignment=events[events.event=='REASSIGN_TASK']
    assert len(reassignment)==1
    assert choice[choice.behavior=='REASSIGN_TASK'].time_s.iloc[0]==reassignment.time_s.iloc[0]

sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
source=experiment.parents[1]/'ubf-afsim/src'
core_hashes={name:sha(experiment/'source'/name) for name in ['ubf_core.cpp','ubf_core.hpp']}
assert all(sha(source/name)==value for name,value in core_hashes.items()), 'UBF core changed'
assert json.loads((root/'layout.json').read_text(encoding='utf-8'))==json.loads((base/'layout.json').read_text(encoding='utf-8'))
assert sha(root/'platforms.txt')==sha(base/'platforms.txt')
reference=pd.read_csv(base/'trajectory.csv')
same_trajectory=trajectory.equals(reference)
same_records={name:sha(root/name)==sha(base/name) for name in ['trajectory.csv','events.csv','messages.csv','plans.csv','coverage.csv']}
rejected=selected[selected.selected==0]
result={
 'verification':'passed','core_unmodified':core_hashes,'shared_layout_and_platforms':True,
 'decision_cycles':int(selected[['time_s','agent']].drop_duplicates().shape[0]),
 'selected_actions':len(choice),'execution_feedback_count':len(execution),'failed_executions':int((execution.accepted!=1).sum()),
 'selected_counts':choice.behavior.value_counts().to_dict(),'rejected_candidate_count':len(rejected),
 'rejection_reasons':rejected.rejection.value_counts().to_dict(),
 'avoidance_competition_cycles':len(competition),
 'fsm_reference':str(base),'trajectory_table_identical_to_fsm':same_trajectory,'identical_record_files':same_records,
 'interpretation':'Behavioral reproduction with the same task policy; no performance advantage demonstrated.'
}
(root/'ubf_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
