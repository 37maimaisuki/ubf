"""Independent checks and paired statistics for native AFSIM learning episodes."""
from pathlib import Path
import csv, hashlib, json, re, shlex
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
STATE='ROUTE_RISK_POLICY/BALANCED,CAUTIOUS,SHORT'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def qvalues(path):
    return {(s,a):float(q) for s,a,q in (shlex.split(line) for line in path.read_text().splitlines() if line)}

def audit(folder):
    metrics=json.loads((folder/'metrics.json').read_text())
    inputs={n:sha(folder/n) for n in ['metrics.json','q_before.txt','q_table.txt','learning_trace.log','events.csv','trajectory.csv','decisions.csv','execution.csv','layout.json']}
    if (folder/'audit.json').exists():
        cached=json.loads((folder/'audit.json').read_text())
        if cached.get('inputs')==inputs and cached.get('auditor_sha256')==sha(Path(__file__)):
            return metrics
    before=qvalues(folder/'q_before.txt');after=qvalues(folder/'q_table.txt')
    expected_reward=-(metrics['risk_entries']+5*metrics['losses']+metrics['duration_s']/5000+20*(3-metrics['targets']))
    assert abs(metrics['reward']-expected_reward)<1e-8
    if metrics['training']:
        key=(STATE,metrics['policy']);old=before.get(key,0)
        expected=max(-20,min(20,old+0.2*(expected_reward-old)))
        assert abs(after[key]-expected)<1e-8,(folder,expected,after[key])
        assert ':UPDATE:' in (folder/'learning_trace.log').read_text()
        assert all(after[k]==v for k,v in before.items() if k!=key)
    else:
        assert sha(folder/'q_before.txt')==sha(folder/'q_table.txt')
        assert ':UPDATE:' not in (folder/'learning_trace.log').read_text()
        assert 'EXPLORE=' not in (folder/'learning_trace.log').read_text()
    events=pd.read_csv(folder/'events.csv')
    data=pd.read_csv(folder/'trajectory.csv')
    assert data.agent.nunique()==20
    assert not data.duplicated(['time_s','agent']).any()
    assert data.groupby('time_s').size().eq(20).all()
    assert data.loc[data.alive==1,'speed_mps'].between(49.9,50.1).all()
    initial=data[data.time_s==data.time_s.min()]
    assert initial.known_target.eq(0).all() and initial.area.eq(-1).all()
    assert data.loc[data.time_s==data.time_s.max(),'alive'].sum()==metrics['survivors']
    layout=json.loads((folder/'layout.json').read_text(encoding='utf-8'))
    def xyz(lat,lon,alt=0):
        la,lo=np.radians(lat),np.radians(lon)
        n=6378137/np.sqrt(1-6.69437999014e-3*np.sin(la)**2)
        return np.array([(n+alt)*np.cos(la)*np.cos(lo),(n+alt)*np.cos(la)*np.sin(lo),(n*(1-6.69437999014e-3)+alt)*np.sin(la)])
    min_clearance=float('inf')
    for _,g in data[data.alive==1].groupby('agent'):
        pos=xyz(g.latitude.to_numpy(),g.longitude.to_numpy())
        for obs in layout['obstacles']:
            la,lo=np.radians([obs['lat'],obs['lon']])
            basis=np.array([[-np.sin(lo),np.cos(lo),0],[-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)]])
            xy=basis@(pos-xyz(obs['lat'],obs['lon'])[:,None])
            start=xy[:,:-1];v=np.diff(xy)
            t=np.clip(-(start*v).sum(axis=0)/np.maximum((v*v).sum(axis=0),1e-12),0,1)
            min_clearance=min(min_clearance,float((np.linalg.norm(start+v*t,axis=0)-obs['radius_m']).min()))
    assert min_clearance>0, (folder,min_clearance)
    for row in events[events.event=='RISK_ENTRY'].itertuples():
        roll=float(re.search(r'u=([0-9.]+)',row.detail)[1])
        loss=events[(events.event=='DESTROYED')&(events.agent==row.agent)&(events.time_s==row.time_s)]
        assert bool(len(loss))==(roll<0.1)
    for row in events[events.event=='TARGET_COMPLETE'].itertuples():
        target=row.detail.split()[0]
        discovery=events[(events.event=='DETECT_TARGET')&events.detail.str.startswith(target+' ')].iloc[0]
        assert discovery.time_s<row.time_s
        assert float(row.detail.split('slant_m=')[1])<=200
        assert data[(data.area==int(target[1:])-1)&(data.time_s<discovery.time_s-1e-6)].known_target.eq(0).all()
        truth=next(x for x in layout['targets'] if x['id']==target)
        track=data[data.agent==row.agent]
        position=track.iloc[np.argmin(abs(track.time_s.to_numpy()-row.time_s))]
        slant=np.linalg.norm(xyz(position.latitude,position.longitude,position.altitude_m)-xyz(truth['lat'],truth['lon']))
        assert slant<=200 and abs(slant-float(row.detail.split('slant_m=')[1]))<1
    # Check the core accepted execution records refer to actually selected candidates.
    choices=pd.read_csv(folder/'decisions.csv')
    execution=pd.read_csv(folder/'execution.csv')
    cols=['time_s','agent','behavior']
    a=choices.loc[choices.selected==1,cols].sort_values(cols).reset_index(drop=True)
    b=execution[cols].sort_values(cols).reset_index(drop=True)
    joined=a.merge(b,on=cols,how='outer',indicator=True)
    assert not joined._merge.eq('right_only').any()
    pending=joined[joined._merge=='left_only']
    # Original adapter selects reassignment before checking whether that area is done.
    # Preserve and explicitly account for this existing no-op rather than hide it.
    for item in pending.itertuples():
        assert item.agent=='TEAM_REASSIGN' and item.behavior=='REASSIGN_TASK'
        losses=events[(events.event=='DESTROYED')&(abs(events.time_s-item.time_s)<1e-5)]
        assert len(losses)
        for loss in losses.itertuples():
            agent_rows=data[data.agent==loss.agent]
            area=int(agent_rows.iloc[np.argmin(abs(agent_rows.time_s.to_numpy()-item.time_s))].area)
            assert len(events[(events.event=='TARGET_COMPLETE')&events.detail.str.startswith(f'T{area+1} ')&(events.time_s<=item.time_s)])
    result={'run':folder.name,'passed':True,'q_update_verified':bool(metrics['training']),
            'q_unchanged_in_evaluation':not bool(metrics['training']),
            'trajectory_rows':len(data),'selected_actions':len(execution),
            'selected_reassignments_skipped_for_completed_area':len(pending),
            'execution_rejections':int(execution.accepted.eq(0).sum()),
            'minimum_segment_obstacle_clearance_m':min_clearance,
            'inputs':inputs,'auditor_sha256':sha(Path(__file__))}
    (folder/'audit.json').write_text(json.dumps(result,indent=2))
    return metrics

def analyze():
    manifest=json.loads((ROOT/'protocol_manifest.json').read_text(encoding='utf-8'))
    for name,expected in manifest.items():assert sha(ROOT/name)==expected, f'Protocol changed: {name}'
    folders=sorted(p for p in (ROOT/'runs').iterdir() if p.name.startswith(('train_','test_')))
    records=[]
    for i,folder in enumerate(folders):
        records.append(audit(folder))
        if (i+1)%15==0:print(f'Audited {i+1}/{len(folders)}',flush=True)
    all_data=pd.DataFrame(records)
    assert len(all_data[all_data.training==1])==90
    test=all_data[all_data.run.str.startswith('test_')].copy()
    assert len(test)==120
    test['stage']=test.run.str.extract(r'^test_(initial|c[123])_')[0]
    for chain in [1,2,3]:
        last=None
        for number in range(1,31):
            folder=ROOT/'runs'/f'train_c{chain}_{number:03}'
            if last:assert sha(folder/'q_before.txt')==sha(last/'q_table.txt')
            last=folder
        assert sha(ROOT/'checkpoints'/f'chain{chain}_round030.txt')==sha(last/'q_table.txt')
    assert not set(all_data.loc[all_data.training==1,'seed']) & set(test.seed)
    for _,group in test.groupby('seed'):
        scenario_rolls=[]
        for row in group.itertuples():
            text=(ROOT/'runs'/row.run/'scenario.txt').read_text()
            scenario_rolls.append(re.findall(r'gRolls.PushBack\(([\d.]+)\);',text))
        assert all(x==scenario_rolls[0] for x in scenario_rolls)
    all_data.to_csv(ROOT/'逐回合结果.csv',index=False,encoding='utf-8-sig')
    numeric=['risk_entries','losses','duration_s','complete','obstacle_collisions']
    aggregate=test.groupby('stage')[numeric].agg(['mean','std','min','max'])
    aggregate.to_csv(ROOT/'测试汇总.csv',encoding='utf-8-sig')
    rng=np.random.default_rng(20260917)
    paired=[]
    for metric in numeric[:4]:
        pivot=test.pivot(index='seed',columns='stage',values=metric).astype(float)
        initial=pivot['initial'].to_numpy()
        learned=pivot[['c1','c2','c3']].mean(axis=1).to_numpy()
        delta=learned-initial
        draws=rng.integers(0,len(delta),size=(10000,len(delta)))
        low,high=np.percentile(delta[draws].mean(axis=1),[2.5,97.5])
        paired.append(dict(metric=metric,initial_mean=float(initial.mean()),
                           learned_mean=float(learned.mean()),change=float(delta.mean()),
                           change_ci95=[float(low),float(high)],unique_test_seeds=len(delta),
                           relative_change_percent=float(100*delta.mean()/initial.mean()) if initial.mean() else None))
    result={'protocol_verified':True,'training_runs':90,'evaluation_runs':120,
            'selected_test_policies':test.groupby('stage').policy.value_counts().to_dict().__str__(),
            'stages':{stage:dict(runs=len(g),policy=g.policy.unique().tolist(),
                       **{k:float(g[k].mean()) for k in numeric}) for stage,g in test.groupby('stage')},
            'paired_metrics':paired,
            'changed_trajectory_pairs':sum(a!=b for stage in ['c1','c2','c3']
                for a,b in zip(test[test.stage=='initial'].sort_values('seed').trajectory_sha256,
                               test[test.stage==stage].sort_values('seed').trajectory_sha256))}
    (ROOT/'统计分析.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':analyze()
