"""Verify actual AFSIM records. This script does not generate figures."""
from pathlib import Path
import hashlib, json, re, sys
import numpy as np
import pandas as pd

root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
layout=json.loads((root/'layout.json').read_text(encoding='utf-8'))
d=pd.read_csv(root/'trajectory.csv');e=pd.read_csv(root/'events.csv')
m=pd.read_csv(root/'messages.csv');plans=pd.read_csv(root/'plans.csv');coverage=pd.read_csv(root/'coverage.csv')

def xyz(lat,lon,alt=0):
    lat,lon=np.radians(lat),np.radians(lon);es=6.69437999014e-3
    n=6378137/np.sqrt(1-es*np.sin(lat)**2)
    return np.array([(n+alt)*np.cos(lat)*np.cos(lon),(n+alt)*np.cos(lat)*np.sin(lon),(n*(1-es)+alt)*np.sin(lat)])

def horizontal(lat,lon,obstacle):
    la,lo=np.radians([obstacle['lat'],obstacle['lon']])
    delta=xyz(lat,lon)-xyz(obstacle['lat'],obstacle['lon'])[:,None]
    return np.array([[-np.sin(lo),np.cos(lo),0],[-np.sin(la)*np.cos(lo),-np.sin(la)*np.sin(lo),np.cos(la)]])@delta

assert d.agent.nunique()==20 and d.groupby('time_s').size().eq(20).all()
assert not d.duplicated(['time_s','agent']).any()
initial=d[d.time_s==d.time_s.min()];last=d[d.time_s==d.time_s.max()]
assert initial[['speed_mps','heading_deg','state','area','known_target']].nunique().eq(1).all()
assert initial.area.eq(-1).all() and initial.known_target.eq(0).all()
assert max(abs(x-50000) for x in layout['target_pair_distances_m'])<.001
for agent in layout['agents']:
    row=initial[initial.agent==agent['id']].iloc[0]
    assert abs(row.latitude-agent['lat'])<1e-8 and abs(row.longitude-agent['lon'])<1e-8
assert not e.event.eq('OBSTACLE_COLLISION').any(), 'Obstacle collision found'
min_clearance=np.inf;max_speed=0.;max_turn=0.
for name,g in d.groupby('agent'):
    g=g[g.alive==1]
    pos=xyz(g.latitude.values,g.longitude.values,g.altitude_m.values)
    max_speed=max(max_speed,float((np.linalg.norm(np.diff(pos),axis=0)/np.diff(g.time_s)).max()))
    max_turn=max(max_turn,float((abs((np.diff(g.heading_deg)+180)%360-180)/np.diff(g.time_s)).max()))
    for obs in layout['obstacles']:
        xy=horizontal(g.latitude.values,g.longitude.values,obs)
        a=xy[:,:-1];v=np.diff(xy);den=(v*v).sum(axis=0)
        t=np.clip(-(a*v).sum(axis=0)/np.maximum(den,1e-12),0,1)
        distance=np.linalg.norm(a+v*t,axis=0)-obs['radius_m']
        min_clearance=min(min_clearance,float(distance.min()))
assert min_clearance>50, min_clearance
assert max_speed<51, max_speed
assert max_turn<5, max_turn  # Native segment switching can differ from nominal turn-rate setting.
assert d.loc[d.alive==1,'speed_mps'].between(49.9,50.1).all(), 'A platform stopped'
complete=e[e.event=='TARGET_COMPLETE'];detected=e[e.event=='DETECT_TARGET']
assert len(complete)==3 and len(detected)==3
completed=[]
for event in complete.itertuples():
    tid=event.detail.split()[0];truth=next(t for t in layout['targets'] if t['id']==tid)
    detect=detected[detected.detail.str.startswith(tid+' ')].iloc[0]
    assert detect.time_s<event.time_s
    rows=d[d.agent==event.agent];row=rows.iloc[np.argmin(abs(rows.time_s-event.time_s))]
    distance=float(np.linalg.norm(xyz(row.latitude,row.longitude,row.altitude_m)-xyz(truth['lat'],truth['lon'])))
    logged=float(re.search(r'slant_m=([0-9.]+)',event.detail)[1])
    assert distance<=200 and abs(logged-distance)<1, (tid,distance,logged)
    area=int(tid[1:])-1
    assert d[(d.area==area)&(d.time_s<detect.time_s-1e-6)].known_target.eq(0).all()
    observer=d[d.agent==detect.agent];observer=observer.iloc[np.argmin(abs(observer.time_s-detect.time_s))]
    sensor_range=float(np.linalg.norm(xyz(observer.latitude,observer.longitude,150)-xyz(truth['lat'],truth['lon'])))
    assert sensor_range<=layout['sensor_range_m']+1
    completed.append({'target':tid,'time_s':event.time_s,'agent':event.agent,'slant_m':distance,'discovered_at_s':float(detect.time_s)})
loss=e[e.event=='DESTROYED'];entries=e[e.event=='RISK_ENTRY']
for entry in entries.itertuples():
    u=float(re.search(r'u=([0-9.]+)',entry.detail)[1])
    matches=loss[(loss.agent==entry.agent)&(abs(loss.time_s-entry.time_s)<.01)&loss.detail.str.match(r'^R[123]$')]
    assert (len(matches)==1)==(u<.1)
assert 20-int(last.alive.sum())==len(loss)
assert e[e.event=='FINISHED'].time_s.iloc[-1]==d.time_s.max()
for _,g in coverage.groupby('area'):
    assert g.seen_grid_points.diff().dropna().ge(0).all()
    assert g.seen_grid_points.le(g.total_grid_points).all()
assert e[e.event=='SEARCH_WAYPOINT'].groupby('agent').size().max()>=3
assert e.event.eq('START_ORBIT').any() and e.event.eq('RELAY_REPOSITION').any()
assert plans.avoid_risks.nunique()==2
sent=set(m[m.event.str.startswith('SENT_TO_')].message_id)
received=set(m[(m.platform=='BASE')&(m.event=='RECEIVED')].message_id)
forwarded=set(m[m.event.str.startswith('FORWARDED_TO_')].message_id)
assert received<=sent and received&forwarded
test_faults=loss[loss.detail.str.startswith('TEST_')]
if len(test_faults):
    assert e.event.eq('TEST_FAULT_INJECTION').any()
    assert e.event.eq('REASSIGN_TASK').any()
    transfers=e[e.event=='REASSIGN_TASK']
    for transfer in transfers.itertuples():
        assigned=e[(e.agent==transfer.agent)&(e.event=='ASSIGN_CELL')&(abs(e.time_s-transfer.time_s)<.01)]
        assert len(assigned)>0
        old=re.search(r'replaces=(UAV_\d+)',transfer.detail)[1]
        released=e[(e.agent==old)&(e.event=='RELEASE_CELL')&(abs(e.time_s-transfer.time_s)<.01)]
        if len(released):
            old_cell=int(re.search(r'cell=(\d+)',released.iloc[0].detail)[1]);old_step=int(re.search(r'next=(\d+)',released.iloc[0].detail)[1])
            new_cell=int(re.search(r'cell=(\d+)',assigned.iloc[0].detail)[1]);new_step=int(re.search(r'resume_step=(\d+)',assigned.iloc[0].detail)[1])
            assert (old_cell,old_step)==(new_cell,new_step)
result={'verification':'passed','run_kind':'injected_fault_check' if len(test_faults) else 'natural_risk_run',
 'seed':layout['seed'],'duration_s':float(d.time_s.max()),'survivors':int(last.alive.sum()),
 'obstacles':len(layout['obstacles']),'obstacle_collisions':0,'minimum_obstacle_segment_clearance_m':min_clearance,
 'max_reconstructed_speed_mps':max_speed,'max_logged_heading_change_deg_per_s':max_turn,
 'natural_risk_entries':len(entries),'natural_risk_losses':len(loss)-len(test_faults),'injected_faults':len(test_faults),
 'completion':completed,'event_counts':e.event.value_counts().to_dict(),
 'status_messages_sent':len(sent),'status_messages_received_at_base':len(received),'forwarded_received_at_base':len(received&forwarded),
 'coverage_at_end':coverage.groupby('area').tail(1).to_dict('records')}
(root/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file() and p.suffix in ['.txt','.py','.json','.csv','.aer'] and p.name!='manifest.json'}
(root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False,indent=2))
