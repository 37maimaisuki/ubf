"""Run native AFSIM episodes; original core trains only between mission endpoints."""
from pathlib import Path
import argparse, concurrent.futures, csv, hashlib, json, os, random, re, shutil, subprocess, time

ROOT=Path(__file__).resolve().parent
MISSION=ROOT.parents[1]/'afsim-2.9.0-win64/bin/mission.exe'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def episode(name, seed, q=None, train=False, exploration_seed=1, epsilon=0, forced=-1, replay=False):
    folder=ROOT/'runs'/name
    folder.mkdir(parents=True,exist_ok=False)
    for asset in ['platforms.txt','controller.txt','ubf_model.xml','route_policy.xml','layout.json','initial_positions.csv']:
        shutil.copy2(ROOT/asset,folder/asset)
    scenario=(ROOT/'scenario.txt').read_text(encoding='utf-8')
    scenario=re.sub(r'random_seed \d+',f'random_seed {seed}',scenario)
    rng=random.Random(seed)
    scenario=re.sub(r'gRolls.PushBack\([\d.]+\);',lambda _:f'gRolls.PushBack({rng.random():.15f});',scenario)
    if not replay:
        scenario=re.sub(r'event_pipe\n.*?end_event_pipe\n','',scenario,flags=re.S)
    (folder/'scenario.txt').write_text(scenario,encoding='utf-8')
    (folder/'learning_config.txt').write_text(f'{int(train)} {exploration_seed} {epsilon} {forced}\n')
    if q is not None:
        shutil.copy2(q,folder/'q_table.txt')
    else:
        (folder/'q_table.txt').write_text('')
    before=digest(folder/'q_table.txt')
    shutil.copy2(folder/'q_table.txt',folder/'q_before.txt')
    env=dict(os.environ,WSF_PLUGIN_PATH=str(ROOT/'plugin'))
    started=time.monotonic()
    with (folder/'run.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([str(MISSION),'scenario.txt'],cwd=folder,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240)
    if result.returncode or not (folder/'learning_result.csv').exists():
        raise RuntimeError(f'AFSIM failed: {folder}; '+(folder/'run.log').read_text(errors='replace')[-1500:])
    with (folder/'learning_result.csv').open() as f:
        metrics=next(csv.DictReader(f))
    for k in ['duration_s','reward','penalty_m']:metrics[k]=float(metrics[k])
    for k in ['targets','survivors','risk_entries','training']:metrics[k]=int(metrics[k])
    metrics.update(run=name,seed=seed,exploration_seed=exploration_seed,forced=forced,
                   complete=metrics['targets']==3,losses=20-metrics['survivors'],
                   wall_seconds=round(time.monotonic()-started,3),q_before_sha256=before,q_after_sha256=digest(folder/'q_table.txt'))
    assert train or before==metrics['q_after_sha256'], 'Evaluation modified learned parameters'
    events=list(csv.DictReader((folder/'events.csv').open(encoding='utf-8-sig')))
    counts={kind:sum(r['event']==kind for r in events) for kind in ['RISK_ENTRY','DESTROYED','TARGET_COMPLETE','OBSTACLE_COLLISION']}
    assert metrics['risk_entries']==counts['RISK_ENTRY']
    assert metrics['losses']==counts['DESTROYED']
    assert metrics['targets']==counts['TARGET_COMPLETE']
    assert all(float(r['detail'].split('slant_m=')[1])<=200 for r in events if r['event']=='TARGET_COMPLETE')
    metrics['obstacle_collisions']=counts['OBSTACLE_COLLISION']
    metrics['actions_sha256']=digest(folder/'execution.csv')
    metrics['trajectory_sha256']=digest(folder/'trajectory.csv')
    (folder/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps({k:metrics[k] for k in ['run','policy','duration_s','losses','risk_entries','reward','wall_seconds']},ensure_ascii=False),flush=True)
    return metrics

def train_chain(chain, rounds):
    q=None
    for index in range(1,rounds+1):
        eps=0.3 if index<=rounds*0.7 else 0.1
        result=episode(f'train_c{chain}_{index:03d}',100000+chain*1000+index,q,True,
                       exploration_seed=700000+chain*1000+index,epsilon=eps)
        q=ROOT/'runs'/result['run']/'q_table.txt'
        if index in [5,10,20,rounds]:
            shutil.copy2(q,ROOT/'checkpoints'/f'chain{chain}_round{index:03d}.txt')
    return q

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['pilot','train','evaluate'])
    parser.add_argument('--rounds',type=int,default=30)
    args=parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        if args.mode=='pilot':
            jobs=[pool.submit(episode,f'pilot_p{p}',90001,forced=p,replay=p==0) for p in range(3)]
        elif args.mode=='train':
            jobs=[pool.submit(train_chain,c,args.rounds) for c in range(1,4)]
        else:
            jobs=[]
            for seed in range(800001,800031):
                jobs.append(pool.submit(episode,f'test_initial_{seed}',seed,replay=seed==800001))
                for chain in range(1,4):
                    q=ROOT/'checkpoints'/f'chain{chain}_round{args.rounds:03d}.txt'
                    jobs.append(pool.submit(episode,f'test_c{chain}_{seed}',seed,q,replay=seed==800001))
        for job in concurrent.futures.as_completed(jobs):job.result()

if __name__=='__main__':main()
