"""Resume the frozen test plan after an interrupted desktop turn."""
import concurrent.futures
import datetime
import json
from run_experiment import ROOT, episode

archive=ROOT/'interrupted_runs'
archive.mkdir(exist_ok=True)
tasks=[]
for seed in range(800001,800031):
    for stage in ['initial','c1','c2','c3']:
        name=f'test_{stage}_{seed}'
        folder=ROOT/'runs'/name
        if (folder/'metrics.json').exists():
            continue
        if folder.exists():
            destination=archive/(name+'_'+datetime.datetime.now().strftime('%Y%m%dT%H%M%S'))
            assert folder.resolve().is_relative_to((ROOT/'runs').resolve())
            assert destination.resolve().is_relative_to(archive.resolve())
            folder.rename(destination)
            (destination/'interruption.json').write_text(json.dumps({
                'status':'interrupted_before_metrics','retry_same_seed':seed,
                'note':'No simulation process survived the desktop turn interruption; excluded from completed-run statistics.'},indent=2))
        q=None if stage=='initial' else ROOT/'checkpoints'/f'chain{stage[1:]}_round030.txt'
        tasks.append((name,seed,q))
print(f'Resuming {len(tasks)} incomplete evaluations',flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    jobs=[pool.submit(episode,name,seed,q,replay=seed==800001) for name,seed,q in tasks]
    for job in concurrent.futures.as_completed(jobs):job.result()
