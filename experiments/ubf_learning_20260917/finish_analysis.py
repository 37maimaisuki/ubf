"""Audit completed evaluations while the fixed test batch is still running."""
import time
from audit_results import ROOT, audit, analyze

checked=set()
while True:
    completed=sorted(p for p in (ROOT/'runs').glob('test_*') if (p/'metrics.json').exists())
    for folder in completed:
        if folder.name not in checked:
            audit(folder)
            checked.add(folder.name)
    print(f'Completed and independently audited evaluations: {len(checked)}/120',flush=True)
    if len(checked)==120:
        analyze()
        break
    time.sleep(20)
