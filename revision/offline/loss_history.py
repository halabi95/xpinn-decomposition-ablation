#!/usr/bin/env python3
"""Total training loss as logged every 20,000 epochs, from each run's job.o.
usage (from sr_revision/):  python3 offline/loss_history.py RESULTS [RESULTS ...] > loss_history.csv
Columns: tag, epoch, loss. Runs without a log are skipped."""
import sys, os, re, glob
pat = re.compile(r'Ep\s+(\d+)/(\d+)\s*\|\s*L:\s*([0-9.eE+\-]+)')
print('tag,epoch,loss')
for results in sys.argv[1:]:
    for log in sorted(glob.glob(os.path.join(results, '*', 'job.o'))):
        tag = os.path.basename(os.path.dirname(log))
        for line in open(log, errors='replace'):
            m = pat.search(line)
            if m: print(f'{tag},{m.group(1)},{m.group(3)}')
