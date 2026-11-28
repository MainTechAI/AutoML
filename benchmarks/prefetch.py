"""Download every task in a job list into the OpenML cache (run once on a login node before submitting)."""
import sys

import openml

for tid in sorted({int(line.split()[1]) for line in open(sys.argv[1]) if line.strip()}):
    task = openml.tasks.get_task(tid, download_splits=True, download_data=True, download_qualities=False,
                                 download_features_meta_data=False)
    task.get_dataset().get_data(target=task.target_name)
    print(tid, task.get_dataset().name, flush=True)
