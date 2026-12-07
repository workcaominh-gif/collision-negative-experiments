#!/bin/bash
# waits for the world-token extraction, then trains ~190 min on GPU1 (val every 30 min -> /content/jobs/fcw_joint3d.log), then the official test once.
source /content/jobs/wmB/env.sh; cd /content/fcwx
while [ ! -f /dev/shm/fcw_wm3d/train_0.pkl ] || [ ! -f /dev/shm/fcw_wm3d/train_1.pkl ] || [ ! -f /dev/shm/fcw_wm3d/train_2.pkl ]; do sleep 10; done
export CUDA_VISIBLE_DEVICES=1
/content/venv_gw/bin/python -W ignore fcw_joint3d.py train --out /dev/shm/joint3d --minutes ${MIN:-190} --batch 16 --resume >> /content/jobs/fcw_joint3d.stdout 2>&1 || /content/venv_gw/bin/python -W ignore fcw_joint3d.py train --out /dev/shm/joint3d --minutes ${MIN:-190} --batch 16 --cp --resume >> /content/jobs/fcw_joint3d.stdout 2>&1
[ -f /dev/shm/joint3d/TRAIN_DONE.json ] && /content/venv_gw/bin/python -W ignore fcw_joint3d.py test --out /dev/shm/joint3d >> /content/jobs/fcw_joint3d.stdout 2>&1
