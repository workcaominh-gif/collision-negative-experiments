# 06 Student + frozen 3D world model, "joint3d" (27 Nov 2026, commit `bd9e3eb`)

**Idea.** Give the ViT-S collision student 279 tokens from our own camera-only 3D occupancy world model (BEV map slices, path points, corridor cells, brake logit) through cross-attention. The world model is frozen; the student, fusion and head train together on Nexar labels. The fusion starts as an exact copy of the student (zero-initialised output).

Official Nexar test, scored once (`report_joint3d.md`):

| Model | Public mAP | Private mAP | All AP | AUC |
|---|---|---|---|---|
| Joint (student + 3D tokens) | 0.8919 | 0.8882 | 0.8900 | 0.9033 |
| Same fine-tuned weights, world branch off | 0.8970 | 0.8961 | 0.8989 | 0.9037 |
| Original student (`SUMMARY_2026-11-28.md`) | 0.9069 | 0.8997 | 0.9031 (all mAP) | 0.9073 |

Paired bootstrap, joint minus same-weights student: public -0.0051 [-0.0127, +0.0022]; private -0.0079 [-0.0180, +0.0009]; all AP -0.0089 [-0.0170, -0.0011]. The world branch changed the decision on 2.4% of test clips.

**Two baselines, two files.** The summary file compares against the original student (0.9069 / 0.8997). The report file compares against the same weights with the world branch switched off (0.8970 / 0.8961), which is the fair ablation. Both say the joint model is worse. The summary table rounds the joint numbers to 0.892 / 0.888.

Related, from git log: "pose-free world-model features on Nexar, heads (a)/(c), verdict: no gain" (commit `e93426a`).

**Source.** `docs/SUMMARY_2026-11-28.md` section 1; `eval/results/fcw/report_joint3d.md` and `.json` (copied here). Private repo.

**Scripts.** `fcw_joint3d.py`, `wm3d_extract.py`, `run_joint3d.sh`. `wm3d_extract.py` needs the private world-model checkpoints and a GaussianWorld checkout (third-party; licence not checked here, so it is linked, not copied). Not runnable without them.
