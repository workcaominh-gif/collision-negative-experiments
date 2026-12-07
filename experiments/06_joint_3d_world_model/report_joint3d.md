# Joint ViT-S student + own 3D world model (frozen, v1) -> collision risk: official test, scored once

| model | public mAP | private mAP | all mAP | all AP | AUC |
|---|---|---|---|---|---|
| joint (student + 3D world tokens) | 0.8919 | 0.8882 | 0.8895 | 0.8900 | 0.9033 |
| student alone (same fine-tuned weights, world branch off) | 0.8970 | 0.8961 | 0.8965 | 0.8989 | 0.9037 |

Paired bootstrap, joint minus student alone (same weights): public -0.0051 [-0.0127,+0.0022]; private -0.0079 [-0.0180,+0.0009]; all_mAP -0.0070 [-0.0136,-0.0002]; all_AP -0.0089 [-0.0170,-0.0011]; AUC -0.0004 [-0.0014,+0.0007]
Decisions changed by the world branch: 2.4% of test clips (p>0.5).
