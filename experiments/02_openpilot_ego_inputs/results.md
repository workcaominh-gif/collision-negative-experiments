# 02 openpilot ego inputs for the collision student (16 Nov 2026, commits `0446fa5`, `5064b02`)

**Idea.** Feed the video student the driving-model outputs of openpilot (lead distance, own speed, lane confidence, turn rate, acceleration) next to the frames.

**Speed check first.** openpilot was run on 3,594 clips. AUC of each input alone (training windows / official test): lead distance 0.71 / 0.66, own speed 0.66 / 0.65. Speed is a moderate shortcut risk, so the new inputs were hidden 30% of the time in training.

**Heads on the frozen student** (68,323 windows):

| Head | Public mAP | Private mAP |
|---|---|---|
| Video only | 0.8997 | 0.8909 |
| Video + ego | 0.9017 | 0.8918 |
| Ego only | 0.737 | 0.627 |

**Full fine-tune with ego inputs** (20 epochs in 2 runs), official Nexar test:

| | Saved student | + openpilot inputs |
|---|---|---|
| Public mAP | 0.8926 | 0.8940 |
| Private mAP | 0.8858 | 0.8951 |
| All AP | 0.8913 | 0.8956 |
| False alarms at 80% recall | 15.2% | 14.7% |

Paired bootstrap on all AP: +0.0044, 95% interval -0.0045 to +0.0140, P(better) 81%. Not significant.

Note: the same file also has a BADAS-format table with a row "+ openpilot ego inputs" at mAP 0.895 against 0.889 for the plain distilled student; that is a different run of the same idea, and also inside the noise.

**Source.** `docs/recap/main-session.md` sections 3.3 and 3.4 (private repo).

**Script.** `ego_inputs.py` (extract, speedcheck, features, train, finetune). The openpilot vision model is downloaded by URL from the openpilot repo at run time (MIT); no openpilot code is copied.
