# 03 3-second danger horizon, "h3n" (17-18 Nov 2026)

**Idea.** Move the positive label from 1.5 s before the crash to 3 s before, so the student warns earlier. `h3n` is the Nexar-only run (`--nexar-only`, commit `39d3ef6`); an earlier mixed-data run `h3` made val scores fall and was stopped.

Nexar validation, warning threshold 0.9:

| | Warning lead | Warned >= 2.5 s ahead | Normal clips falsely warned | mAP (old labels) |
|---|---|---|---|---|
| Start (`student_vits_kd`) | 1.37 s | 19% | 13% | 0.9335 |
| h3n epoch 3 (kept) | 2.37 s | 45% | 31% | 0.9362 |
| h3n epoch 5 | 2.24 s | 43% | 27% | not recorded |

Official Nexar test: h3n public mAP 0.889, private 0.877, false alarms at 80% recall 15.6%. The old student: public 0.889, 13.4%. So the AP did not move; the lead time went up by 1 s and the false alarms more than doubled at the same threshold.

Note on two "false alarm" numbers: 13% to 31% is the share of normal validation clips that fire at threshold 0.9; 13.4% / 15.6% is the false-alarm rate at 80% recall on the official test. They are different measures.

Cause suspected in the source: the training flag `--kd-pos-floor 0.9` overrides the teacher's calibrated timing (not tested).

**Source.** `docs/recap/main-session.md` sections 3.7 and 3.3; `docs/fcw_evolution.md` row "7 h3n" (private repo).

**Script.** `extra_kd.py` (extra data, BADAS-Open teacher scoring, `train_full`). The BADAS-Open code is imported from a separate checkout at run time, not copied.
