# 04 Vietnam fine-tune of h3n, "vn_h3n" (18 Nov 2026)

**Idea.** Fine-tune the 3-second-horizon student (experiment 03) on Vietnamese clips.

| | Before | After |
|---|---|---|
| VN held-out crash vs normal AP | 0.411 | 0.734 |
| VN val mAP | 0.676 | 0.694 (epoch 3 kept) |
| Nexar all AP | 0.878 | 0.871 |

False alarms (4 models on 31 crashes, 338 near-misses, 450 normal 10 s Vietnamese clips, `vn_compare.py`):

| Setting | Normal clips warned | Warnings per hour | Crashes warned | Median lead |
|---|---|---|---|---|
| Phone model @0.90, 1 window | 21% | 117 | 81% | 0.63 s |
| vn_h3n @0.90, 2 windows | 22% | 119 | 77% | 0.73 s |
| Phone model @0.70 | 27% | 178 | 87% | 1.27 s |
| vn_h3n @0.70 | 45% | 376 | 94% | 2.13 s |

At threshold 0.9 and a single window, vn_h3n falsely warned 41% of normal VN clips (same source file). The 45% in the task note is the 0.7 operating point.

**Reading.** At equal false-alarm rates the two models warn equally early; the 3-second training mostly moved the operating point. The AP gain 0.411 -> 0.734 is real but the baseline is the model before any Vietnamese data, so it mostly shows that Vietnamese data helps, not that the horizon helps.

**Source.** `docs/recap/main-session.md` sections 3.7 and 13.3 (private repo). The VN clips are third-party videos and are not included here.

**Scripts.** `vn_finetune.py`, `vn_compare.py`. They need the private clip cache.
