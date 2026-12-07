# 05 Zero-shot check on motorbike and forklift clips (17-18 Nov 2026, commit `4ddf2be`)

**Idea.** Check whether BADAS-Open and our students, trained on car dashcams, warn on other vehicle types without retraining.

Data (downloaded on a Colab runtime only): MOTOR (IIIT-H, CC BY-NC), 160 clips with front and helmet views; NVIDIA PhysicalAI SDG-Warehouse (synthetic, fixed cameras), 100 forklift-person near-misses and 28 box pickups; CycleCrash, 22 of 172 clips usable.

| Set | Model | AP | AUC | Event warned @0.9 | Normal warned @0.9 |
|---|---|---|---|---|---|
| Forklift | BADAS-Open | 0.944 | 0.843 | 17% | 0% |
| Forklift | student `kd` | 0.981 | 0.931 | 72% | 7% |
| Forklift | `h3n` | 0.976 | 0.915 | 86% | 14% |
| Motorbike | BADAS-Open | 0.115 | 0.697 | 95% | 51% |
| Motorbike | student `kd` | 0.149 | 0.734 | 80% | 47% |
| Motorbike | `h3n` | 0.131 | 0.726 | 100% | 68% |

Motorbikes by situation: going straight AUC 0.92-0.94; weaving through traffic AUC 0.24-0.36, worse than chance. The AP chance level (clip prevalence) for the motorbike set is not stated in the source: not measured here.

**Verdict in the source.** Forklift / fixed-camera direction looks promising (caveat: synthetic data, scene confound). Motorbikes need their own data.

**Source.** `docs/recap/main-session.md` section 13.5 (private repo).

**Script.** `xdomain.py`. Needs the three datasets (not included; the YouTube section of CycleCrash is fetched with yt-dlp by the script).
