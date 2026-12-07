# collision-negative-experiments

Seven small experiments from a dashcam forward-collision-warning project that did not pay off, each with its real number, the script that ran it and a short results note. They cover pixel-level self-supervised pretraining, openpilot ego inputs, a 3-second label horizon, a Vietnamese fine-tune of that model, zero-shot motorbike and forklift clips, a joint 3D world-model fusion, and adding DADA-2000 and CAP crash data. The base model is a 22M-parameter ViT-S video student distilled from BADAS-Open and scored on the Nexar collision benchmark. This repo is a record of what failed and why; the scripts are reference extractions that need private data and a GPU, while the summary chart regenerates from `results/results.json` on a laptop.

## Demo

<!-- inline-videos -->
**Full video (mp4, 12 scenes, about 25 s)** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/376229dc-f1d3-4d4a-98aa-cad0da17c4f6


[Full video (mp4, 12 scenes, about 25 s)](media/demo.mp4) and the static [summary chart](media/summary.png). The video is a bar-chart animation of the numbers in the table below; there is no dashcam footage.

## Results

Every row compares a variant with the reference it was measured against in the source file. Bars in the video start at zero.

| # | Experiment | Metric | Reference | Variant | Verdict |
|---|---|---|---|---|---|
| 1 | Pixel SSL pretraining[^1] | Nexar val mAP | 0.9335 (distilled student, best) | 0.859 (epoch 5, stopped) | no gain at this scale, run unfinished |
| 2 | openpilot ego inputs, full fine-tune[^2] | official test all AP | 0.8913 | 0.8956 | +0.0044, 95% CI -0.0045 to +0.0140, not significant |
| 3 | 3-second horizon (h3n)[^3] | normal val clips falsely warned @0.9 | 13% | 31% | warns 2.37 s ahead instead of 1.37 s; public mAP 0.889 vs 0.889 |
| 4 | Vietnamese fine-tune of h3n[^4] | VN held-out crash-vs-normal AP | 0.411 | 0.734 | better AP; 45% of normal VN clips warned @0.7 (41% @0.9) |
| 5a | Zero-shot forklift[^5] | AP, synthetic warehouse | 0.944 (BADAS-Open) | 0.981 (student kd) | promising, synthetic data |
| 5b | Zero-shot motorbike[^5] | AP, MOTOR clips | 0.115 (BADAS-Open) | 0.149 (student kd) | not usable; weaving AUC 0.24-0.36 |
| 6 | Student + frozen 3D world model (joint3d)[^6] | official public / private mAP | 0.9069 / 0.8997 (original student) | 0.8919 / 0.8882 | worse; same-weights ablation 0.8970 / 0.8961 |
| 7 | + DADA-2000 and CAP in the VN fine-tune[^7] | VN val mAP | 0.7449 | 0.7254 | worse; false alerts 104 -> 147 per hour |

Two baselines exist for experiment 6 in two files: the summary compares to the original student, the report to the same weights with the world branch switched off. Both are shown in `experiments/06_joint_3d_world_model/results.md`. For experiment 7, crash-vs-normal AP on the 9 test crashes rose from 0.830 to 0.856 while the other VN metrics fell; with 9 positives that is noise-level.

[^1]: Private source repo, `docs/recap/main-session.md` section 3.6; `docs/fcw_evolution.md`.
[^2]: `docs/recap/main-session.md` section 3.4 (commits `0446fa5`, `5064b02`).
[^3]: `docs/recap/main-session.md` sections 3.7 and 3.3; `docs/fcw_evolution.md`.
[^4]: `docs/recap/main-session.md` sections 3.7 and 13.3.
[^5]: `docs/recap/main-session.md` section 13.5 (commit `4ddf2be`).
[^6]: `docs/SUMMARY_2026-11-28.md`; `eval/results/fcw/report_joint3d.md` (commit `bd9e3eb`).
[^7]: `eval/results/fcw/overnight_2026-11-28/*.json` (commit `10a056e`).

## What worked and what failed

Worked, partly:
- A 3-second label horizon moved the warning 1 s earlier (1.37 s to 2.37 s at threshold 0.9).
- Vietnamese data raised the Vietnamese held-out AP from 0.411 to 0.734.
- A student distilled from BADAS-Open transferred to synthetic forklift clips (AP 0.981, 7% of normal clips warned).

Failed:
- Pixel pretraining on 9.8k clips was behind the distilled student at every epoch it ran. It was stopped after 5 of 10 epochs, so "useless" is not proven.
- openpilot ego inputs did not give a significant gain on the official test.
- The 3-second horizon did not improve AP and more than doubled false alarms at the same threshold. In the Vietnamese comparison, equal false-alarm rates gave equal lead time: the training moved the operating point, not the model.
- Motorbike clips: the models score close to chance, and below chance when the rider weaves through traffic.
- Fusing 3D world-model tokens made the official score worse than the same weights without them.
- Adding DADA-2000 and CAP lowered Vietnamese validation mAP and raised false alerts per hour.

## How it works

```mermaid
flowchart LR
    A[Nexar clips + BADAS-Open teacher] --> B[ViT-S student, 16 frames at 8 fps]
    B --> C1[01 SSL init]
    B --> C2[02 + ego inputs]
    B --> C3[03 3 s labels] --> C4[04 + Vietnamese clips]
    B --> C5[05 zero-shot other vehicles]
    B --> C6[06 + 3D world tokens]
    B --> C7[07 + DADA / CAP crashes]
    C1 & C2 & C3 & C4 & C5 & C6 & C7 --> R[results/results.json] --> V[chart + video]
```

`results/results.json` holds each number once, with its source. `scripts/summary_lib.py` draws bars (grey reference, blue if better, red if worse, direction set per metric). `scripts/plot_summary.py` writes the static chart and `scripts/make_video.py` the animation.

## How to run

The chart and video need only Python with matplotlib and numpy, and ffmpeg for the video. These commands were run from a clean shell (`env -i` with a PATH holding Python 3.11 with `requirements.txt` installed, and ffmpeg):

```bash
pip install -r requirements.txt
./scripts/smoke_test.sh                 # synthetic self-test, then regenerates media/summary.png
python scripts/make_video.py            # media/demo.mp4
ffmpeg -y -i media/demo.mp4 -vf "fps=8,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse" media/demo.gif
```

The experiment scripts under `experiments/*/` are not runnable from this repo alone. They need the Nexar clips, BADAS-Open and VideoMAE-V2 code in separate checkouts, private Vietnamese clip caches, and a GPU runtime (they use Colab-style paths such as `/content/...`). `common/fcw_student.py` is the student model they import. Treat them as readable reference.

## Checkpoints

No weights are published. The student checkpoints were derived from Nexar data under its licence and, for some, from Vietnamese third-party videos; `release/CHECKPOINTS.md` is not provided. Weights: not published.

## Data and licences

See `NOTICE.md`. In short:
- Nexar collision prediction dataset: Nexar Open Data License. Citation: Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction. No Nexar video is included.
- Teacher: BADAS-Open, Apache-2.0.
- DADA-2000: licence not stated on its page (unverified). CAP (MM-AU): CC BY-NC 4.0 (per the dataset page, unverified here). No clips included.
- MOTOR: CC BY-NC (per the source note). NVIDIA PhysicalAI SDG-Warehouse and CycleCrash: licence not checked (unverified).
- Vietnamese clips: third-party public videos, not included; only aggregate numbers are published.

## Limitations

- Numbers come from the project's own notes and result files. The commit hashes, the experiment 6 report and the experiment 7 result files were re-opened from git for this repo; the other numbers are read from the recap documents of the private source repo.
- Different experiments use different test sets (Nexar validation, official Nexar test, a small Vietnamese set of 9 crashes, 74 near-misses and 225 normal clips), so panels in the chart are not comparable with each other.
- Single runs, no seeds. Only experiment 2 and 6 have confidence intervals.
- "Stage 3" in experiment 7 is my reading of a commit message (unverified).
- Not measured: false alerts per hour for experiments 1 to 6, the AP chance level for the motorbike set.

## Citation

- BADAS: Nexar, "BADAS" (arXiv 2510.14876) and BADAS-2.0 (arXiv 2604.05767), as cited in the source notes.
- VideoMAE V2 (Wang et al., CVPR 2023), the ViT-S backbone family (OpenGVLab).
- openpilot (comma.ai, MIT) driving vision model, used for ego inputs in experiment 2.
- DADA-2000 (Fang et al.) and MM-AU / CAP-DATA (CVPR 2024).
- GaussianFormer / GaussianWorld, the 3D occupancy model family behind experiment 6.
