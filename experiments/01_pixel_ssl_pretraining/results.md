# 01 Pixel-level self-supervised pretraining (16-17 Nov 2026)

**Idea.** Pretrain the ViT-S video student with a masked-autoencoder objective on 9,775 dashcam clips before the supervised collision training, instead of starting from the Kinetics-710 (K710) checkpoint.

**What ran.** VideoMAE-style masked autoencoder from K710, 90% tube masking, batch 64, 21,152 steps in 3 runs of 52-58 minutes. Held-out reconstruction loss 0.98 -> 0.80 (step 7,300) -> 0.765 -> 0.756. Then `train_full` (in `../03_three_second_horizon_h3n/extra_kd.py`) from that initialisation, planned for 10 epochs.

| Epoch | Val mAP | AUC |
|---|---|---|
| 1 | 0.788 | 0.860 |
| 2 | 0.812 | 0.897 |
| 3 | 0.853 | 0.910 |
| 4 | 0.841 | 0.904 |
| 5 | 0.859 | 0.911 |

The distilled student without SSL had val mAP 0.872 at epoch 2 and 0.9335 at its best. The SSL run was stopped at epoch 5.

**Why it stopped.** 9.8k clips is about 0.4% of the SSL pool of the BADAS-2.0 paper, and more than 80% of the data was not Nexar while the selection was on Nexar. The source note says: at this scale SSL is not the lever; not proven useless, since the run did not finish.

**Source.** `docs/recap/main-session.md` section 3.6 and `docs/fcw_evolution.md` row "6 SSL" (private repo). The note says "stopped: val 0.859, no gain at our scale".

**Script.** `fcw_ssl.py` (pretraining, export check, distillation). Needs the Nexar clips, a K710 VideoMAE-V2 ViT-S checkpoint and `../../common/fcw_student.py`. Reference extraction: it was written for a Colab runtime and will not run without that data.
