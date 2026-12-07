# 07 Adding DADA-2000 and CAP crash data to the Vietnamese fine-tune (28 Nov 2026, commit `10a056e`)

**Idea.** Continue the A+ VN fine-tune (`AplusVN_alert`, from the A+ model) with 1,028 foreign crash clips that have official event/alert times: DADA-2000 (541 clips) and CAP (487 clips). The resulting run is `AplusVN_all`. Its init is the A+ VN checkpoint, so it is a continuation, not a restart.

| | A+ VN (`alert`) | + DADA/CAP (`all`) | stage 3 (`more`) |
|---|---|---|---|
| VN val mAP | 0.7449 | 0.7254 | 0.7231 |
| VN val false-alarm clips @0.9 | 26% | 43% | 48% |
| Nexar val mAP | 0.9267 | 0.9260 | 0.9132 |
| VN test crash-vs-normal AP (9 vs 225) | 0.8298 | 0.8561 | 0.8400 |
| VN test crash-or-near-miss-vs-normal AP (83 vs 225) | 0.8572 | 0.8388 | 0.8403 |
| VN test false alerts per hour (warn level) | 104.35 | 147.31 | 149.36 |
| VN test near-miss alert rate | 0.757 | 0.811 | 0.797 |

**Reading.** The commit message and the owner's judgement is "+DADA/CAP and stage 3 worse". The numbers agree on val mAP, false alarms and the near-miss AP. They do not agree on one metric: crash-vs-normal AP on the 9 test crashes went up for `all`. With 9 positives that number is very noisy. The Vietnamese results are not better in the sense that matters for a driver (more false alerts per hour).

Context: the iOS app kept a separate "A+ VN + DADA/CAP" picker entry with higher thresholds (0.98 / 0.985) next to the A+ VN default.

**Source.** `eval/results/fcw/overnight_2026-11-28/{AplusVN_alert,AplusVN_all,AplusVN_more}.json` and `*_vntest.json`, commit `10a056e` (private repo; read from git). `docs/research/aplusvn_v2_evidence_2026-12-05.md` identifies `AplusVN_all` as the DADA/CAP mix. "Stage 3 = `more`" is my reading of the commit message and is unverified.

**Scripts.** `vnrun_box.py`, `vnrun2_box.py`, `chainVN_box.sh` (box scripts; need the private caches).
