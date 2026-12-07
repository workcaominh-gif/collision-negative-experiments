"""More training data for the FCW student: real crash labels (CAP-DATA via the CrashChat mirror) + BADAS-Open soft labels.

Why: a student taught only by BADAS-Open (Nexar test public/private mAP 0.908/0.900) cannot pass its teacher, and
BADAS-2.0-Flash-Lite (0.933) was trained on 178k labelled videos. CAP-DATA crash clips come with the crash start time,
so their windows carry REAL labels; BADAS-Open's scores are added as soft targets (the student_vits_kd recipe) and
used to drop crashes the teacher barely reacts to (most likely crashes that do not involve the camera car, which BADAS
calls the main source of false alarms). D2-City clips (normal driving, China) are extra "no" windows.

  python extra_kd.py rows    --extra /content/extra --out OUT/extra          # rows.json from CrashChat labels + local files
  python extra_kd.py cache   --out OUT/extra --cache /content/clips224       # the student's 224 px frame cache (xtrain_*)
  python extra_kd.py teacher --out OUT/extra --cache /content/clips224       # BADAS-Open per window, resumable, 50-min cap
  python extra_kd.py train   --out OUT/extra --drive OUT --cache /content/clips224 --data /content/nexar

Labels: a crash clip is cached as 5 s (40 frames at 8 fps) ending at the crash start, exactly like a Nexar collision
clip ending at its event, so fcw_student._plan gives "yes" to windows ending within 1.5 s before the crash and "no"
2.5 s or more before it. CrashChat's own Nexar clips are never used (they overlap the official test).
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/content")
import fcw_student as S  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rows(a):
    lab_dir = Path(a.extra) / "crashchat" / "labels_repo" / "data"
    local = {os.path.basename(p): p for p in glob.glob(f"{a.extra}/crashchat/**/*.mp4", recursive=True)}
    crash, normal = {}, set()
    for p in sorted(lab_dir.glob("*_crash_localization_*.json")):
        for d in json.load(open(p)):
            name = os.path.basename(d["video"][0])
            m = re.match(r"\s*([\d.]+)\s*-\s*([\d.]+)", d["conversations"][1]["value"])
            if m and d.get("source", "") != "Nexar" and not name.startswith("nexar"):
                crash[name] = (float(m.group(1)), float(m.group(2)), d.get("source", ""))
    for p in sorted(lab_dir.glob("*_crash_recognition_*.json")):
        for d in json.load(open(p)):
            name = os.path.basename(d["video"][0])
            if d["conversations"][1]["value"].strip().lower().startswith("no") and "d2city" in name.lower():
                normal.add(name)
    old = _rows(a) if (Path(a.out) / "rows.json").exists() else []
    have = {(r["id"], r["index"]) for r in old}
    out = list(old)  # rows accumulate over download chunks (raw videos of earlier chunks may be deleted by now)
    for name, (start, end, src) in sorted(crash.items()):
        if (Path(name).stem, 0) in have:
            continue
        if name in local and start >= 2.0 + 0.3:  # room for a full 16-frame window before the crash
            out.append(dict(id=Path(name).stem, index=0, path=local[name], label=1, split="xtrain", end=start, n=S.T_TRAIN,
                            alert=None, source=src, crash_end=end))
    for name in sorted(normal):
        if name in local and (Path(name).stem, 0) not in have:
            for index in range(2):
                out.append(dict(id=Path(name).stem, index=index, path=local[name], label=0, split="xtrain",
                                end=("window", index, 2), n=S.T_TRAIN, alert=None, source="D2City"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "rows.json").write_text(json.dumps(out))
    log(f"crash labels {len(crash)}, normal D2-City {len(normal)}, local mp4 {len(local)}; rows: "
        f"{sum(r['label'] == 1 for r in out)} crash clips, {sum(r['label'] == 0 for r in out)} normal windows")


def add_normal(a):
    """Normal-driving videos in --folder (BDD100K etc.): --windows clips per video, every window "no"."""
    old = _rows(a) if (Path(a.out) / "rows.json").exists() else []
    have = {(r["id"], r["index"]) for r in old}
    vids = sorted(glob.glob(f"{a.folder}/**/*.mp4", recursive=True) + glob.glob(f"{a.folder}/**/*.mov", recursive=True))
    new = [dict(id=f"{a.prefix}{Path(p).stem}", index=i, path=p, label=0, split="xtrain", end=("window", i, a.windows),
                n=S.T_TRAIN, alert=None, source=a.prefix.strip("_")) for p in vids for i in range(a.windows)
           if (f"{a.prefix}{Path(p).stem}", i) not in have]
    (Path(a.out) / "rows.json").write_text(json.dumps(old + new))
    log(f"{len(vids)} videos in {a.folder}: {len(new)} new normal rows; rows total {len(old) + len(new)}")


def purge(a):
    """Delete raw videos whose every row is cached and, for crash rows, scored by the teacher."""
    peak = merged(a.out, "teacher_peak_xtrain")
    by_path = {}
    for r in _rows(a):
        done = (Path(a.cache) / f"xtrain_{r['id']}_{r['index']}.json").exists() and (r["label"] == 0 or f"{r['id']}|{r['index']}" in peak)
        by_path[r["path"]] = by_path.get(r["path"], True) and done
    gone = 0
    for p, ok in by_path.items():
        if ok and os.path.exists(p):
            os.remove(p); gone += 1
    log(f"deleted {gone} raw videos; kept {sum(1 for p, ok in by_path.items() if not ok and os.path.exists(p))} still needed")


def merged(out, stem):
    """{key: value} from <stem>.json and every shard file <stem>.s<k>.json in the folder."""
    d = {}
    for p in sorted(Path(out).glob(f"{stem}*.json")):
        d.update(json.loads(p.read_text()))
    return d


def _rows(a):
    out = json.loads((Path(a.out) / "rows.json").read_text())
    for r in out:
        if isinstance(r["end"], list):
            r["end"] = tuple(r["end"])
    return out


def cache(a):
    S.build_cache(_rows(a), a.cache, workers=max(2, (os.cpu_count() or 2) - 1), log=log)
    clips = S.load_cache(a.cache, "xtrain")
    log(f"cached xtrain clips: {len(clips)} ({sum(c['label'] for c in clips)} crash)")


class BatchedTeacher:
    """BADAS-Open exactly as its own predict() runs it (utils.video.load_full_video_frames at 224 px and 8 fps, the
    V-JEPA 2 processor, temperature 2.0, softmax), but "batch" windows per forward pass and only the windows we need.
    Window ending at 8 fps frame i = frames i-15..i (its sliding window reports that value at frame i+1)."""

    def __init__(self, batch=8):
        import torch
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
        sys.path.insert(0, "/content/badas")
        from badas_loader import load_badas_model
        self.m = load_badas_model()
        from utils.video import load_full_video_frames, apply_temperature_scaling  # on sys.path after the loader
        self.load, self.temp, self.torch, self.batch = load_full_video_frames, apply_temperature_scaling, torch, batch

    def frames(self, path, upto=None):
        """utils.video.load_full_video_frames(path, (224, 224), 8.0) without its per-frame seek (5-6 s per clip):
        the same source frames round(i * fps / 8), read sequentially, resized and converted the same way.
        upto: stop after 8 fps frame `upto` (the frames before it are unchanged)."""
        import cv2
        cap = cv2.VideoCapture(path)
        total, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        idx = []
        for i in range(int(round(total / fps * 8.0))):
            f = int(round(i * fps / 8.0))
            if f >= total or (upto is not None and i > upto):
                break
            idx.append(f)
        out, at, k = [], 0, 0
        while k < len(idx):
            ok, frame = cap.read()
            if not ok:
                break
            while k < len(idx) and idx[k] == at:
                out.append(cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)); k += 1
            at += 1
        cap.release()
        return np.stack(out) if out else np.empty((0, 224, 224, 3), np.uint8)

    def score(self, frames, ends):
        """ends: 8 fps frame indices (>= 15) -> {end: probability}."""
        torch, out = self.torch, {}
        ends = [i for i in sorted(set(ends)) if 15 <= i < len(frames)]
        for s in range(0, len(ends), self.batch):
            part = ends[s:s + self.batch]
            inputs = self.m.processor(videos=[np.asarray(frames[i - 15:i + 1]) for i in part], return_tensors="pt")
            x = inputs["pixel_values_videos"] if "pixel_values_videos" in inputs else list(inputs.values())[0]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                p = torch.softmax(self.temp(self.m.model(x.to(self.m.device)).float(), temperature=2.0), dim=1)[:, 1].float().cpu().numpy()
            out.update(zip(part, map(float, p)))
        return out


def teacher(a):
    """BADAS-Open (batched, see BatchedTeacher) on every cached crash clip: for each of the student's window ends the
    teacher window ending at the nearest 8 fps frame. First run: checks the batched scores against predict() on 2 clips."""
    import cv2
    out = Path(a.out)
    tag = f".s{a.shard}" if a.shards > 1 else ""
    soft_file, peak_file = out / f"teacher_soft_xtrain{tag}.json", out / f"teacher_peak_xtrain{tag}.json"
    soft = json.loads(soft_file.read_text()) if soft_file.exists() else {}
    peak = json.loads(peak_file.read_text()) if peak_file.exists() else {}
    done = merged(out, "teacher_peak_xtrain")
    by_id = {(r["id"], r["index"]): r for r in _rows(a)}
    clips = [c for c in S.load_cache(a.cache, "xtrain") if c["label"] == 1 and f"{c['id']}|{c['index']}" not in done]
    clips = [c for k, c in enumerate(clips) if k % a.shards == a.shard]
    log(f"crash clips to score (shard {a.shard}/{a.shards}): {len(clips)}")
    T = BatchedTeacher()
    for c in clips[:2]:  # the fast frame reader must give BADAS-Open's own frames
        path = by_id[(c["id"], c["index"])]["path"]
        mine, theirs = T.frames(path), T.load(video_path=path, target_size=(224, 224), target_fps=8.0)
        same = mine.shape == theirs.shape and int(np.abs(mine.astype(int) - theirs.astype(int)).max()) == 0
        log(f"frame parity {c['id']}: {mine.shape} vs {theirs.shape}, identical: {same}")
        assert mine.shape == theirs.shape, "frame reader differs from BADAS-Open's"
    if a.ref:  # BADAS-Open's own predict(): frame i of its per-frame output = the window ending at frame i - 1
        def score(path, ends):
            p = np.asarray(T.m.predict(path), dtype=float)
            return {i: float(p[i + 1]) for i in ends if 0 <= i + 1 < len(p) and np.isfinite(p[i + 1])}
    else:
        def score(path, ends):
            return T.score(T.frames(path), ends)
    if not done and clips and not a.ref:  # parity with the reference sliding-window predict()
        for c in clips[:2]:
            path = by_id[(c["id"], c["index"])]["path"]
            ref = np.asarray(T.m.predict(path), dtype=float)
            fr = T.frames(path)
            got = T.score(fr, range(15, len(fr) - 1))
            d = [abs(got[i] - ref[i + 1]) for i in got if np.isfinite(ref[i + 1])]
            log(f"parity {c['id']}: {len(d)} windows, max |batched - predict| = {max(d):.4f}")
    started = time.time()
    for k, c in enumerate(clips):
        r = by_id[(c["id"], c["index"])]
        cap = cv2.VideoCapture(r["path"]); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; cap.release()
        last = round(r["end"] * fps) / fps  # decode_rgb's last frame, in seconds
        want = {e: int(round((last + c["times"][e]) * 8.0)) for e in range(S.FRAMES - 1, c["frames"])}
        if a.few:  # only the windows ending in the last 0.5 s before the crash (every other one): enough for the
            want = {e: i for e, i in want.items() if e in (c["frames"] - 1, c["frames"] - 3, c["frames"] - 5)}  # not-our-crash filter
        got = score(r["path"], set(want.values()))
        for e, i in want.items():
            if i in got:
                soft[f"{c['id']}|{c['index']}|{e}"] = got[i]
        late = [soft.get(f"{c['id']}|{c['index']}|{e}") for e in range(S.FRAMES - 1, c["frames"]) if c["times"][e] >= -S.WINDOW]
        late = [v for v in late if v is not None]
        peak[f"{c['id']}|{c['index']}"] = max(late) if late else None
        if (k + 1) % 50 == 0 or k + 1 == len(clips):
            soft_file.write_text(json.dumps(soft)); peak_file.write_text(json.dumps(peak))
            rate = (k + 1) / (time.time() - started)
            log(f"{k + 1}/{len(clips)} crash clips, {rate:.2f}/s, {(len(clips) - k - 1) / rate / 60:.0f} min left")
        if time.time() - started > a.minutes * 60:
            soft_file.write_text(json.dumps(soft)); peak_file.write_text(json.dumps(peak))
            log(f"stopping at the {a.minutes}-minute cap; run again to resume"); return
    vals = [v for v in merged(out, "teacher_peak_xtrain").values() if v is not None]
    log(f"teacher peak in the last 1.5 s before the crash (all shards so far): median {np.median(vals):.3f}, "
        f"below {a.min_peak}: {sum(v < a.min_peak for v in vals)} of {len(vals)} (dropped as not our crash)")


def _clip_last(path, end):
    """fcw_student.decode_rgb's last source frame of a clip, in seconds (same arithmetic)."""
    import cv2
    import hashlib
    import random
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if isinstance(end, (tuple, list)):
        _, index, count = end
        rng = random.Random(int(hashlib.sha256(f"{Path(path).stem}:{index}".encode()).hexdigest()[:8], 16))
        duration = total / fps
        lo, hi = max(S.T_TRAIN / S.FPS + 0.3, index * duration / count), (index + 1) * duration / count - 0.2
        end = rng.uniform(lo, hi) if hi > lo else duration - 0.2
    last = total - 1 if end is None else max(0, min(total - 1, int(round(end * fps))))
    return last / fps


def nexar_teacher(a):
    """teacher_soft_train.json again, for when the Drive copy is out of reach: BADAS-Open (batched, identical to its
    predict()) on the windows ending 3.0, 2.75, ..., 0 s before the end of every Nexar TRAIN clip of the cache,
    keyed "video id|clip index|end frame" like the original. Written to OUT/teacher_soft_nexar.json, resumable."""
    out = Path(a.out)
    soft_file = out / "teacher_soft_nexar.json"
    soft = json.loads(soft_file.read_text()) if soft_file.exists() else {}
    split = json.loads(Path(a.split).read_text())  # {video id: train / val / test}, as for every earlier model
    rows = {(r["id"], r["index"]): r for r in S.train_rows(a.data, split) if r["split"] == "train"}
    clips = [c for c in S.load_cache(a.cache, "train") if (c["id"], c["index"]) in rows
             and f"{c['id']}|{c['index']}|{c['frames'] - 1}" not in soft]
    log(f"Nexar train clips to score: {len(clips)} (done {len({k.rsplit('|', 1)[0] for k in soft})})")
    T = BatchedTeacher()
    started = time.time()
    for k, c in enumerate(clips):
        r = rows[(c["id"], c["index"])]
        last = _clip_last(r["path"], r["end"])
        want = {e: int(round((last + c["times"][e]) * 8.0)) for e in range(c["frames"] - 1, S.FRAMES - 2, -2)
                if c["times"][e] >= -3.0 - 1e-6}
        got = T.score(T.frames(r["path"], upto=max(want.values())), set(want.values()))
        for e, i in want.items():
            if i in got:
                soft[f"{c['id']}|{c['index']}|{e}"] = got[i]
        if (k + 1) % 50 == 0 or k + 1 == len(clips):
            soft_file.write_text(json.dumps(soft))
            rate = (k + 1) / (time.time() - started)
            log(f"{k + 1}/{len(clips)} Nexar clips, {rate:.2f}/s, {(len(clips) - k - 1) / rate / 60:.0f} min left")
        if time.time() - started > a.minutes * 60:
            soft_file.write_text(json.dumps(soft)); log(f"stopping at the {a.minutes}-minute cap; run again to resume"); return
    soft_file.write_text(json.dumps(soft))
    log(f"Nexar teacher soft labels: {len(soft)} windows")


def _nexar_soft(a):
    """The original teacher_soft_train.json from Drive, else the recomputed OUT/teacher_soft_nexar.json."""
    p = Path(a.drive) / "teacher_soft_train.json"
    if not p.exists():
        p = Path(a.out) / "teacher_soft_nexar.json"
    log(f"Nexar teacher labels from {p}")
    return json.loads(p.read_text())


def train(a):
    """Continue the saved student (student_vits_kd.pt) on Nexar train + the extra clips: train_student unchanged,
    teacher soft labels on Nexar and on the extra crash windows, hard labels on the extra normal windows."""
    import torch
    out = Path(a.out)
    clips = {p: S.load_cache(a.cache, p) for p in ("train", "val", "test-public", "test-private", "xtrain")}
    peak = merged(out, "teacher_peak_xtrain")
    keep = [c for c in clips["xtrain"] if c["label"] == 0 or (peak.get(f"{c['id']}|{c['index']}") or 0) >= a.min_peak]
    log(f"extra clips kept: {len(keep)} of {len(clips['xtrain'])} ({sum(c['label'] for c in keep)} crash)")
    soft = {}
    for k, v in {**_nexar_soft(a), **merged(out, "teacher_soft_xtrain")}.items():
        i, j, e = k.split("|"); soft[(i, int(j), int(e))] = v
    log(f"teacher soft labels: {len(soft)}")
    device = torch.device("cuda")
    model = S.Student(None, code_dir="/content").to(device)
    model.load_state_dict(torch.load(Path(a.drive) / "student_vits_kd.pt", map_location=device))
    model.net.with_cp = True
    best = S.train_student(model, clips["train"] + keep, clips["val"], device, str(out), a.name, epochs=a.epochs,
                           batch=8, lr=a.lr, warmup=1, soft=soft, log=log)
    scores = S.score_test(model, clips["test-public"] + clips["test-private"], device)
    json.dump(scores, open(out / f"{a.name}_test.json", "w"))
    row = S.official(scores, a.data + "/solution.csv")
    row.update(best_epoch=best["epoch"], val_mAP=best["score"], extra_clips=len(keep))
    (out / f"report_{a.name}.json").write_text(json.dumps(row, indent=1))
    log("FINAL " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))


def ssl_index(a):
    """fcw_ssl.pretrain's cache layout (index.json + train/<key>.npy) as symlinks to every TRAINING clip of the frame
    cache: Nexar 'train' part of split.json and all extra clips. Never val/test/official test."""
    root = Path(a.ssl); (root / "train").mkdir(parents=True, exist_ok=True)
    index = {}
    for part in ("train", "xtrain"):
        for c in S.load_cache(a.cache, part):
            key = f"{c['split']}_{c['id']}_{c['index']}"
            link = root / "train" / f"{key}.npy"
            if not link.exists():
                link.symlink_to(c["array"])
            index[key] = c["frames"]
    (root / "index.json").write_text(json.dumps({"videos": index}))
    probe = root / "val_probe.npy"  # fcw_ssl's held-out reconstruction probe: the last 16 frames of each Nexar val clip
    if not probe.exists():
        val = S.load_cache(a.cache, "val")
        if val:
            np.save(probe, np.stack([np.load(c["array"], mmap_mode="r")[-S.FRAMES:] for c in val]))
    log(f"SSL windows from {len(index)} clips; probe windows: {np.load(probe, mmap_mode='r').shape[0] if probe.exists() else 0}")


def train_full(a):
    """Stage 3, from a pre-trained init (not from the old student): Nexar train + kept extra clips, real labels, teacher
    soft labels where the teacher scored the window (BCE + KL at T = 4, hard labels only for the last 25 % of steps,
    the student_vits_kd recipe), batch 8, LLRD 0.75, warm-up, cosine, flip + photometric, best epoch by Nexar val mAP.
    Resumable: checkpoint on Drive after every epoch; --stop-after ends this run after that many epochs."""
    import math
    import random
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    out, dev = Path(a.out), torch.device("cuda")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    clips = {p: S.load_cache(a.cache, p) for p in ("train", "val", "test-public", "test-private", "xtrain")}
    peak = merged(out, "teacher_peak_xtrain")
    keep = [c for c in clips["xtrain"] if c["label"] == 0 or (peak.get(f"{c['id']}|{c['index']}") or 0) >= a.min_peak]
    log(f"extra clips kept: {len(keep)} of {len(clips['xtrain'])} ({sum(c['label'] for c in keep)} crash); Nexar train {len(clips['train'])}")
    soft = {}
    for k, v in {**_nexar_soft(a), **merged(out, "teacher_soft_xtrain")}.items():
        i, j, e = k.split("|"); soft[(i, int(j), int(e))] = v
    if a.nexar_only:  # drop the extra clips: Nexar train only (the extra clips pulled Nexar val down on 17/11)
        keep = []
        log("--nexar-only: training on Nexar train clips only")
    train = clips["train"] + keep
    plan = S._plan(train)
    if a.kd_pos_floor > 0:  # positive windows: the teacher target is at least this (the label says a collision is coming)
        raised = 0
        for c, ends, y, d in plan:
            if y == 1.0:
                for e in ends:
                    key = (c["id"], c["index"], e)
                    if soft.get(key, 1.0) < a.kd_pos_floor:
                        soft[key] = a.kd_pos_floor; raised += 1
        log(f"horizon {S.WINDOW} s (no from {S.SAFE} s), cuts {S.CUTS}; teacher targets raised to {a.kd_pos_floor} on {raised} positive windows")
    log(f"teacher soft labels: {len(soft)}; draws per epoch: {sum(p[3] for p in plan)}")
    import copy
    if a.student:  # continue a finished student (whole network incl. head), e.g. student_vits_kd.pt
        model = S.Student(None, code_dir="/content").to(dev)
        model.load_state_dict(torch.load(a.student, map_location=dev))
        log(f"init: whole student {a.student}")
    else:
        model = S.Student(a.init, code_dir="/content").to(dev)
        log(f"init {a.init}: tensors loaded {model.loaded}")
    model.net.with_cp = True
    ema = None
    if a.ema > 0:  # exponential moving average of the weights; validated next to the raw weights every epoch
        ema = copy.deepcopy(model).eval()
        for q in ema.parameters():
            q.requires_grad_(False)
    arrays = {c["array"]: np.load(c["array"], mmap_mode="r") for p in clips for c in clips[p]}
    opt = torch.optim.AdamW(model.groups(a.lr))
    batch, epochs, warmup, alpha, T = 8, a.epochs, 1, 0.6, 4.0
    steps_epoch = math.ceil(sum(p[3] for p in plan) / batch); total = epochs * steps_epoch
    peak_lr = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler()
    ck, best_file = out / f"{a.name}_ckpt.pt", out / f"{a.name}.pt"
    state = dict(epoch=0, step=0, best=-1.0, best_epoch=0, history=[])
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    mirror = Path(a.mirror) if a.mirror else None  # e.g. Drive: survives a lost runtime; resumed from when local is missing
    if mirror is not None and not ck.exists() and (mirror / ck.name).exists():
        import shutil
        for f in (ck.name, best_file.name):
            if (mirror / f).exists():
                shutil.copy(mirror / f, out / f)
        log(f"restored checkpoint from {mirror}")
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
        state = c["state"]; random.setstate(c["py_rng"]); np.random.set_state(c["np_rng"]); torch.set_rng_state(c["torch_rng"].cpu())
        if ema is not None and c.get("ema") is not None:
            ema.load_state_dict(c["ema"])
        log(f"resumed after epoch {state['epoch']} (best val mAP {state['best']:.4f} at epoch {state['best_epoch']})")
    elif a.student:
        m0 = S.validate(model, clips["val"], dev)
        log(f"starting point {Path(a.student).name}: val mAP {m0['mAP']:.4f} AUC {m0['AUC']:.4f} (Nexar cuts {m0.get('mAP_nexar', m0['mAP']):.4f};"
            f" lead@0.9 {m0.get('lead@0.9', 0):.2f} s, lead@0.7 {m0.get('lead@0.7', 0):.2f} s, warned>=2.5s@0.9 {m0.get('warned>=2.5s@0.9', 0):.2f};"
            f" false alarm clips@0.9 {m0.get('fa_clip@0.9', 0):.2f} @0.7 {m0.get('fa_clip@0.7', 0):.2f}, windows@0.9 {m0.get('fa_win@0.9', 0):.3f})")
        state["history"].append(dict(epoch=0, val=m0))
    started, run_epochs = time.time(), 0
    while state["epoch"] < epochs and run_epochs < a.stop_after:
        model.train()
        samples = [(c, random.choice(ends), y) for c, ends, y, d in plan for _ in range(d)]
        random.shuffle(samples); running = 0.0
        for s in range(0, len(samples), batch):
            part, step = samples[s:s + batch], state["step"]
            scale = ((step + 1) / (warmup * steps_epoch) if step < warmup * steps_epoch else
                     0.5 * (1 + math.cos(math.pi * (step - warmup * steps_epoch) / max(1, total - warmup * steps_epoch))))
            for g, p in zip(opt.param_groups, peak_lr):
                g["lr"] = p * max(scale, 0.01)
            x = torch.from_numpy(np.stack([S._window(arrays[c["array"]], e) for c, e, _ in part])).to(dev)
            y = torch.tensor([v for _, _, v in part], device=dev)
            with torch.autocast("cuda"):
                z = model(S.prep(x, True)).float()
                loss = Fn.binary_cross_entropy_with_logits(z, y)
                if step < 0.75 * total:
                    p_t = torch.tensor([soft.get((c["id"], c["index"], e), v) for c, e, v in part], device=dev).clamp(1e-4, 1 - 1e-4)
                    z_t = torch.log(p_t) - torch.log1p(-p_t)
                    q_t, q_s = torch.sigmoid(z_t / T), torch.sigmoid(z / T)
                    kl = q_t * (torch.log(q_t) - torch.log(q_s.clamp(1e-6))) + (1 - q_t) * (torch.log1p(-q_t) - torch.log((1 - q_s).clamp(1e-6)))
                    loss = (1 - alpha) * loss + alpha * T ** 2 * kl.mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update()
            if ema is not None:
                with torch.no_grad():
                    for qe, qm in zip(ema.parameters(), model.parameters()):
                        qe.mul_(a.ema).add_(qm.detach(), alpha=1 - a.ema)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
            running += loss.item() * len(part); state["step"] += 1
            if time.time() - started > a.minutes * 60:
                break
        if time.time() - started > a.minutes * 60 and s + batch < len(samples):
            log(f"time cap inside epoch {state['epoch'] + 1}: this epoch is redone on resume"); break
        m = S.validate(model, clips["val"], dev)
        me = S.validate(ema, clips["val"], dev) if ema is not None else None
        state["epoch"] += 1; run_epochs += 1
        state["history"].append(dict(epoch=state["epoch"], loss=round(running / len(samples), 4), val=m, val_ema=me))
        for tag, mm, net in (("raw", m, model), ("ema", me, ema)):
            if mm is not None and mm["mAP"] > state["best"]:
                state.update(best=mm["mAP"], best_epoch=state["epoch"], best_kind=tag); torch.save(net.state_dict(), best_file)
        if me is not None:
            log(f"  ema weights: val mAP {me['mAP']:.4f} AUC {me['AUC']:.4f} (Nexar cuts {me.get('mAP_nexar', me['mAP']):.4f};"
                f" lead@0.9 {me.get('lead@0.9', 0):.2f} s; false alarm clips@0.9 {me.get('fa_clip@0.9', 0):.2f})")
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict() if ema is not None else None, opt=opt.state_dict(), scaler=scaler.state_dict(), state=state,
                        py_rng=random.getstate(), np_rng=np.random.get_state(), torch_rng=torch.get_rng_state()), ck)
        if mirror is not None:
            import shutil
            mirror.mkdir(parents=True, exist_ok=True)
            for f in (ck, best_file):
                if f.exists():
                    shutil.copy(f, mirror / f.name)
        log(f"{a.name} epoch {state['epoch']}/{epochs} loss {running / len(samples):.4f} val mAP {m['mAP']:.4f} AUC {m['AUC']:.4f}"
            f" (Nexar cuts {m.get('mAP_nexar', m['mAP']):.4f}; lead@0.9 {m.get('lead@0.9', 0):.2f} s, lead@0.7 {m.get('lead@0.7', 0):.2f} s,"
            f" warned>=2.5s@0.9 {m.get('warned>=2.5s@0.9', 0):.2f}; false alarm clips@0.9 {m.get('fa_clip@0.9', 0):.2f} @0.7 {m.get('fa_clip@0.7', 0):.2f})"
            f" | best {state['best']:.4f} @ {state['best_epoch']} | {(time.time() - started) / 60:.1f} min this run")
    if state["epoch"] >= epochs:
        model.load_state_dict(torch.load(best_file, map_location=dev))
        scores = S.score_test(model, clips["test-public"] + clips["test-private"], dev)
        json.dump(scores, open(out / f"{a.name}_test.json", "w"))
        row = S.official(scores, a.data + "/solution.csv")
        row.update(best_epoch=state["best_epoch"], best_kind=state.get("best_kind", "raw"), val_mAP=round(state["best"], 4),
                   history=state["history"], init=str(a.student or a.init), lr=a.lr, ema=a.ema)
        (out / f"report_{a.name}.json").write_text(json.dumps(row, indent=1))
        log("FINAL " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items() if k != "history"}))
    else:
        log(f"stopped after epoch {state['epoch']} of {epochs}; run again to resume")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rows", "cache", "teacher", "train", "ssl_index", "train_full", "add_normal", "purge", "nexar_teacher"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True); p.add_argument("--extra", default="/content/extra")
        p.add_argument("--cache", default="/content/clips224"); p.add_argument("--drive", default="./out")
        p.add_argument("--data", default="/content/nexar"); p.add_argument("--minutes", type=float, default=50)
        p.add_argument("--min-peak", type=float, default=0.3); p.add_argument("--name", default="student_vits_kd_x")
        p.add_argument("--epochs", type=int, default=5); p.add_argument("--lr", type=float, default=1e-4)
        p.add_argument("--ssl", default="/content/ssl_x"); p.add_argument("--init", default="")
        p.add_argument("--split", default="/content/out/split.json")
        p.add_argument("--student", default=""); p.add_argument("--ema", type=float, default=0.0); p.add_argument("--mirror", default=""); p.add_argument("--kd-pos-floor", type=float, default=0.0)
        p.add_argument("--nexar-only", action="store_true")
        p.add_argument("--stop-after", type=int, default=99)
        p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1); p.add_argument("--ref", action="store_true"); p.add_argument("--few", action="store_true")
        p.add_argument("--folder", default=""); p.add_argument("--prefix", default="bdd_"); p.add_argument("--windows", type=int, default=2)
    a = ap.parse_args()
    {"rows": rows, "cache": cache, "teacher": teacher, "train": train, "ssl_index": ssl_index,
     "train_full": train_full, "add_normal": add_normal, "purge": purge, "nexar_teacher": nexar_teacher}[a.cmd](a)
