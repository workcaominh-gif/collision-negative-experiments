"""kd_vn recipe re-run from other init checkpoints (Version A / A+), optional alert labels (FCW_ALERT=1), optional
DADA+CAP mix. Box script. Caches are built from /root/cache/*.npy (8 fps, 224 px whole clips)."""
import argparse, hashlib, inspect, json, os, random, sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = ["/content/fcwx", "/root/code"]
C224, V224, X224 = "/root/c224", "/root/v224", "/root/x224"
ALERT_FILE = "/root/alert_labels_2026-11-28.jsonl"
OUT = "/root/out_vnft"

def _save(cache, split, vid, index, arr, idx, last, label, alert):
    name = f"{split}_{vid}_{index}"
    if (Path(cache) / (name + ".json")).exists(): return
    sl = np.asarray(arr[idx[0]: idx[-1] + 1])
    times = [(i - last) / 8.0 for i in range(idx[0], idx[-1] + 1)]
    meta = dict(id=vid, index=index, label=label, split=split, alert=alert, frames=len(times))
    if len(times) >= 16:
        np.save(f"{cache}/{name}.npy", sl); meta["times"] = times
    else: meta["frames"] = 0
    (Path(cache) / (name + ".json")).write_text(json.dumps(meta))

def _win(n, last, k): return list(range(max(0, last - k + 1), last + 1))

def _job(j):
    kind = j[0]
    try:
        if kind == "nexar":
            _, vid, m, split = j
            a = np.load(f"/root/cache/nexar_{vid}.npy", mmap_mode="r"); n = len(a)
            if m["cls"] == "crash":
                if m["E"] is None: return
                last = max(0, min(n - 1, int(round(m["E"] * 8))))
                alert = None if m["A"] is None else m["A"] - m["E"]
                _save(C224, split, vid, 0, a, _win(n, last, 40), last, 1, alert)
            else:
                for index in range(2):
                    rng = random.Random(int(hashlib.sha256(f"{vid}:{index}".encode()).hexdigest()[:8], 16))
                    dur = n / 8.0
                    lo, hi = max(40 / 8 + 0.3, index * dur / 2), (index + 1) * dur / 2 - 0.2
                    end = rng.uniform(lo, hi) if hi > lo else dur - 0.2
                    last = max(0, min(n - 1, int(round(end * 8))))
                    _save(C224, split, vid, index, a, _win(n, last, 40), last, 0, None)
        elif kind == "vn":
            _, vid, m = j
            p = f"/root/cache/vn_{vid}.npy"
            if not os.path.exists(p): return
            a = np.load(p, mmap_mode="r"); n = len(a)
            if m["cls"] == "normal":
                last = n - 1; idx = _win(n, last, 80); lab = 0; alert = None
            else:
                last = max(0, min(n - 1, int(round(m["E"] * 8)))); idx = _win(n, last, 40); lab = 1
                alert = None if m["A"] is None else m["A"] - m["E"]
            _save(V224, "vn", vid, 0, a, idx, last, lab, alert)
    except Exception as e:
        print("ERR", j[:2], e, flush=True)

def build(args):
    import dcommon as D
    from multiprocessing import Pool
    os.makedirs(C224, exist_ok=True); os.makedirs(V224, exist_ok=True)
    jobs = [("nexar", v, m, m["split"]) for v, m in D.nexar_meta().items() if os.path.exists(f"/root/cache/nexar_{v}.npy")]
    vm = D.vn_meta(ALERT_FILE)
    jobs += [("vn", v, m) for v, m in vm.items()]
    print("jobs", len(jobs), "vn with alert", sum(m["A"] is not None for m in vm.values()), flush=True)
    with Pool(48) as p:
        for i, _ in enumerate(p.imap_unordered(_job, jobs, chunksize=4)):
            if i % 300 == 0: print(i, flush=True)
    print("BUILD DONE", flush=True)

def _ext_job(r):
    import cv2
    if (Path(X224) / f"{r['source']}_{r['id']}_0.json").exists(): return 0
    dur = r["n_frames"] / 8.0; E, A = r.get("E"), r.get("A")
    if r.get("label_source") != "official" or A is None: return -1
    if E is not None and (E < 0 or E >= dur + 0.5 or A >= E): return -1
    cap = cv2.VideoCapture(r["path_on_box"]); fr = []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    cap.release(); n = len(fr)
    if n < 16: return -1
    a = np.stack(fr)
    last = n - 1 if E is None else max(0, min(n - 1, int(round(E * 8))))
    _save(X224, r["source"], r["id"], 0, a, _win(n, last, 40), last, 1, A - (E if E is not None else last / 8.0)); return 1

def build_ext2(args):
    from multiprocessing import Pool
    rows = [json.loads(l) for fn in ("labels.jsonl", "labels_more.jsonl") for l in open("/root/ext_danger/" + fn) if l.strip()]
    os.makedirs(X224, exist_ok=True)
    with Pool(32) as p: res = p.map(_ext_job, rows, chunksize=8)
    print("EXT2 DONE new", res.count(1), "already", res.count(0), "dropped", res.count(-1), flush=True)

def build_ext(args):
    """DADA + CAP from /root/ext_danger/labels.jsonl (8 fps mp4). yes from A to E (E null: to clip end)."""
    import cv2
    rows = [json.loads(l) for fn in ("labels.jsonl", "labels_more.jsonl") for l in open("/root/ext_danger/" + fn) if l.strip()]
    os.makedirs(X224, exist_ok=True); kept = dropped = 0
    for r in rows:
        dur = r["n_frames"] / 8.0; E, A = r.get("E"), r.get("A")
        if r.get("label_source") != "official" or A is None: dropped += 1; continue
        if E is not None and (E < 0 or E >= dur + 0.5 or A >= E): dropped += 1; continue
        cap = cv2.VideoCapture(r["path_on_box"]); fr = []
        while True:
            ok, f = cap.read()
            if not ok: break
            fr.append(cv2.cvtColor(cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        cap.release(); n = len(fr)
        if n < 16: dropped += 1; continue
        a = np.stack(fr)
        last = n - 1 if E is None else max(0, min(n - 1, int(round(E * 8))))
        idx = _win(n, last, 40)
        alert = A - (E if E is not None else last / 8.0)
        _save(X224, r["source"], r["id"], 0, a, idx, last, 1, alert); kept += 1
    print("EXT DONE kept", kept, "dropped", dropped, flush=True)

def make_log(name):
    f = open(f"/root/vnft_{name}.log", "a")
    def log(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"; print(line, flush=True); f.write(line + "\n"); f.flush()
    return log

def run(args):
    import torch
    import fcw_student as S
    import vn_finetune as vf
    name, log = args.name, make_log(args.name)
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("cuda")
    alert = os.environ.get("FCW_ALERT", "0") == "1"
    log(f"CONFIG name={name} init={args.init} FCW_ALERT={int(alert)} ALERT_GAP={S.ALERT_GAP} WINDOW={S.WINDOW} SAFE={S.SAFE} near_miss=positive "
        f"epochs={args.epochs} batch={args.batch} lr={args.lr} warmup=1 kd={not args.no_kd} vn_teacher=0.995 min_conf=0.5 mode=split "
        f"kd_floor={args.floor if alert else 0.0} ext={args.ext} select=(nexar+2vn)/3-faw*vn_normal_share>=0.9")
    manifest = vf.read_manifest("/root/vn224")
    vn = vf.with_labels(vf.attach(S.load_cache(V224, "vn"), manifest), "positive", 0.5)
    train, val, test = vf.parts(vn, "split"); vf.check_groups(train, val, test)
    ntr, nva, nte = (S.load_cache(C224, p) for p in ("train", "val", "test"))
    log(f"clips: VN train {len(train)} val {len(val)} test {len(test)} | Nexar train {len(ntr)} val {len(nva)} test(proxy) {len(nte)} | "
        f"VN alert-labelled {sum(c.get('alert') is not None for c in vn)}")
    soft = {(k.split('|')[0], int(k.split('|')[1]), int(k.split('|')[2])): v for k, v in json.load(open("/root/teacher_soft_train.json")).items()} if not args.no_kd else None
    def load(ck):
        m = S.Student(None, code_dir="/content/fcwx"); m.load_state_dict(torch.load(ck, map_location="cpu")); m.net.with_cp = True; return m.to(dev)
    model = load(args.init)
    tr_all = ntr + train * 1
    extra = []
    if args.ext:
        ext = S.load_cache(X224, "dada") + S.load_cache(X224, "cap")
        for c in ext: c["cls"] = "ext"
        # proportions of drawn windows: Nexar 45, VN 30, DADA 15, CAP 10
        def draws(cl): return sum(p[3] * 1 for p in S._plan(cl))
        dn, dv = draws(ntr), draws(train)
        T = dn / args.sh_nexar
        def fit(cl, share):
            if not cl: return []
            d = draws(cl); f = share * T / max(d, 1)
            if f >= 1: out = cl * int(f) + cl[: int((f - int(f)) * len(cl))]
            else: out = [c for i, c in enumerate(cl) if (i * 7919) % 1000 < 1000 * f]
            return out
        vn_rep = fit(train, args.sh_vn); dada = fit([c for c in ext if c["split"] == "dada"], args.sh_dada); cap = fit([c for c in ext if c["split"] == "cap"], args.sh_cap)
        log(f"ext mix: Nexar {len(ntr)} clips ({dn} draws) VN {len(vn_rep)} DADA {len(dada)} CAP {len(cap)} (draw shares 45/30/15/10)")
        tr_all = ntr + vn_rep + dada + cap
        S.CAP_IDS = {c["id"] for c in cap}
    run_soft = None
    if soft is not None:
        run_soft = dict(soft); n_ext = 0
        for c, ends, y, d in S._plan(tr_all):
            for e in ends:
                k = (c["id"], c["index"], e)
                if c.get("vn") or c["split"] in ("dada", "cap"):
                    run_soft[k] = 0.995 if y else 0.005
                elif k not in run_soft: run_soft[k] = 0.995 if y else 0.005; n_ext += 1
                elif alert and y == 1.0 and run_soft[k] < args.floor: run_soft[k] = args.floor; n_ext += 1
        log(f"soft targets: {len(soft)} teacher + stand-ins/floors on {n_ext + 0} Nexar windows")
    # train_student patched: per-100-step TRAIN lines, no dropping of windows the teacher did not score
    src = inspect.getsource(S.train_student)
    src = src.replace("            step += 1\n", "            step += 1\n            if step % 100 == 0: log(f'TRAIN epoch {epoch + 1}/{epochs} step {step - epoch * steps_epoch}/{steps_epoch} loss {running / (s + len(part)):.4f} {(time.time() - started) / step:.2f} s/step')\n", 1)
    src = src.replace("return [e for e in ends if (c[\"id\"], c[\"index\"], e) in soft] or ends", "return ends")
    src = src.replace("    for epoch in range(epochs):\n", "    bad = 0\n    for epoch in range(epochs):\n", 1)
    src = src.replace("            torch.save(model.state_dict(), weights)\n", "            torch.save(model.state_dict(), weights)\n            bad = 0\n        else:\n            bad += 1\n            if PATIENCE and bad >= PATIENCE:\n                log(f'EARLY STOP after epoch {epoch + 1}: no improvement for {PATIENCE} epochs'); break\n", 1)
    ns = S.__dict__; ns["PATIENCE"] = args.patience; exec(src, ns)
    if alert and args.ext:  # CAP frame rate unverified: widen the ignore gap by 1 s for CAP clips
        base_plan = S._plan
        def plan2(clips):
            out = []
            for c in clips:
                if c["split"] == "cap" and c.get("alert") is not None:
                    S.ALERT_GAP = 2.0; out += base_plan([c]); S.ALERT_GAP = 1.0
                else: out += base_plan([c])
            return out
        S._plan = plan2; ns["_plan"] = plan2
    base_val, ep = S.validate, [0]
    def validate(m, clips, device):
        ep[0] += 1
        nx, v = [c for c in clips if not c.get("vn")], [c for c in clips if c.get("vn")]
        a, b = base_val(m, nx, device), base_val(m, v, device)
        r = vf.combine_validation(a, b)
        norm = [c for c in v if c["label"] == 0]
        items = [(c, e) for c in norm for e in range(15, c["frames"], 2)]
        rk = np.asarray(S.score_windows(m, items, device)); fa = float((rk >= 0.9).mean()) if len(rk) else 0.0
        base = (a["mAP"] + 2 * b["mAP"]) / 3; r["mAP"] = base - args.fa_w * fa
        log(f"VAL epoch {ep[0]} nexar_mAP {a['mAP']:.4f} vn_mAP {b['mAP']:.4f} vn_AUC {b['AUC']:.4f} vn_normal_share>=0.9 {fa:.5f} base {base:.4f} sel {r['mAP']:.4f}")
        return r
    S.validate = validate; ns["validate"] = validate
    t0 = time.time()
    best = S.train_student(model, tr_all, nva + val, dev, OUT, name, epochs=args.epochs, batch=args.batch, lr=args.lr, warmup=1, log=log, soft=run_soft)
    log(f"BEST epoch {best['epoch']} sel {best['score']:.4f} ({(time.time() - t0) / 60:.1f} min)")
    S.validate = base_val
    log(f"SAVED {OUT}/{name}.pt")
    sc = vf.score_clips(S, model, test, dev)
    res = dict(name=name, init=args.init, alert=alert, best_epoch=best["epoch"], best=best.get("val"),
               vn_test=vf.vn_metrics(sc, vf.vietnamese_only(test)), nexar_test_proxy=base_val(model, nte, dev), minutes=(time.time() - t0) / 60)
    json.dump(res, open(f"{OUT}/{name}_vntest.json", "w"), indent=1)
    log("DONE " + json.dumps({k: res["vn_test"][k] for k in ("crash_vs_normal", "crash_or_near_miss_vs_normal")}))

def score(args):
    """vn_finetune VN test metrics for any plain checkpoint."""
    import torch, fcw_student as S, vn_finetune as vf
    dev = torch.device("cuda")
    manifest = vf.read_manifest("/root/vn224")
    vn = vf.with_labels(vf.attach(S.load_cache(V224, "vn"), manifest), "positive", 0.5)
    _, _, test = vf.parts(vn, "split"); nte = S.load_cache(C224, "test")
    m = S.Student(None, code_dir="/content/fcwx"); m.load_state_dict(torch.load(args.init, map_location="cpu")); m = m.to(dev).eval()
    sc = vf.score_clips(S, m, test, dev)
    json.dump(dict(name=args.name, init=args.init, vn_test=vf.vn_metrics(sc, vf.vietnamese_only(test)), nexar_test_proxy=S.validate(m, nte, dev)),
              open(f"{OUT}/{args.name}_vntest.json", "w"), indent=1)
    print("SCORED", args.name)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd"); p.add_argument("--name"); p.add_argument("--init")
    p.add_argument("--epochs", type=int, default=6); p.add_argument("--batch", type=int, default=8); p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--no-kd", action="store_true"); p.add_argument("--ext", action="store_true"); p.add_argument("--patience", type=int, default=0); p.add_argument("--floor", type=float, default=0.9)
    p.add_argument("--sh-nexar", type=float, default=0.25); p.add_argument("--sh-vn", type=float, default=0.50); p.add_argument("--sh-dada", type=float, default=0.15); p.add_argument("--sh-cap", type=float, default=0.10); p.add_argument("--fa-w", type=float, default=3.0)
    a = p.parse_args(); {"build": build, "build_ext": build_ext, "build_ext2": build_ext2, "run": run, "score": score}[a.cmd](a)
