"""JOINT collision model: ViT-S video student + OUR OWN 3D world model tokens (Stage A -> B-fuse -> Stage C path/brake/forecast), fine-tuned together on Nexar labels.
v1: the 3D world model is FROZEN (its outputs are precomputed per (clip, window end) by wm3d_extract.py into /dev/shm/fcw_wm3d); the student, the fusion and the head train jointly.
  python fcw_joint3d.py train --minutes 200 --out DIR [--max-steps N] [--resume]    python fcw_joint3d.py test --out DIR    (official test, once)
Fusion: 64 student tokens (4x4x4 pooled, layer-normed) query 279 world tokens (4 BEV time slices x 64 patches of the 18-class soft map, 6 path points, 16 corridor cells, brake logit)
via cross-attention (zero-init output projection) + 1 transformer layer + readout; the readout's last layer is zero-init and ADDED to the student's own logit, so step 0 == the student exactly.
Head: 4 logits = main risk delta, and collision within 1/2/3 s (time-horizon aux loss)."""
import argparse, json, math, os, pickle, random, sys, time
from pathlib import Path
sys.path.insert(0, "/content/fcwx")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import fcw_student as S
LOG = "/content/jobs/fcw_joint3d.log"
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a); print(s, flush=True)
    try: open(LOG, "a").write(s + "\n")
    except Exception: pass
DIM = 384; KEY = lambda c: f"{c['split']}_{c['id']}_{c['index']}"

def load_wm(part):
    d = {}
    for p in sorted(Path("/dev/shm/fcw_wm3d").glob(f"{part}_[0-9].pkl")): d.update(pickle.load(open(p, "rb")))
    return d

def wm_tensors(v):
    return (torch.from_numpy(v["bev"].astype(np.float32)), torch.from_numpy(np.concatenate([v["path"] / 10.0, np.zeros((6, 0))], 1).astype(np.float32)),
            torch.from_numpy(v["corr"].astype(np.float32)), torch.tensor([v["brake"]], dtype=torch.float32))

class Fusion(nn.Module):
    def __init__(s, d=DIM, heads=6):
        super().__init__()
        s.bev = nn.Conv2d(18, d, 2, 2); s.tpos = nn.Parameter(torch.randn(4, 1, d) * 0.02); s.spos = nn.Parameter(torch.randn(1, 64, d) * 0.02)
        s.path = nn.Linear(2, d); s.ppos = nn.Parameter(torch.randn(6, d) * 0.02); s.corr = nn.Linear(3, d); s.cpos = nn.Parameter(torch.randn(16, d) * 0.02)
        s.brake = nn.Linear(1, d); s.nw = nn.LayerNorm(d); s.nq = nn.LayerNorm(d)
        s.attn = nn.MultiheadAttention(d, heads, batch_first=True); nn.init.zeros_(s.attn.out_proj.weight); nn.init.zeros_(s.attn.out_proj.bias)
        s.blk = nn.TransformerEncoderLayer(d, heads, 1024, 0.1, "gelu", batch_first=True, norm_first=True)
        s.out_norm = nn.LayerNorm(d); s.fc = nn.Linear(d, 4); nn.init.zeros_(s.fc.weight); nn.init.zeros_(s.fc.bias)
    def world(s, bev, path, corr, brake):
        B = bev.size(0); t = s.bev(bev.flatten(0, 1)).flatten(2).transpose(1, 2).view(B, 4, 64, -1) + s.tpos[None] + s.spos[None]
        pt = s.path(path) + s.ppos; ct = s.corr(corr.reshape(B, 16, 3)) + s.cpos; bt = s.brake(brake)[:, None]
        return s.nw(torch.cat([t.flatten(1, 2), pt, ct, bt], 1))
    def forward(s, z, bev, path, corr, brake):
        w = s.world(bev, path, corr, brake); q = s.nq(z); a, _ = s.attn(q, w, w, need_weights=False); z2 = s.blk(z + a)
        return s.fc(s.out_norm(z2.mean(1)))

class Joint(nn.Module):
    def __init__(s, student):
        super().__init__(); s.student, s.fusion, s.use_wm = student, Fusion(), True
    def forward(s, x, wm):
        net = s.student.net; t = net.patch_embed(x); t = t + net.pos_embed.expand(t.size(0), -1, -1).type_as(t).to(t.device)
        for blk in net.blocks: t = torch.utils.checkpoint.checkpoint(blk, t, use_reentrant=False) if (getattr(net, "with_cp", False) and torch.is_grad_enabled()) else blk(t)
        f = net.fc_norm(t.mean(1)); l0 = net.head(net.head_dropout(f)).reshape(-1)
        B, N, C = t.shape; z = t.view(B, N // 196, 14, 14, C).permute(0, 4, 1, 2, 3); z = F.layer_norm(F.adaptive_avg_pool3d(z.float(), (4, 4, 4)).flatten(2).transpose(1, 2), (C,))
        o = s.fusion(z, *wm)
        if not s.use_wm: o = o * 0
        return l0.float() + o[:, 0].float(), o[:, 1:].float(), l0.float()

def prep_tr(x):  # like S.prep(train) but NO horizontal flip (the world tokens are not mirrored)
    x = S.photometric(x.float() / 255); return ((x - S.MEAN.to(x.device)) / S.STD.to(x.device)).permute(0, 4, 1, 2, 3)

class DS(torch.utils.data.Dataset):
    def __init__(s, items): s.items = items; s.arr = {}
    def __len__(s): return len(s.items)
    def __getitem__(s, i):
        c, e, y, tte, v = s.items[i]; a = s.arr.setdefault(c["array"], np.load(c["array"], mmap_mode="r"))
        return (torch.from_numpy(np.ascontiguousarray(S._window(a, e))),) + wm_tensors(v) + (torch.tensor(y, dtype=torch.float32), torch.tensor(tte, dtype=torch.float32))

def build_items(clips, wm):
    byk = {}
    for (k, e), v in wm.items(): byk.setdefault(k, []).append((e, v))
    out = []
    for c in clips:
        for e, v in byk.get(KEY(c), []):
            ts = c["times"][e]
            if c["label"] == 0: y = 0.0; rep = 1
            elif ts >= -S.WINDOW: y = 1.0; rep = 2
            elif ts <= -S.SAFE: y = 0.0; rep = 1
            else: continue
            out += [(c, e, y, -ts, v)] * rep
    return out

def val_windows(clips, wm):
    """the validate()/test windows: negatives at the last frame, positives at the 0.5/1.0/1.5 s cuts; needs the world tokens at exactly that end"""
    W = []
    for c in clips:
        if c["label"] == 0: W.append((c, c["frames"] - 1, "neg", None))
        else:
            for cut in (0.5, 1.0, 1.5): W.append((c, S._frame_at(c, cut), "pos", cut))
    miss = sum(1 for c, e, *_ in W if (KEY(c), max(12, e)) not in wm)
    return [(c, e, k, cut, wm.get((KEY(c), max(12, e)))) for c, e, k, cut in W], miss

@torch.no_grad()
def score(model, W, dev, batch=32, use_wm=True):
    model.eval(); model.use_wm = use_wm; ds = DS([(c, e, 0.0, 0.0, v) for c, e, k, cut, v in W]); out, base, hz = [], [], []
    for b in torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=4):
        x = b[0].to(dev); wm = [t.to(dev) for t in b[1:5]]
        with torch.autocast("cuda", dtype=torch.bfloat16): lg, h, l0 = model(S.prep(x), wm)
        out.append(lg.cpu().numpy()); base.append(l0.cpu().numpy()); hz.append(h.cpu().numpy())
    model.use_wm = True
    return np.concatenate(out), np.concatenate(base), np.concatenate(hz)

def val_metrics(W, lg):
    from sklearn.metrics import average_precision_score as AP, roc_auc_score
    s = 1 / (1 + np.exp(-lg)); neg = np.array([k == "neg" for _, _, k, _, _ in W]); res = {}; aucs = []
    for cut in (0.5, 1.0, 1.5):
        m = np.array([(k == "pos" and ct == cut) or k == "neg" for _, _, k, ct, _ in W]); y = (~neg[m]).astype(int); res[f"AP@{cut}"] = float(AP(y, s[m])); aucs.append(roc_auc_score(y, s[m]))
    res["mAP"] = float(np.mean([res[f"AP@{c}"] for c in (0.5, 1.0, 1.5)])); res["AUC"] = float(np.mean(aucs)); return res

def evaluate(model, W, dev, tag):
    lg, l0, hz = score(model, W, dev); mj, ms = val_metrics(W, lg), val_metrics(W, l0)
    flip = float(np.mean((lg > 0) != (l0 > 0))); big = float(np.mean(np.abs(lg - l0) > 0.5))
    return mj, ms, flip, big

def main():
    p = argparse.ArgumentParser(); p.add_argument("cmd", choices=["train", "test"]); p.add_argument("--out", default="/dev/shm/joint3d"); p.add_argument("--minutes", type=float, default=200)
    p.add_argument("--max-steps", type=int, default=0); p.add_argument("--resume", action="store_true"); p.add_argument("--batch", type=int, default=16); p.add_argument("--cp", action="store_true")
    p.add_argument("--lr", type=float, default=1e-5); p.add_argument("--eval-every", type=float, default=30); p.add_argument("--part-train", default="train"); p.add_argument("--boot", type=int, default=300)
    p.add_argument("--enc-lr", type=float, default=-1, help="student encoder lr; 0 = frozen student, only the world-model fusion learns"); p.add_argument("--tag", default="joint3d")
    a = p.parse_args(); dev = torch.device("cuda"); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); random.seed(0); np.random.seed(0); torch.manual_seed(0)
    st = S.Student(None, code_dir="/content/fcwx").to(dev); st.load_state_dict(torch.load("/content/fcwx/ckpt/student_vits_jepa_prod.pt", map_location=dev)); st.net.with_cp = a.cp
    model = Joint(st).to(dev)
    if a.cmd == "test": return test(a, model, dev, out)
    clips = S.load_cache("/dev/shm/clips224", a.part_train); val = S.load_cache("/dev/shm/clips224", "val")
    wtr, wva = load_wm(a.part_train), load_wm("val"); items = build_items(clips, wtr); W, miss = val_windows(val, wva); log(f"train windows {len(items)} (from {len(wtr)} world-token entries), val windows {len(W)} missing {miss}")
    W = [w for w in W if w[4] is not None]
    enc_lr = a.lr if a.enc_lr < 0 else a.enc_lr; enc = list(model.student.parameters()); rest = list(model.fusion.parameters())
    if enc_lr == 0:
        for q in enc: q.requires_grad_(False)
        log("student FROZEN: only the 3D-world-model fusion learns")
    opt = torch.optim.AdamW(([{"params": enc, "lr": enc_lr, "base": enc_lr}] if enc_lr > 0 else []) + [{"params": rest, "lr": a.lr * 10, "base": a.lr * 10}], weight_decay=0.05)
    step, best, t_used = 0, dict(score=-1), 0.0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, best, t_used = ck["step"], ck["best"], ck["t_used"]; log("resumed at step", step)
    if step == 0:
        mj, ms, flip, big = evaluate(model, W, dev, "step0"); log(f"STEP 0: joint val mAP {mj['mAP']:.4f} vs student alone {ms['mAP']:.4f} (must be identical); decisions changed {flip * 100:.1f}%")
        assert abs(mj["mAP"] - ms["mAP"]) < 1e-6, "step-0 joint != student"
        lg, l0, _ = score(model, W[:100], dev); ref = S.score_windows(model.student, [(c, e) for c, e, *_ in W[:100]], dev)
        log(f"STEP 0 on 100 val windows: max |p_joint - p_student(S.score_windows)| = {np.abs(1 / (1 + np.exp(-lg)) - ref).max():.2e}")
    total_s = a.minutes * 60; t0 = time.time() - t_used; nxt = (t_used // 60 // a.eval_every + 1) * a.eval_every; last_ck = time.time(); run = 0.0; nrun = 0
    while True:
        dl = torch.utils.data.DataLoader(DS(items), batch_size=a.batch, shuffle=True, num_workers=5, drop_last=True, persistent_workers=False)
        for b in dl:
            el = time.time() - t0
            if el > total_s or (a.max_steps and step >= a.max_steps): break
            fr = min(1.0, el / total_s); sc = min(1.0, (step + 1) / 150) * 0.5 * (1 + math.cos(math.pi * fr))
            for g in opt.param_groups: g["lr"] = g["base"] * max(sc, 0.01)
            model.train(); x = b[0].to(dev); wm = [t.to(dev) for t in b[1:5]]; y, tte = b[5].to(dev), b[6].to(dev)
            aux = torch.stack([(y > 0.5) & (tte <= h) for h in (1.0, 2.0, 3.0)], 1).float()
            with torch.autocast("cuda", dtype=torch.bfloat16): lg, hz, l0 = model(prep_tr(x), wm)
            loss = F.binary_cross_entropy_with_logits(lg, y) + 0.5 * F.binary_cross_entropy_with_logits(hz, aux)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); step += 1; run += loss.item(); nrun += 1
            if step % 20 == 0 or step <= 3: log(f"step {step} loss {run / nrun:.4f} lr_fusion {opt.param_groups[-1]['lr']:.2e} {(time.time() - t0) / step:.2f} s/step mem {torch.cuda.max_memory_allocated() / 2**30:.1f}G"); run = nrun = 0
            if (time.time() - t0) / 60 >= nxt or (a.max_steps and step == a.max_steps):
                nxt += a.eval_every; mj, ms, flip, big = evaluate(model, W, dev, "val")
                log(f"VAL after {(time.time() - t0) / 60:.0f} min (step {step}): val crash score (mAP) {mj['mAP']:.4f}, student alone {ms['mAP']:.4f}; AUC {mj['AUC']:.4f} vs {ms['AUC']:.4f}; the 3D world model changes the student's decision on {flip * 100:.1f}% of val windows (logit moved >0.5 on {big * 100:.1f}%); nuScenes path L2: n/a (world model frozen in v1)")
                if mj["mAP"] > best["score"]: best = dict(score=mj["mAP"], step=step, student=ms["mAP"], val=mj); torch.save(model.state_dict(), out / "best.pt"); log("new best val", best["score"])
            if time.time() - last_ck > 600: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best, t_used=time.time() - t0), out / "last.pt"); last_ck = time.time()
        else: continue
        break
    mj, ms, flip, big = evaluate(model, W, dev, "final"); log(f"FINAL val mAP {mj['mAP']:.4f} student alone {ms['mAP']:.4f} changed {flip * 100:.1f}%")
    if mj["mAP"] > best["score"]: best = dict(score=mj["mAP"], step=step, student=ms["mAP"], val=mj); torch.save(model.state_dict(), out / "best.pt")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, best=best, t_used=time.time() - t0), out / "last.pt"); (out / "TRAIN_DONE.json").write_text(json.dumps(best)); log("TRAIN DONE best", best["score"])

def test(a, model, dev, out):
    tag = a.tag
    import pandas as pd
    from sklearn.metrics import average_precision_score as AP, roc_auc_score
    model.load_state_dict(torch.load(out / "best.pt", map_location=dev)); wte = load_wm("test")
    test = S.load_cache("/dev/shm/clips224", "test-public") + S.load_cache("/dev/shm/clips224", "test-private")
    W = [(c, c["frames"] - 1, "t", None, wte.get((KEY(c), max(12, c["frames"] - 1)))) for c in test]; assert all(w[4] is not None for w in W), "missing world tokens"
    lg, l0, _ = score(model, W, dev); sol = pd.read_csv("/dev/shm/nexar_raw/solution.csv")
    sj = {c["id"]: float(1 / (1 + math.exp(-v))) for c, v in zip(test, lg)}; ss = {c["id"]: float(1 / (1 + math.exp(-v))) for c, v in zip(test, l0)}
    def metrics(s, idx):
        d = sol.iloc[idx].copy(); d["score"] = d.id.map(lambda i: s.get(f"{int(i):05d}", s.get(i, 0.0))); r = {}
        for u in ("Public", "Private"):
            q = d[d.Usage == u]; r[u.lower()] = float(np.mean([AP(g.target, g.score) for _, g in q.groupby("group") if g.target.nunique() > 1]))
        r["all_mAP"] = float(np.mean([AP(g.target, g.score) for _, g in d.groupby("group") if g.target.nunique() > 1])); r["all_AP"] = float(AP(d.target, d.score)); r["AUC"] = float(roc_auc_score(d.target, d.score)); return r
    full = np.arange(len(sol)); rng = np.random.default_rng(0); boots = [rng.choice(full, len(full)) for _ in range(a.boot)]
    mj, ms = metrics(sj, full), metrics(ss, full); bj = [metrics(sj, b) for b in boots]; bs = [metrics(ss, b) for b in boots]
    res = dict(joint=mj, student_same_ckpt_logit=ms, ci95_joint={m: [float(np.percentile([x[m] for x in bj], 2.5)), float(np.percentile([x[m] for x in bj], 97.5))] for m in mj},
               paired_vs_student={m: dict(diff=mj[m] - ms[m], ci95=[float(np.percentile([x[m] - y[m] for x, y in zip(bj, bs)], 2.5)), float(np.percentile([x[m] - y[m] for x, y in zip(bj, bs)], 97.5))]) for m in mj},
               decisions_changed_pct=float(np.mean((lg > 0) != (l0 > 0)) * 100), n=len(test))
    Path("/content/fcwx/results").mkdir(exist_ok=True); Path(f"/content/fcwx/results/report_{tag}.json").write_text(json.dumps(res, indent=1)); log("TEST", json.dumps(res)[:1500])
    L = ["# Joint ViT-S student + own 3D world model (frozen, v1) -> collision risk: official test, scored once (" + tag + ")", "", "| model | public mAP | private mAP | all mAP | all AP | AUC |", "|---|---|---|---|---|---|"]
    for nm, r in (("joint (student + 3D world tokens)", mj), ("student alone (same fine-tuned weights, world branch off)", ms)): L.append(f"| {nm} | {r['public']:.4f} | {r['private']:.4f} | {r['all_mAP']:.4f} | {r['all_AP']:.4f} | {r['AUC']:.4f} |")
    L += ["", "Paired bootstrap, joint minus student alone (same weights): " + "; ".join(f"{m} {v['diff']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]" for m, v in res["paired_vs_student"].items()), f"Decisions changed by the world branch: {res['decisions_changed_pct']:.1f}% of test clips (p>0.5)."]
    Path(f"/content/fcwx/results/report_{tag}.md").write_text("\n".join(L) + "\n")

if __name__ == "__main__": main()
