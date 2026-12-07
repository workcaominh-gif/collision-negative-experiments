"""Our 3D world model on Nexar dashcam clips (no calibration, no ego poses) -> world tokens per (clip, window end). usage: wm3d_extract.py PROC NPROC [limit]
Pipeline per window end e (4 key frames e-12, e-8, e-4, e = 2 Hz, 1.5 s):
  Stage A (ResNet-50 occupancy, frozen) on each key frame at 448x800 after the nuScenes-like warp (demo_vn.warp_frames, assumed HFOV 71.6 deg / horizon 0.55)
  -> Stage B-fuse (frozen) run over the 4 frames with IDENTITY ego motion (no poses on Nexar; ego-motion feature = 0)
  -> Stage C heads (C2fuse): path head (past ego state = NOMINAL 8 m/s straight, none on Nexar; with zeros the path collapses to ~1.6 m) + brake head, and the Stage C forecaster (+1/+2/+3 s) driven by the
     PREDICTED path as the plan (poses built from the path points; yaw from the path tangent).
Tokens saved (fp16) to /dev/shm/fcw_wm3d/{part}_{proc}.pkl, key (clip, end):
  bev (4,18,16,16)  soft class probabilities (max over height of the softmax) of now / +1 / +2 / +3 s, pooled to 16x16
  path (6,2)        predicted ego path +0.5..3 s (m, lidar frame)
  corr (4,4,3)      along the PREDICTED path (+-2 m): per time (now,+1,+2,+3) and range bin (0-5,5-10,10-20,20-30 m): max obstacle prob, mean obstacle prob, max dynamic prob
  brake ()          brake-head logit"""
import os, sys, json, pickle, time, math
PROC = int(sys.argv[1]); NPROC = int(sys.argv[2]); LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else None
for p in ("/content/fcwx", "/content/wm0", "/content/wm0/front", "/content/fcwx/wm", "/content/wmC2/front", "/content/wmC2"):
    sys.path.append(p) if p.startswith("/content/wmC2") else sys.path.insert(0, p)
import numpy as np, cv2, torch, torch.nn.functional as Fn
from concurrent.futures import ThreadPoolExecutor
import fcw_student as S
sys.argv = sys.argv[:1]
HFOV, HORIZON = 71.6, 0.55
CKPT = "./out/nuscenes/runs/front_r50_flash3ep/stageA/best.pth"
CFG = "/content/wm0/front/config_front_cached.py"
SCC = "./out/nuscenes/runs/front_r50_stageC_fuse/C2fuse/final.pth"
NOM_V = 8.0
REPO = "/content/gw_work/GaussianWorld"; EMPTY = 17
DYN = (2, 3, 4, 5, 6, 7, 9, 10); OBST = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16)
RB = [(0, 5), (5, 10), (10, 20), (20, 30)]

sys.path.insert(0, "/content/fcwx/wm")
def decode_full(r, n_expected):
    """Same frame selection as S.decode_rgb but returns full-res BGR frames."""
    cap = cv2.VideoCapture(r["path"]); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); end, n = r["end"], r["n"]
    import random, hashlib
    from pathlib import Path
    if isinstance(end, tuple):
        _, index, count = end
        rng = random.Random(int(hashlib.sha256(f"{Path(r['path']).stem}:{index}".encode()).hexdigest()[:8], 16)); duration = total / fps
        lo, hi = max(n / S.FPS + 0.3, index * duration / count), (index + 1) * duration / count - 0.2
        end = rng.uniform(lo, hi) if hi > lo else duration - 0.2
    last = total - 1 if end is None else max(0, min(total - 1, int(round(end * fps))))
    want = sorted({int(round(last - k * fps / S.FPS)) for k in range(n) if last - k * fps / S.FPS >= 0}); wanted = set(want)
    cap.set(cv2.CAP_PROP_POS_FRAMES, want[0]); at = want[0]; got = []
    while at <= last:
        ok, fr = cap.read()
        if not ok: break
        if at in wanted: got.append(fr)
        at += 1
    cap.release()
    return got if len(got) == n_expected else None




def pose_from_path(path):
    """path (6,2) m in the lidar frame at t (x right, y forward) -> plan (6,4) = x, y, cos(yaw), sin(yaw) (yaw = heading change vs straight ahead) and 4x4 poses for +0,+1,+2,+3 s"""
    P = np.vstack([[0.0, 0.0], path]); plan = []
    for k in range(1, 7):
        d = P[min(k + 1, 6)] - P[k - 1]; h = math.atan2(d[1], d[0]) - math.pi / 2 if np.linalg.norm(d) > 0.3 else 0.0
        plan.append([P[k, 0], P[k, 1], math.cos(h), math.sin(h)])
    plan = np.array(plan, np.float32); poses = [np.eye(4)]
    for k in (2, 4, 6):
        x, y, c, s = plan[k - 1]; T = np.eye(4); T[:2, :2] = [[c, -s], [s, c]]; T[0, 3], T[1, 3] = x, y; poses.append(T)
    return plan, poses

def corridor(prob_obst, prob_dyn, xy, path, T, half=2.0):
    """prob_* (X,Y) column maxima in the frame of pose T; xy (X,Y,2) metres; path points (6,2) given in the frame at t -> (4 bins x 3)"""
    P = np.vstack([[0.0, 0.0], path]); R, t = T[:2, :2], T[:2, 3]; P = (P - t) @ R   # into the frame of pose T
    P = torch.as_tensor(P, dtype=torch.float32, device=xy.device); a, b = P[:-1], P[1:]; ab = b - a; L2 = (ab ** 2).sum(1).clamp_min(1e-6)
    q = xy.reshape(-1, 1, 2); u = (((q - a) * ab).sum(-1) / L2).clamp(0, 1); d = torch.linalg.norm(q - (a + u[..., None] * ab), dim=-1).min(1).values
    inside = (d < half).reshape(xy.shape[:2]); r = torch.linalg.norm(xy, dim=-1); out = []
    for lo, hi in RB:
        m = inside & (r >= lo) & (r < hi)
        if bool(m.any()): po, pd = prob_obst[m], prob_dyn[m]; out.append([float(po.max()), float(po.mean()), float(pd.max())])
        else: out.append([0.0, 0.0, 0.0])
    return out

def main():
    import demo_front as df, demo_vn as dv, fps12 as f12
    import fuse_lib as FL, stagec_fuse_lib as CF, front_lib
    from dataset import OPENOCC_DATASET, OPENOCC_DATAWRAPPER
    torch.set_num_threads(3); cv2.setNumThreads(2); dev = torch.device("cuda")
    cfg, model, step = df.build_model(REPO, CFG, CKPT)
    nominal = np.load(cfg.model.lifter.mask_path).astype(bool)
    dcfg = dict(cfg.val_dataset_config); dcfg["num_frames"] = 1; dcfg["scene_name"] = None
    ds = OPENOCC_DATASET.build(dcfg); f12.install_onthefly(0.5)
    scene = sorted(ds.nusc_infos.keys())[0]; info = ds.nusc_infos[scene][len(ds.nusc_infos[scene]) // 2]; di = ds.get_data_info(info)
    S2 = np.diag([2., 2., 1., 1.]); l2i = (S2 @ np.asarray(di["lidar2img"][0])).astype(np.float64)
    Kn = np.asarray(info["cams"]["CAM_FRONT"]["cam_intrinsic"]); K = (Kn[0, 0], Kn[1, 1], Kn[0, 2], Kn[1, 2])
    v_h = (l2i @ np.array([0.0, 1e5, 0.0, 1.0]))[1] / (l2i @ np.array([0.0, 1e5, 0.0, 1.0]))[2]
    cur = {}
    class VN:
        def __len__(s): return 1
        def __getitem__(s, j):
            im = cv2.resize(cur["im"], (800, 450), interpolation=cv2.INTER_LINEAR).astype(np.float32)[None, None]
            return im, {"scene_name": scene, "lidar2img": [di["lidar2img"]], "lidar2global": [di["lidar2global"]]}, np.zeros((1, 200, 200, 16), np.int64)
    wrapper = OPENOCC_DATAWRAPPER.build(cfg.val_wrapper_config, default_args={"in_dataset": VN()})
    dummy = torch.full((1, 1, 200, 200, 16), EMPTY, dtype=torch.long).cuda()
    box = FL.get_box(); c = torch.load(SCC, map_location="cpu"); fz = torch.load(c["fuse_ckpt"], map_location="cpu")
    fuse = FL.FuseNet(C=fz["net"]["inp.weight"].shape[0]).to(dev); fuse.load_state_dict(fz["net"]); fuse.eval()
    sc = (CF.StageCFuse(C=c["C"], gate=True) if c.get("gate") else CF.StageCFuse(C=c["C"])).to(dev); sc.load_state_dict(c["net"]); sc.eval()
    cen = FL.box_info(box, dev)[0].reshape(*[s.stop - s.start for s in box], 3); xy = cen[:, :, 0, :2]; print("box", [(s.start, s.stop) for s in box], flush=True)
    split = json.load(open("/content/fcwx/split.json"))
    rows = {f"{r['split']}_{r['id']}_{r['index']}": r for r in S.train_rows("/dev/shm/nexar_raw", split)}
    rows.update({f"{r['split']}_{r['id']}_{r['index']}": r for r in S.test_rows("/dev/shm/nexar_raw")})
    pool = ThreadPoolExecutor(5); I = np.eye(4)
    def ends_of(part, k, ref):
        n = len(ref["times"]); t = np.asarray(ref["times"])
        if part == "test" or ref["label"] == 0:
            e = [n - 1] if part == "test" else [n - 1, n - 17]
        else: e = [int(np.argmin(np.abs(t + s))) for s in (0.5, 1.0, 1.5, 3.0)]
        return sorted({max(12, x) for x in e})
    @torch.no_grad()
    def stageA(im):
        cur["im"] = im; imgs, mts, _ = wrapper[0]
        imgs = df.unwrap(imgs) if isinstance(imgs, (list, tuple)) else imgs; imgs = torch.as_tensor(np.asarray(imgs))
        while imgs.dim() > 4: imgs = imgs[0]
        md = mts if isinstance(mts, dict) else df.unwrap(mts); mask = np.asarray(md["front_mask"]).astype(bool) if "front_mask" in md else nominal; md["front_mask"] = mask
        o = model(imgs=imgs[None].cuda(), metas=[md], label=dummy, test_mode=True)
        if o.get("front_box") is not None: front_lib.uncrop(o)
        return o["ce_input"][-1].float(), torch.as_tensor(mask, device=dev)
    for part in ("test", "val", "train"):
        refs = {}
        for r_ in (0, 1): refs.update(pickle.load(open(f"/dev/shm/fcw_feat/prod_{part}_{r_}.pkl", "rb")))
        keys = sorted(refs)[PROC::NPROC][:LIMIT]
        def prep(k):
            r = rows[k]; fr = decode_full(r, len(refs[k]["times"]))
            if fr is None: return k, None, None
            E = ends_of(part, k, refs[k]); need = sorted({max(0, e - 4 * j) for e in E for j in range(4)})
            wf, _ = dv.warp_frames([fr[i] for i in need], HFOV, HORIZON, K, v_h); return k, dict(zip(need, wf)), E
        def window(it, n=8):
            import collections; q = collections.deque()
            for k in it:
                q.append(pool.submit(prep, k))
                if len(q) >= n: yield q.popleft().result()
            while q: yield q.popleft().result()
        out, t0, bad = {}, time.time(), 0
        for i, (k, wf, E) in enumerate(window(keys)):
            if wf is None: bad += 1; continue
            LA = {f: stageA(im) for f, im in wf.items()}
            for e in E:
                st = FL.Stream(); frames = sorted({max(0, e - 4 * j) for j in range(4)})
                with torch.no_grad():
                    for f in frames: Fb = FL.fuse_step(fuse, st, LA[f][0], LA[f][1], I, box)
                    mask = LA[e][1]; Fm = CF.mask_state(Fb, mask[box]); ego = torch.tensor([[0.0, NOM_V, NOM_V, 0.0, 0.0, 0.0, 0.0]], device=dev)   # Nexar has no ego state: nominal 8 m/s forward, no pedal
                    pp, bl = sc.decide(Fm, ego, box); path = pp[0].cpu().numpy(); plan_np, poses = pose_from_path(path)
                    mb = mask[box]; kw = dict(src_mask=mb, tgt_masks=[mb, mb, mb]) if c.get("gate") else {}
                    fa = sc.forecast(Fm, poses, torch.as_tensor(plan_np, device=dev)[None], ego, box, **kw)
                    bev, corr = [], []
                    for h, G in enumerate([Fm] + list(fa)):
                        pr = torch.softmax(G.float(), 0); b2 = pr.max(3).values; bev.append(Fn.adaptive_avg_pool2d(b2[None], 16)[0].half().cpu().numpy())
                        po = pr[list(OBST)].sum(0).max(2).values; pd = pr[list(DYN)].sum(0).max(2).values; corr.append(corridor(po, pd, xy, path, poses[h]))
                out[(k, e)] = dict(bev=np.stack(bev), path=path.astype(np.float32), corr=np.array(corr, np.float32), brake=float(bl[0]), label=refs[k]["label"])
            if i % 25 == 0: print(part, i, len(keys), "%.0fs" % (time.time() - t0), "bad", bad, flush=True)
        os.makedirs("/dev/shm/fcw_wm3d", exist_ok=True)
        pickle.dump(out, open(f"/dev/shm/fcw_wm3d/{part}_{PROC}{'_dbg' if LIMIT else ''}.pkl", "wb")); print("done", part, len(out), "bad", bad, flush=True)

main()
