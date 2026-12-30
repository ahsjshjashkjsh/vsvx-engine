#!/usr/bin/env python
"""vsvx-face-lab face engine. See CONTRACT.md."""
import argparse, json, math, os, re, subprocess, sys, tempfile, time
try:
    import numpy as np
    import cv2
except Exception as _e:   # broken / incomplete install: tell the caller through the progress file instead of a bare traceback
    _p = sys.argv[sys.argv.index("--progress") + 1] if "--progress" in sys.argv[:-1] else None
    if _p:
        try:
            open(_p, "w", encoding="utf-8").write("ERROR: cannot load a required library (%s)" % str(_e).replace("\n", " ")[:200])
        except OSError:
            pass
    sys.stderr.write("ERROR: cannot load a required library: %s\n" % _e)
    sys.exit(3)


def _here():
    if getattr(sys, "frozen", False):                      # PyInstaller one-folder
        for d in (getattr(sys, "_MEIPASS", None), os.path.dirname(sys.executable)):
            if d and os.path.exists(os.path.join(d, "yunet.onnx")):
                return d
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


HERE = _here()
MODEL = os.path.join(HERE, "yunet.onnx")
SFACE = os.path.join(HERE, "sface.onnx")   # face recognition (OpenCV zoo SFace, Apache-2.0), weights stored fp16
VERSION = "2.1.0"
NOWIN = {"creationflags": 0x08000000} if os.name == "nt" else {}   # CREATE_NO_WINDOW: no console flash from ffmpeg
FFMPEG = os.environ.get("FACE_FFMPEG") or "ffmpeg"   # overridden by --ffmpeg
GAP_MAX = 0.3
SCORE_TH = 0.6
PTS = ["le", "re", "nose", "ml", "mr"]


class Progress:
    def __init__(self, path):
        self.path, self.last = path, 0.0

    def write(self, text, force=False):
        if not self.path:
            return
        now = time.time()
        if not force and now - self.last < 0.3:
            return
        self.last = now
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, self.path)
        except OSError:
            try:
                with open(self.path, "w") as f:
                    f.write(text)
            except OSError:
                pass


def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, separators=(",", ":"))
    os.replace(tmp, path)


class OneEuro:
    def __init__(self, mincut, beta, dcut=1.0):
        self.mincut, self.beta, self.dcut = mincut, beta, dcut
        self.x = None
        self.dx = 0.0

    @staticmethod
    def alpha(cut, dt):
        tau = 1.0 / (2 * math.pi * cut)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, v, dt):
        if self.x is None:
            self.x = v
            return v
        dxr = (v - self.x) / dt
        self.dx += self.alpha(self.dcut, dt) * (dxr - self.dx)
        cut = self.mincut + self.beta * abs(self.dx)
        self.x += self.alpha(cut, dt) * (v - self.x)
        return self.x


# (mincutoff Hz, beta); positions normalized units, roll degrees
PARAMS = {"cx": (1.2, 6.0), "cy": (1.2, 6.0), "size": (1.0, 4.0), "roll": (1.0, 0.05), "pt": (2.0, 8.0)}


def new_filters():
    f = {k: OneEuro(*PARAMS[k]) for k in ["cx", "cy", "size", "roll"]}
    for k in PTS:
        f[k + "0"] = OneEuro(*PARAMS["pt"])
        f[k + "1"] = OneEuro(*PARAMS["pt"])
    return f


def smooth(raw, dt, segs=None):
    """raw: list of obs dict or None. Returns (smoothed list, interp flags)."""
    n = len(raw)
    out = [None] * n
    filt = None
    prev = -1
    for i, r in enumerate(raw):
        if r is None:
            continue
        gap = (i - prev) * dt if prev >= 0 else 1e9
        if segs and prev >= 0 and segs[prev] != segs[i]:
            gap = 1e9
        if filt is None or gap > GAP_MAX + 1e-6:
            filt = new_filters()
            step = dt
        else:
            step = gap
        o = {"conf": r["conf"]}
        for k in ["cx", "cy", "size", "roll"]:
            o[k] = filt[k](r[k], step)
        for k in PTS:
            o[k] = [filt[k + "0"](r[k][0], step), filt[k + "1"](r[k][1], step)]
        out[i] = o
        prev = i
    interp = [False] * n
    i = 0
    while i < n:
        if out[i] is None and i > 0 and out[i - 1] is not None:
            j = i
            while j < n and out[j] is None:
                j += 1
            if j < n and (j - i + 1) * dt <= GAP_MAX + 1e-6 and (not segs or segs[i - 1] == segs[j]):
                a, b = out[i - 1], out[j]
                for m in range(i, j):
                    f = (m - i + 1) / (j - i + 1)
                    o = {"conf": min(a["conf"], b["conf"]) * 0.5}
                    for k in ["cx", "cy", "size", "roll"]:
                        o[k] = a[k] + (b[k] - a[k]) * f
                    for k in PTS:
                        o[k] = [a[k][d] + (b[k][d] - a[k][d]) * f for d in (0, 1)]
                    out[m] = o
                    interp[m] = True
            i = j
        else:
            i += 1
    return out, interp


# ---------------- YuNet ----------------
class YuNet:
    def __init__(self):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = int(os.environ.get("FACE_THREADS", "4"))
        self.s = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name
        self.names = [t.name for t in self.s.get_outputs()]
        self.strides = [8, 16, 32]
        self.grids = {}
        for st in self.strides:
            n = 640 // st
            yy, xx = np.mgrid[0:n, 0:n]
            self.grids[st] = (xx.reshape(-1).astype(np.float32), yy.reshape(-1).astype(np.float32))

    def detect(self, rgb):
        return self.detect_bgr(np.ascontiguousarray(rgb[:, :, ::-1]))

    def detect_bgr(self, bgr, score_th=None):
        """bgr HxWx3 uint8. Returns list of (score, x, y, w, h, kps[5,2]) in pixels of bgr."""
        score_th = SCORE_TH if score_th is None else score_th
        h, w = bgr.shape[:2]
        sc = min(640.0 / w, 640.0 / h)
        nw, nh = int(round(w * sc)), int(round(h * sc))
        if (nw, nh) != (w, h):
            bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        canvas = np.zeros((640, 640, 3), np.float32)
        canvas[:nh, :nw] = bgr
        out = self.s.run(None, {self.name: canvas.transpose(2, 0, 1)[None]})
        o = dict(zip(self.names, out))
        boxes, scores, kpl = [], [], []
        for st in self.strides:
            cls = o["cls_%d" % st][0, :, 0].clip(0, 1)
            obj = o["obj_%d" % st][0, :, 0].clip(0, 1)
            s = np.sqrt(cls * obj)
            idx = np.where(s > 0.3)[0]
            if idx.size == 0:
                continue
            gx, gy = self.grids[st]
            b = o["bbox_%d" % st][0][idx]
            k = o["kps_%d" % st][0][idx]
            cx = (gx[idx] + b[:, 0]) * st
            cy = (gy[idx] + b[:, 1]) * st
            bw = np.exp(b[:, 2]) * st
            bh = np.exp(b[:, 3]) * st
            boxes.append(np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1))
            scores.append(s[idx])
            kpl.append(np.stack([(gx[idx, None] + k[:, 0::2]) * st, (gy[idx, None] + k[:, 1::2]) * st], 2))
        if not boxes:
            return []
        B = np.concatenate(boxes)
        S = np.concatenate(scores)
        K = np.concatenate(kpl)
        res = []
        for i in nms(B, S, 0.3):
            if S[i] >= score_th:
                res.append((float(S[i]), *(B[i] / sc).tolist(), K[i] / sc))
        return res


ARC_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


class SFace:
    """Face embedding (who is it), used only to keep / find the chosen person. Missing model file = disabled."""
    def __init__(self):
        self.s = None
        if os.path.exists(SFACE):
            try:
                import onnxruntime as ort
                so = ort.SessionOptions(); so.log_severity_level = 3
                so.intra_op_num_threads = int(os.environ.get("FACE_THREADS", "4"))
                self.s = ort.InferenceSession(SFACE, so, providers=["CPUExecutionProvider"])
                self.name = self.s.get_inputs()[0].name
            except Exception:
                self.s = None
        self.n = 0

    def embed(self, bgr, kps):
        """bgr frame, kps 5x2 px (eye L, eye R, nose, mouth L, mouth R, image order) -> unit 128-d vector or None"""
        if self.s is None:
            return None
        M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), ARC_DST, method=cv2.LMEDS)
        if M is None:
            return None
        crop = cv2.warpAffine(bgr, M, (112, 112), borderValue=0)
        e = self.s.run(None, {self.name: crop[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        self.n += 1
        nr = float(np.linalg.norm(e))
        return e / nr if nr > 0 else None


def nms(B, S, thr):
    x1, y1 = B[:, 0], B[:, 1]
    x2, y2 = x1 + B[:, 2], y1 + B[:, 3]
    area = B[:, 2] * B[:, 3]
    order = S.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        r = order[1:]
        iw = np.maximum(0, np.minimum(x2[i], x2[r]) - np.maximum(x1[i], x1[r]))
        ih = np.maximum(0, np.minimum(y2[i], y2[r]) - np.maximum(y1[i], y1[r]))
        inter = iw * ih
        iou = inter / (area[i] + area[r] - inter + 1e-9)
        order = r[iou <= thr]
    return keep


def to_obs(det, W, H):
    s, x, y, w, h, kp = det
    p = [[float(np.clip(kp[i, 0] / W, 0, 1)), float(np.clip(kp[i, 1] / H, 0, 1))] for i in range(5)]
    # YuNet order: eye(image-left), eye(image-right), nose, mouth(image-left), mouth(image-right)
    le, re_ = (p[0], p[1]) if p[0][0] <= p[1][0] else (p[1], p[0])
    ml, mr = (p[3], p[4]) if p[3][0] <= p[4][0] else (p[4], p[3])
    roll = math.degrees(math.atan2((re_[1] - le[1]) * H, (re_[0] - le[0]) * W))
    return {"cx": (x + w / 2) / W, "cy": (y + h / 2) / H, "size": w / W, "roll": roll,
            "conf": min(1.0, s), "le": le, "re": re_, "nose": p[2], "ml": ml, "mr": mr, "_h": h / H}


# ---------------- video ----------------
def probe(path):
    try:
        r = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, **NOWIN)
    except OSError:
        raise RuntimeError("ffmpeg not found (%s); pass --ffmpeg <path>" % FFMPEG)
    t = r.stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", t)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    v = [l for l in t.splitlines() if "Video:" in l]
    if not v:
        raise RuntimeError("no video stream")
    sz = re.search(r"[, ](\d{2,5})x(\d{2,5})[, \[]", v[0])
    fps = re.search(r"([\d.]+) fps", v[0])
    W, H = int(sz[1]), int(sz[2])
    rot = re.search(r"rotation of (-?[\d.]+)", t)
    if rot and abs(int(float(rot[1]))) in (90, 270):
        W, H = H, W
    return W, H, float(fps[1]) if fps else 30.0, dur


def pick_face(obs, px, py):
    """Face whose box contains (px,py) (nearest center among those), else nearest center."""
    def d(o):
        return math.hypot(px - o["cx"], py - o["cy"])
    ins = [o for o in obs if abs(px - o["cx"]) <= o["size"] / 2 and abs(py - o["cy"]) <= o["_h"] / 2]
    return min(ins or obs, key=d)


def decode_frame(args, maxw=640):
    W, H, sfps, sdur = probe(args.video)
    ow = min(maxw, W)
    oh = int(round(H * ow / W))
    ow -= ow % 2
    oh -= oh % 2
    cmd = [FFMPEG, "-v", "error", "-ss", str(args.start), "-i", args.video, "-frames:v", "1",
           "-vf", "scale=%d:%d" % (ow, oh), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, **NOWIN)
    if len(r.stdout) < ow * oh * 3:
        raise RuntimeError("could not decode frame at start " + r.stderr.decode(errors="replace")[:200])
    return W, H, np.frombuffer(r.stdout[:ow * oh * 3], np.uint8).reshape(oh, ow, 3)


def faces_mode(args):
    if args.selftest:
        return {"engine": "vsvx-face-lab", "srcW": 1920, "srcH": 1080, "faces": [
            {"x": 0.55, "y": 0.2, "w": 0.2, "h": 0.3, "cx": 0.65, "cy": 0.35, "conf": 0.95},
            {"x": 0.15, "y": 0.3, "w": 0.12, "h": 0.2, "cx": 0.21, "cy": 0.4, "conf": 0.9}]}
    W, H, fr = decode_frame(args, 1920)
    fh, fw = fr.shape[:2]
    net = YuNet()
    small = cv2.resize(fr, (640, int(round(fh * 640 / fw))), interpolation=cv2.INTER_AREA) if fw > 640 else fr
    oh, ow = small.shape[:2]
    bgr = np.ascontiguousarray(fr[:, :, ::-1])
    o1 = [to_obs(d, ow, oh) for d in net.detect_bgr(np.ascontiguousarray(small[:, :, ::-1]))]
    o2 = tile_detect(net, bgr, 0.6) if fw > 800 else []
    faces = []
    for o in merge_obs([o1, o2], ow):
        if o["size"] < 0.008:
            continue
        w, h = o["size"], o["_h"]
        x, y = o["cx"] - w / 2, o["cy"] - h / 2
        x0, y0 = max(0.0, x), max(0.0, y)
        x1, y1 = min(1.0, x + w), min(1.0, y + h)
        w, h = x1 - x0, y1 - y0
        faces.append({"x": r4(x0), "y": r4(y0), "w": r4(w), "h": r4(h), "cx": r4(x0 + w / 2),
                      "cy": r4(y0 + h / 2), "conf": round(o["conf"], 3)})
    faces.sort(key=lambda f: -f["w"] * f["h"])
    return {"engine": "vsvx-face-lab", "srcW": W, "srcH": H, "faces": faces[:12]}


def net_detect(fr):
    return YuNet().detect(fr)


SCENE_TH = 0.30


def scene_cuts(args, fps, dur):
    """Frame indices (in analysis frame numbering) where a new shot starts, via ffmpeg scene score."""
    cmd = [FFMPEG, "-hide_banner", "-ss", str(args.start), "-t", str(dur), "-i", args.video, "-vf",
           "fps=%s,scale=320:-2,select='gt(scene,%s)',showinfo" % (fps, SCENE_TH), "-an", "-f", "null", "-"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", stdin=subprocess.DEVNULL, **NOWIN)
    idx = []
    for m in re.finditer(r"pts_time:([\d.]+)", r.stderr):
        k = int(round(float(m[1]) * fps))
        if k > 0 and (not idx or k - idx[-1] > 2):
            idx.append(k)
    return idx


TUNE = dict(
    # noise model; px = analysis-space px (640 wide)
    rc=0.120,      # detector centre noise, fraction of face width
    rs=0.040,      # detector log-size noise
    rr=4.0,        # detector roll noise (deg)
    qrw=0.040,     # random-walk process noise per frame when NO flow, fraction of face width
    qrws=0.010, qrwr=0.6,
    qf=0.25,       # process noise (px per frame) when flow valid
    qfs=0.003, qfr=0.25,
    qbad=0.06,     # process noise (fraction of width) when flow invalid
    qbads=0.03, qbadr=3.0,
    ro=0.03, qo=0.002,   # landmark offsets (units of face width)
    gate_min=0.25,
    flow_box=0.65,
    maxgap=6.0,    # s of flow-only following (head)
    fb=0.7,        # flow forward-backward max error px
    refine_side=2.2,
    rescue_th_acq=0.5, rescue_th_trk=0.45, rescue_th_low=0.3, rescue_tiles=1, rescue_acq=0,
    reacq_n=8, reacq_lost=2.0, reacq_flow=3.0,   # soft cut: >=8 frames of unmatched faces after >=12 lost frames
    cut_gd=0.12,   # data-fallback cuts need a global frame change this big (mean abs diff, 0..1)
    # identity (keep the chosen person through occlusions)
    id_mem=2.0,    # s: another (different-looking) face near the target makes the track "contested" for this long
    id_wide=2.0,   # s hidden: after this the re-acquire gate opens to the whole frame (appearance still required)
    id_cv=1.0,     # s: constant-velocity extrapolation horizon while hidden
    id_near=2.0,   # target widths: a different-looking face this close makes the track "contested"
    id_hard=0.6, id_margin=0.05,  # contested: above thr accept only if < hard and clearly closer to us than to the others seen
    id_gd=0.07,    # whole-frame change per frame (0..1) above which identity memory restarts (lab crossings stay <= 0.055)
    id_patch_intr=0.5,  # s: patch test only while a different face was near the target this recently
    id_occ_size=0.8,  # only faces at least this big (vs the target) count as possible occluders / impostors
    id_cover=0.9,  # a different face this close (target widths) while the target is not found = occluded
    id_patch_max=3.0,  # s: patch test (face+torso both changed) only within this time after the last detection
    # v2: face recognition (SFace) on top of the colour memory
    emb_diff=0.18,  # face similarity to the chosen person below this = surely another person (even in the same kit)
    emb_same=0.45,  # at or above (and clearly above the people seen next to the target) = the chosen person
    emb_rel=0.15,   # ...or this much above every person seen next to the target (and >= emb_low)
    emb_low=0.30,
    emb_marg=0.08,  # margin between "like the target" and "like someone seen next to it"
    emb_far=0.50,   # lost: a face this similar (and decided "target") anywhere in the frame is taken back
    emb_min=28.0,   # px (decoded frame): smaller faces are not recognised (too few pixels)
    emb_every=5,    # frames between gallery updates while tracking
    gal_max=12,
    col_new=0.25,   # new shot, face too small to recognise: colour distance needed to accept it
    wait_new=1.0,   # 1 = after a cut / when the face is gone, take ONLY the chosen person (0 = old: largest face)
    small_px=24.0,
    re_check=0.5,
    re_strict=1.0,  # s lost: after this long only a face that is recognised as the chosen person is taken back
    solo_gate=0.5,  # contested but undecided: a single face this close to the prediction (target widths) is taken   # s lost: a face found again after this long must not be someone else
    new_lenient=1.0,  # 1 = a new shot without a recognised target: the largest face that is NOT surely someone else is taken  # analysis px: a smaller chosen face is searched on the full-resolution frame around its position
)
CH_MAIN = ("x", "y", "ls", "r")


def rts(z, R, u, Q, P0):
    """Scalar random-walk-with-control RTS smoother. z: list (None = missing). Returns smoothed list."""
    n = len(z)
    xp = [0.0] * n; Pp = [0.0] * n; xf = [0.0] * n; Pf = [0.0] * n
    x = None; P = P0
    for k in range(n):
        if x is None:
            xp[k], Pp[k] = (z[k] if z[k] is not None else 0.0), P0
        else:
            xp[k], Pp[k] = x + u[k], P + Q[k]
        if z[k] is not None:
            if x is None:
                x, P = z[k], R[k]
            else:
                K = Pp[k] / (Pp[k] + R[k])
                x = xp[k] + K * (z[k] - xp[k]); P = (1 - K) * Pp[k]
        elif x is not None:
            x, P = xp[k], Pp[k]
        xf[k], Pf[k] = (x if x is not None else 0.0), P
    xs = xf[:]
    for k in range(n - 2, -1, -1):
        C = Pf[k] / Pp[k + 1] if Pp[k + 1] > 0 else 0.0
        xs[k] = xf[k] + C * (xs[k + 1] - xp[k + 1])
    return xs


def flow_step(prev, cur, cx, cy, w, h, T):
    """LK on features inside the face box. Returns 2x3 similarity matrix or None when the check fails."""
    H_, W_ = prev.shape
    x0, x1 = int(max(0, cx - 0.5 * w)), int(min(W_, cx + 0.5 * w))
    y0, y1 = int(max(0, cy - 0.5 * h)), int(min(H_, cy + 0.5 * h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    mask = np.zeros(prev.shape, np.uint8)
    mask[y0:y1, x0:x1] = 255
    p0 = cv2.goodFeaturesToTrack(prev, 80, 0.01, 3, mask=mask)
    if p0 is None or len(p0) < 10:
        return None
    lk = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
    good = (st1[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((p0 - p0r)[:, 0], axis=1) < T["fb"])
    if good.sum() < max(8, 0.4 * len(p0)):
        return None
    A, inl = cv2.estimateAffinePartial2D(p0[good], p1[good], method=cv2.RANSAC, ransacReprojThreshold=1.0)
    if A is None or inl.sum() < max(6, 0.5 * good.sum()):
        return None
    return A


def remap(o, x0, y0, cw, ch, Wf, Hf):
    r = dict(o)
    r["cx"] = (x0 + o["cx"] * cw) / Wf; r["cy"] = (y0 + o["cy"] * ch) / Hf
    r["size"] = o["size"] * cw / Wf; r["_h"] = o["_h"] * ch / Hf
    for k in PTS:
        r[k] = [(x0 + o[k][0] * cw) / Wf, (y0 + o[k][1] * ch) / Hf]
    return r


def crop_detect(net, full, cx, cy, side, th):
    """detector on a square crop (side px of `full`) around (cx, cy) px; obs normalised to `full`. Small crops get upscaled by the detector."""
    Hf, Wf = full.shape[:2]
    x0, y0 = int(max(0, min(cx - side / 2, Wf - side))), int(max(0, min(cy - side / 2, Hf - side)))
    x1, y1 = int(min(Wf, x0 + side)), int(min(Hf, y0 + side))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return []
    crop = np.ascontiguousarray(full[y0:y1, x0:x1])
    cw, ch = crop.shape[1], crop.shape[0]
    return [remap(to_obs(d, cw, ch), x0, y0, cw, ch, Wf, Hf) for d in net.detect_bgr(crop, th)]


def tile_detect(net, full, th=0.6):
    """2x2 overlapping tiles of a full-res frame: finds the small faces the 640 px pass misses. obs normalised to `full`."""
    Hf, Wf = full.shape[:2]
    out = []
    tw, th_ = int(Wf / 2 * 1.25), int(Hf / 2 * 1.25)
    for a in range(2):
        for b in range(2):
            x0 = min(max(0, int(b * Wf / 2 - Wf / 2 * 0.125)), Wf - tw); y0 = min(max(0, int(a * Hf / 2 - Hf / 2 * 0.125)), Hf - th_)
            tile = np.ascontiguousarray(full[y0:y0 + th_, x0:x0 + tw])
            for d in net.detect_bgr(tile, th):
                out.append(remap(to_obs(d, tw, th_), x0, y0, tw, th_, Wf, Hf))
    return out


def merge_obs(groups, ow):
    """union of several detection passes; a face seen twice keeps the strongest observation"""
    out = []
    for g in groups:
        for o in g:
            dup = None
            for r in out:
                if math.hypot(o["cx"] - r["cx"], o["cy"] - r["cy"]) * ow < 0.5 * max(o["size"], r["size"]) * ow:
                    dup = r; break
            if dup is None:
                out.append(o)
            elif o["conf"] > dup["conf"]:
                out[out.index(dup)] = o
    return out


def auto_pick(net, full, px, py, others=()):
    """the user clicked where the normal pass saw no face: look for one around the click on crops of several sizes
    (small crops are upscaled by the detector). Returns (face obs or None, head width as a fraction of the frame width).
    No face at any scale: head width from the detected face nearest in height (same depth in a wide shot), else a large head."""
    Hf, Wf = full.shape[:2]
    cx, cy = px * Wf, py * Hf
    cands = []
    for side in (72, 120, 200, 320, 512):
        if side > max(Wf, Hf):
            break
        for o in crop_detect(net, full, cx, cy, side, 0.45):
            d = math.hypot((o["cx"] - px) * Wf, (o["cy"] - py) * Hf)
            fw_px = o["size"] * Wf
            inside = abs(px - o["cx"]) <= o["size"] * 0.75 and abs(py - o["cy"]) <= o["_h"] * 0.9
            if inside or d < 1.5 * fw_px:
                cands.append((o["conf"] - 0.3 * d / max(fw_px, 1.0), o))
    if cands:
        o = max(cands, key=lambda c: c[0])[1]
        return o, o["size"] * CAL["face_w"]
    near = sorted(others, key=lambda o: abs(o["cy"] - py))
    if near:
        return None, max(0.03, min(0.25, near[0]["size"] * CAL["face_w"] * 1.1))
    return None, 0.14


def refine_obs(net, full, o, T):
    """Second detector pass on a crop of the full-res frame around the face."""
    Hf, Wf = full.shape[:2]
    cx, cy = o["cx"] * Wf, o["cy"] * Hf
    side = T["refine_side"] * max(o["size"] * Wf, o["_h"] * Hf)
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(Wf, cx + side / 2)), int(min(Hf, cy + side / 2))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return o
    crop = np.ascontiguousarray(full[y0:y1, x0:x1])
    cw, ch = crop.shape[1], crop.shape[0]
    best, bd = None, 1e9
    for d in net.detect_bgr(crop, 0.5):
        r = remap(to_obs(d, cw, ch), x0, y0, cw, ch, Wf, Hf)
        dist = math.hypot((r["cx"] - o["cx"]) * Wf, (r["cy"] - o["cy"]) * Hf) / (o["size"] * Wf)
        ratio = r["size"] / o["size"]
        if dist < 0.35 and 0.6 < ratio < 1.6 and dist < bd:
            best, bd = r, dist
    return best or o


def enhance(bgr):
    """CLAHE on luminance: lifts faces in shadow / backlight / coloured light."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def rescue_obs(net, small, full, ow, oh, T, tracked, i):
    """Second pass, only when the normal pass produced nothing usable.
    1) CLAHE-enhanced frame  2) (tracked only) low threshold, the caller gates it by the predicted position
    3) 2x2 overlapping tiles of the full-res frame (tracked, or every 3rd frame while searching)."""
    out = [to_obs(d, ow, oh) for d in net.detect_bgr(enhance(small), T["rescue_th_trk"] if tracked else T["rescue_th_acq"])]
    if not out and tracked:
        out = [to_obs(d, ow, oh) for d in net.detect_bgr(small, T["rescue_th_low"])]
    if not out and T["rescue_tiles"] and (tracked or i % 3 == 0):
        Hf, Wf = full.shape[:2]
        tw, th_ = int(Wf / 2 * 1.25), int(Hf / 2 * 1.25)
        for a in range(2):
            for b in range(2):
                x0 = min(max(0, int(b * Wf / 2 - Wf / 2 * 0.125)), Wf - tw); y0 = min(max(0, int(a * Hf / 2 - Hf / 2 * 0.125)), Hf - th_)
                tile = np.ascontiguousarray(full[y0:y0 + th_, x0:x0 + tw])
                for d in net.detect_bgr(tile, 0.5 if tracked else 0.6):
                    out.append(remap(to_obs(d, tw, th_), x0, y0, tw, th_, Wf, Hf))
    return out


CAL = dict(face_w=1.45, face_h=1.40, face_dy=-0.12, face_yaw=0.8)   # face box -> whole head (calibrated in headlab, not clipped to the frame)


def face_to_head(fb):
    x, y, w, h, c = fb[:5]
    nw, nh = w * CAL["face_w"], h * CAL["face_h"]
    cx = x + w / 2
    cy = y + h / 2 + CAL["face_dy"] * h
    k = fb[5]
    sft = (k[2, 0] - (k[0, 0] + k[1, 0]) / 2) / max(w, 1e-6)
    cx += -CAL["face_yaw"] * float(np.clip(sft, -0.5, 0.5)) * w
    return dict(x=cx - nw / 2, y=cy - nh / 2, w=nw, h=nh, conf=c)


def as_head(o):
    """YuNet face obs -> HEAD obs (calibrated face->head box from headlab). Keeps the face centre as fcx/fcy."""
    if "fcx" in o:
        return o
    k = np.array([o["le"], o["re"], o["nose"], o["ml"], o["mr"]])
    hb = face_to_head((o["cx"] - o["size"] / 2, o["cy"] - o["_h"] / 2, o["size"], o["_h"], o["conf"], k))
    r = dict(o)
    r["_face"] = o
    r["fcx"], r["fcy"] = o["cx"], o["cy"]
    r["cx"], r["cy"], r["size"], r["_h"] = hb["x"] + hb["w"] / 2, hb["y"] + hb["h"] / 2, hb["w"], hb["h"]
    r["kind"] = "face"
    return r


# ---------------- identity: cheap appearance memory ----------------
APP_BINS = [12, 4, 4]
APP_RANGES = [0, 180, 0, 256, 0, 256]


def _hist(hsv, x0, y0, x1, y1):
    H_, W_ = hsv.shape[:2]
    a0, b0, a1, b1 = int(max(0, x0)), int(max(0, y0)), int(min(W_, x1)), int(min(H_, y1))
    full = max(1.0, (x1 - x0) * (y1 - y0))
    if a1 - a0 < 3 or b1 - b0 < 3 or (a1 - a0) * (b1 - b0) < 0.4 * full:
        return None
    h = cv2.calcHist([np.ascontiguousarray(hsv[b0:b1, a0:a1])], [0, 1, 2], None, APP_BINS, APP_RANGES)
    s = float(h.sum())
    return h / s if s > 0 else None


def app_desc(hsv, cx, cy, fw, fh):
    """HSV histograms of the face (inner box) and of the upper torso below it. Analysis-space px, FACE box."""
    return (_hist(hsv, cx - 0.4 * fw, cy - 0.45 * fh, cx + 0.4 * fw, cy + 0.45 * fh),
            _hist(hsv, cx - 0.9 * fw, cy + 0.9 * fh, cx + 0.9 * fw, cy + 2.0 * fh))


def app_dist_parts(a, b):
    """(face dist, torso dist, combined) Bhattacharyya distances 0..1; a part missing on either side -> None."""
    d = [None, None]
    for k in (0, 1):
        if a[k] is not None and b[k] is not None:
            d[k] = float(cv2.compareHist(a[k], b[k], cv2.HISTCMP_BHATTACHARYYA))
    if d[0] is None and d[1] is None:
        tot = None
    elif d[1] is None:
        tot = d[0]
    elif d[0] is None:
        tot = d[1]
    else:
        tot = 0.5 * (d[0] + d[1])
    return d[0], d[1], tot


def pose_heads(small, ow, oh):
    """Slim build: no pose model (MediaPipe removed). Heads without a visible face are held by optical flow only."""
    return []


def apply_off(o, off):
    """express a pose head in the same convention as face-derived heads (per-shot calibrated offset)."""
    r = dict(o)
    r["size"] = o["size"] * math.exp(-off["dw"])
    r["cx"] = o["cx"] - off["dx"] * r["size"]
    r["cy"] = o["cy"] - off["dy"] * r["size"] * (OWH[0] / OWH[1])
    return r


OWH = [640, 360]


class Shot:
    """Per-shot record of the forward pass; smoothed afterwards by RTS."""
    def __init__(self, i0):
        self.i0 = i0
        self.chs = list(CH_MAIN) + [p + a for p in PTS for a in "xy"] + ["fx", "fy"]
        self.z = {c: [] for c in self.chs}; self.R = {c: [] for c in self.chs}
        self.u = {c: [] for c in self.chs}; self.Q = {c: [] for c in self.chs}
        self.det = []; self.flow = []; self.conf = []; self.kind = []

    @property
    def n(self):
        return len(self.det)


def analyse(args, prog):
    T = dict(TUNE)
    if args.tune:
        for kv in args.tune.split(","):
            k, v = kv.split("=")
            T[k] = float(v)
    W, H, sfps, sdur = probe(args.video)
    fps = args.fps or min(sfps, 30.0)
    dur = args.dur if args.dur and args.dur > 0 else max(0.0, sdur - args.start)
    if sdur:
        dur = min(dur, max(0.0, sdur - args.start))
    total = max(1, int(round(dur * fps)))
    ow = min(640, W); oh = int(round(H * ow / W)); ow -= ow % 2; oh -= oh % 2
    pickv = tuple(float(v) for v in args.pick.split(",")) if args.pick else None
    net = YuNet()
    # small chosen face (or a click where the quick pass finds no face): decode at full resolution and look closer around it
    small_mode = False
    if pickv and args.ident and W > ow * 1.2:
        try:
            _, _, f0 = decode_frame(args)
            o0 = [to_obs(d, f0.shape[1], f0.shape[0]) for d in net.detect(f0)]
            ins = [o for o in o0 if abs(pickv[0] - o["cx"]) <= o["size"] / 2 and abs(pickv[1] - o["cy"]) <= o["_h"] / 2]
            small_mode = not ins or min(ins, key=lambda o: math.hypot(o["cx"] - pickv[0], o["cy"] - pickv[1]))["size"] * ow < T["small_px"]
        except Exception:
            small_mode = False
    fw = min(W, 1920) if (args.refine or small_mode) else ow
    fh = int(round(H * fw / W)); fw -= fw % 2; fh -= fh % 2
    cutset = set(scene_cuts(args, fps, dur))
    cmd = [FFMPEG, "-v", "error", "-ss", str(args.start), "-t", str(dur), "-i", args.video, "-vf",
           "fps=%s,scale=%d:%d" % (fps, fw, fh), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    errf = tempfile.TemporaryFile()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf, stdin=subprocess.DEVNULL, **NOWIN)
    nbytes = fw * fh * 3
    sfn = SFace() if args.ident else None
    gal, colg, oth = [], [], []   # who the chosen person is (face embeddings + colour looks) and who it is NOT (faces seen next to it)
    embc = {}
    full = None
    dt = 1.0 / fps
    maxgap = int(T["maxgap"] * fps)
    OWH[0], OWH[1] = ow, oh
    segs, cuts, shots = [], [], []
    seg = 0
    cur = None          # current Shot
    st = None           # forward filter state (predicted/filtered centre, size, roll)
    prev_gray = None
    prev_g36 = None
    reacq = 0
    rej = 0
    pick_done = False
    lost = 0
    i = 0

    idm = None          # identity memory of the tracked person (appearance + last good position/velocity)
    hsv = None
    adists = {}

    def obs_facebox(o):
        f = o.get("_face", o)
        return f["cx"] * ow, f["cy"] * oh, f["size"] * ow, f["_h"] * oh

    def desc_of(o):
        k = id(o)
        if k not in adists:
            adists[k] = app_desc(hsv, *obs_facebox(o))
        return adists[k]

    def id_parts(d):
        best = [None, None]
        for tp in (idm["T0"], idm["Te"]):
            if tp is None:
                continue
            p = app_dist_parts(tp, d)
            for k in (0, 1):
                if p[k] is not None and (best[k] is None or p[k] < best[k]):
                    best[k] = p[k]
        return best

    def id_dist(o):
        return id_parts(desc_of(o))[0]

    def id_other(o):
        """remember what the OTHER people near the target look like (up to 4)"""
        d = desc_of(o)
        if d[0] is None:
            return
        oth = idm["others"]
        for k, e in enumerate(oth):
            if app_dist_parts(e, d)[0] < 0.15:
                oth[k] = d
                return
        oth.append(d)
        del oth[:-4]

    def id_accept(o, a):
        """contested candidate: matches our memory, or (partly covered / changing face) is still clearly more like us
        than like any other person seen near the target"""
        if a <= id_thr():
            return True
        if a > T["id_hard"] or not idm["others"]:
            return False
        d = desc_of(o)
        ao = min(app_dist_parts(e, d)[0] for e in idm["others"])
        return a + T["id_margin"] < ao

    def id_thr():
        return min(0.45, max(0.20, 2 * idm["typ"] + 0.06))

    def id_thr_t():
        return min(0.60, max(0.35, 2 * idm["typT"] + 0.15))

    def id_pred(k):
        n = min(k - idm["ai"], int(T["id_cv"] * fps))
        return idm["ax"] + idm["vx"] * n, idm["ay"] + idm["vy"] * n

    def id_facebox():
        fo = idm["fo"]
        return st["x"] + fo[0] * st["s"], st["y"] + fo[1] * st["s"], fo[2] * st["s"], fo[3] * st["s"]

    def id_update(o, d, x, y, k, g, first):
        nonlocal idm
        fx, fy, fw_, fh_ = obs_facebox(o)
        s_ = o["size"] * ow
        fo = ((fx - x) / s_, (fy - y) / s_, fw_ / s_, fh_ / s_)
        if first or idm is None:
            idm = dict(T0=d if d[0] is not None else None, Te=d, typ=0.10, typT=0.10, ax=x, ay=y, ai=k, vx=0.0, vy=0.0,
                       occ=False, pn=0, cover=0, intr=-10 ** 9, g36=g, fo=fo, spike=-1, others=[])
            return
        n = k - idm["ai"]
        if n > 0:
            vx, vy = (x - idm["ax"]) / n, (y - idm["ay"]) / n
            a_ = 0.3 if n <= 3 else 0.5
            idm["vx"] += a_ * (vx - idm["vx"]); idm["vy"] += a_ * (vy - idm["vy"])
        idm.update(ax=x, ay=y, ai=k, g36=g, fo=fo, occ=False, pn=0)
        if idm["T0"] is None:
            if d[0] is not None:
                idm["T0"] = idm["Te"] = d
            return
        p = id_parts(d)
        alone = k - idm["intr"] > T["id_mem"] * fps   # nobody else near the target lately: geometry alone is trusted
        if p[0] is None or (not alone and (k - idm["intr"] <= 2 or p[0] > id_thr())):
            return                                     # contested and not a clean match: do not learn from this frame
        a_ = 0.15 if alone else 0.08
        idm["n"] = idm.get("n", 0) + 1
        idm["typ"] += (0.2 if idm["n"] <= 10 else a_) * (p[0] - idm["typ"])
        te = idm["Te"]
        nf = d[0] if te[0] is None else (1 - a_) * te[0] + a_ * d[0]
        nt = te[1]
        if d[1] is not None and (alone or p[1] is None or p[1] <= id_thr_t()):
            nt = d[1] if te[1] is None else (1 - a_) * te[1] + a_ * d[1]
            if p[1] is not None:
                idm["typT"] += a_ * (p[1] - idm["typT"])
        idm["Te"] = (nf, nt)
        if alone and idm["n"] <= 10:
            idm["T0"] = idm["Te"]                      # warm-up: the first frames of a track can be mid-transition

    def emb_of(o):
        """face embedding of an observation (None: no model / face too small / head-only)"""
        k = id(o)
        if k in embc:
            return embc[k]
        f = o.get("_face", o)
        e = None
        if sfn is not None and sfn.s is not None and o.get("kind") not in ("head", "manual") and all(n in f for n in PTS) \
                and f["size"] * fw >= T["emb_min"]:
            kp = np.array([f[n] for n in PTS], np.float32) * np.array([fw, fh], np.float32)
            try:
                e = sfn.embed(full, kp)
            except Exception:
                e = None
        embc[k] = e
        return e

    def gal_sim(o):
        if not gal:
            return None
        e = emb_of(o)
        if e is None:
            return None
        return max(float(g @ e) for g in gal)

    def oth_sim(o):
        if not oth:
            return -1.0
        e = emb_of(o)
        return -1.0 if e is None else max(float(g @ e) for g in oth)

    def who(o, near=False, absolute=True):
        """'T' = the chosen person, 'O' = someone else, None = cannot tell (no face model / too small / in between).
        near=True: the face sits where the target is predicted (only the target and the people around it compete there)"""
        st_ = gal_sim(o)
        if st_ is None:
            return None
        so_ = oth_sim(o)
        if absolute and st_ < T["emb_diff"]:
            return "O"
        if so_ >= T["emb_low"] and so_ >= st_ + T["emb_marg"]:
            return "O"
        if st_ >= T["emb_same"] and st_ >= so_ + T["emb_marg"]:
            return "T"
        if near and so_ > -1.0 and st_ >= T["emb_low"] and st_ >= so_ + T["emb_rel"]:
            return "T"
        return None

    def oth_add(o):
        e = emb_of(o)
        if e is None:
            return
        for k, g in enumerate(oth):
            if float(g @ e) > 0.8:
                return
        oth.append(e)
        del oth[:-24]

    def gal_add(o, force=False):
        e = emb_of(o)
        if e is not None:
            if not gal or (len(gal) < T["gal_max"] and max(float(g @ e) for g in gal) < 0.92):
                gal.append(e)
        if (force or len(colg) < 6) and hsv is not None:
            d = desc_of(o)
            if d[0] is not None and len(colg) < 6:
                colg.append(d)

    def col_new_ok(o):
        """face too small to recognise: does it at least look like the chosen person (face + torso colours)?"""
        if not colg or hsv is None:
            return False
        d = desc_of(o)
        best = min((app_dist_parts(c, d)[2] for c in colg if app_dist_parts(c, d)[2] is not None), default=None)
        return best is not None and best < T["col_new"]

    def acquire(obs):
        if seg == 0 and pickv:
            return pick_face(obs, pickv[0], pickv[1])
        if args.ident and T["wait_new"] and (gal or colg):
            # a new shot / the face was gone: take only the chosen person, otherwise keep waiting (no key = the panel holds)
            nonlocal hsv
            if hsv is None:
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            best, bs = None, -1.0
            cand = sorted(obs, key=lambda o: -o["size"])[:8]
            for o in cand:
                w_ = who(o)
                if w_ == "T":
                    s_ = gal_sim(o)
                    if s_ > bs:
                        best, bs = o, s_
                elif w_ is None and (not gal or emb_of(o) is None) and col_new_ok(o) and bs < 0:
                    best, bs = o, 0.0
            if best is None and T["new_lenient"] and cand:
                # one clear main face (an edit cutting between shots of the same person) that is not surely someone else
                o = cand[0]
                if who(o) != "O" and o["size"] * fw >= T["emb_min"] and all(c_["size"] < 0.5 * o["size"] for c_ in cand[1:]):
                    best = o
            if os.environ.get("FDBG_ACQ"):
                print("ACQ", i, [(round(o["cx"] * ow), round(o["size"] * ow), None if gal_sim(o) is None else round(gal_sim(o), 2), round(oth_sim(o), 2), who(o)) for o in cand],
                      "->", None if best is None else round(best["cx"] * ow), len(gal), len(oth), file=sys.stderr)
            if best is not None:
                for o in cand:          # everyone else in this frame is not the chosen person
                    if o is not best and who(o) != "T":
                        oth_add(o)
            return best
        return max(obs, key=lambda o: (round(o["size"], 2), -math.hypot(o["cx"] - 0.5, o["cy"] - 0.5)))

    def roi_obs(cx, cy, s_an):
        """detector on a full-resolution crop around (cx, cy) analysis px; returns obs in analysis-normalised units"""
        sc = fw / ow
        side = max(8.0 * s_an * sc, 192.0)
        x0, y0 = int(max(0, cx * sc - side / 2)), int(max(0, cy * sc - side / 2))
        x1, y1 = int(min(fw, cx * sc + side / 2)), int(min(fh, cy * sc + side / 2))
        if x1 - x0 < 24 or y1 - y0 < 24:
            return []
        crop = np.ascontiguousarray(full[y0:y1, x0:x1])
        cw, ch = crop.shape[1], crop.shape[0]
        return [remap(to_obs(d, cw, ch), x0, y0, cw, ch, fw, fh) for d in net.detect_bgr(crop, 0.5)]

    prev_other = []     # centres of the faces that were NOT the target in the previous frame
    while True:
        buf = p.stdout.read(nbytes)
        if len(buf) < nbytes:
            break
        full = np.frombuffer(buf, np.uint8).reshape(fh, fw, 3)
        small = full if (fw, fh) == (ow, oh) else cv2.resize(full, (ow, oh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        obs = [to_obs(d, ow, oh) for d in net.detect_bgr(small)]
        embc.clear()
        if small_mode:
            ro = []
            if st is not None and st["s"] < T["small_px"] * (CAL["face_w"] if args.head else 1.0) * 1.3:
                ro = roi_obs(st["x"], st["y"], st["s"])
            elif st is None and pickv and seg == 0 and not pick_done:
                ro = roi_obs(pickv[0] * ow, pickv[1] * oh, 16.0)
            if ro:
                obs = [o for o in obs if all(math.hypot((o["cx"] - r["cx"]) * ow, (o["cy"] - r["cy"]) * oh) > 0.5 * r["size"] * ow for r in ro)] + ro
        if args.head:
            obs = [as_head(o) for o in obs]
        g36 = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        gdiff = float(np.abs(g36 - prev_g36).mean() / 255.0) if prev_g36 is not None else 0.0
        prev_g36 = g36
        if gdiff > T["id_gd"] and idm is not None:
            # a big whole-frame change (missed cut, fast transition, flash): identity memory starts over, old behaviour meanwhile
            idm.update(spike=i, intr=-10 ** 9, occ=False, others=[], n=0, pn=0, cover=0, T0=None, typ=0.10, typT=0.10)
        if i in cutset and i > 0:
            seg += 1; cuts.append(i); cur, st, lost, prev_gray = None, None, 0, None
        # ---- flow step prev -> cur on the predicted box
        u = None
        idon = st is not None and idm is not None and args.ident and idm["T0"] is not None
        occ = idon and idm["occ"]
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV) if (st is not None and args.ident) else None
        if st is not None and args.flow and prev_gray is not None and not occ:
            A = flow_step(prev_gray, gray, st["x"], st["y"], st["s"] * T["flow_box"], st["s"] * st["hr"] * T["flow_box"], T)
            if A is not None:
                s_ = math.sqrt(abs(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]))
                if 0.8 < s_ < 1.25:
                    nx = A[0, 0] * st["x"] + A[0, 1] * st["y"] + A[0, 2]
                    ny = A[1, 0] * st["x"] + A[1, 1] * st["y"] + A[1, 2]
                    u = {"x": nx - st["x"], "y": ny - st["y"], "ls": math.log(s_),
                         "r": math.degrees(math.atan2(A[1, 0], A[0, 0]))}
        has_flow = u is not None
        if has_flow:
            st["x"] += u["x"]; st["y"] += u["y"]; st["s"] *= math.exp(u["ls"]); st["r"] += u["r"]
        if occ and i - idm["intr"] > T["id_mem"] * fps:
            idm["occ"] = occ = False      # nobody different near us for a while: back to the normal (geometric) search
        if occ:   # target hidden behind someone: constant-velocity prediction from the last good detection, no flow
            st["x"], st["y"] = id_pred(i)
        adists = {}   # id(obs) -> appearance distance to the remembered target (computed lazily)
        # ---- association
        sel = None
        if st is None and seg == 0 and pickv and not pick_done and i == 0:
            pick_done = True
            ins = [o for o in obs if abs(pickv[0] - o["cx"]) <= o["size"] / 2 and abs(pickv[1] - o["cy"]) <= o["_h"] / 2]
            if ins:
                sel = pick_face(ins, pickv[0], pickv[1])
            else:   # nothing detected at the picked point: manual head target, followed by flow until a detection takes over
                hw = args.pick_size
                if hw <= 0:   # automatic: look for the face around the click on crops of several sizes (full-res frame)
                    fo, hw = auto_pick(net, full, pickv[0], pickv[1], [o.get("_face", o) for o in obs])
                    if fo is not None:
                        sel = as_head(fo) if args.head else fo
                        if os.environ.get("FDBG_ACQ"):
                            print("AUTOPICK face", round(fo["cx"], 3), round(fo["cy"], 3), round(fo["size"] * ow, 1), "px conf", round(fo["conf"], 2), file=sys.stderr)
                    elif os.environ.get("FDBG_ACQ"):
                        print("AUTOPICK no face, head width", round(hw, 3), file=sys.stderr)
                if sel is None:
                    sel = {"cx": pickv[0], "cy": pickv[1], "size": hw, "_h": hw * 1.1 * ow / oh, "roll": 0.0, "conf": 0.5, "kind": "manual"}
        if sel is None and args.rescue and T["rescue_acq"] and st is None and not obs:
            obs = rescue_obs(net, small, full, ow, oh, T, False, i)
        if obs or sel is not None:
            if st is None and sel is not None:
                pass
            elif st is None:
                sel = acquire(obs)
            else:
                gate = 0.9 if has_flow else (min(1.0, 0.7 + 0.05 * lost) if lost <= maxgap else 4.0)
                rlo, rhi = 0.5, 2.0
                if occ:   # re-acquire behind an occluder: gate around the CV prediction, growing with time; appearance REQUIRED
                    n_ = i - idm["ai"]
                    gate = 1e9 if n_ * dt > T["id_wide"] else min(3.0, 1.0 + 0.04 * n_)
                    rlo, rhi = 0.6, 1.7

                def match(cands):
                    sc = []
                    for o in cands:
                        d = math.hypot(o["cx"] * ow - st["x"], o["cy"] * oh - st["y"]) / st["s"]
                        r = o["size"] * ow / st["s"]
                        if d > gate or r < rlo or r > rhi:
                            continue
                        sc.append((d + abs(math.log(r)), o))
                    sc.sort(key=lambda t: t[0])
                    if not idon:
                        if gal and args.ident:   # colour memory restarting (fast camera): the face model still guards the track
                            for c, o in sc:
                                if who(o, c <= 1.0, False) != "O":
                                    return o
                            return None
                        return sc[0][1] if sc else None
                    contested = occ or i - idm["intr"] <= T["id_mem"] * fps
                    if not contested:
                        if not gal or lost * dt < T["re_check"]:
                            return sc[0][1] if sc else None   # nobody else around: unchanged behaviour
                        for c, o in sc:      # found again after a while: make sure it is the same person
                            w_ = who(o, c <= 1.0)
                            if w_ == "T":
                                return o
                            if w_ == "O":
                                continue
                            if lost * dt >= T["re_strict"] and emb_of(o) is None and c > 1.0:
                                continue     # long gone, cannot recognise this face (too small / turned) and not where the target was
                            a = id_dist(o)
                            if a is None or a <= id_thr():
                                return o
                        return None
                    th = id_thr()
                    best, bs = None, 1e9
                    for c, o in sc:
                        w_ = who(o, True)
                        if w_ is None and ((occ and c > 0.6) or c > 1.0) and gal_sim(o) is not None:
                            continue     # far from the prediction / behind someone: the face itself must say "target"
                        if w_ == "O":    # another face (even in the same kit)
                            if c <= T["id_near"] and o["size"] * ow >= T["id_occ_size"] * st["s"]:
                                idm["intr"] = i
                            continue
                        if w_ == "T":   # the chosen face: colours may have changed (light, turn)
                            c += 0.3 * max(0.0, 1.0 - gal_sim(o))
                            if c < bs:
                                best, bs = o, c
                            continue
                        a = id_dist(o)
                        if a is None:
                            if occ:
                                continue
                            a = id_thr() * 0.5
                        if not id_accept(o, a):
                            if c <= T["id_near"] and o["size"] * ow >= T["id_occ_size"] * st["s"]:
                                idm["intr"] = i      # a different-looking face where the target should be
                            continue
                        c += 2.0 * a
                        if c < bs:
                            best, bs = o, c
                    return best
                sel = match(obs)
                if sel is None and gal and args.ident and lost % (2 if lost * dt < 2.0 else 4) == 0:
                    # not near the prediction: the chosen face anywhere else (whip, fast move, came back from behind someone)
                    best, bs = None, T["emb_far"]
                    for o in sorted(obs, key=lambda o: -o["size"])[:4]:
                        r_ = o["size"] * ow / st["s"]
                        if r_ < 0.4 or r_ > 2.5:
                            continue
                        es = gal_sim(o)
                        if es is not None and es >= bs and who(o) == "T":
                            best, bs = o, es
                    if best is not None:
                        sel = best; rej = 0; far = True
                        st["x"], st["y"] = sel["cx"] * ow, sel["cy"] * oh
                        if occ:
                            idm["occ"] = occ = False
                if st.get("prov"):
                    if sel is not None:
                        st["prov"] = False        # a real face confirmed the pose-acquired target
                    else:
                        cur, st, lost, prev_gray, reacq, rej = None, None, 0, None, 0, 0   # pose-acquired target was wrong: restart in the same shot
                        sel = acquire(obs)
                jump = sel is None and lost == 0 and not has_flow and gdiff > T["cut_gd"]
                reacq = reacq + 1 if sel is None else 0
                if sel is None and reacq >= T["reacq_n"] and lost * dt >= (T["reacq_lost"] if not has_flow else T["reacq_flow"]):
                    jump = True   # soft cut: the face is gone for good, take the largest face now visible
                    if idon and (occ or i - idm["intr"] <= T["id_mem"] * fps) and idm["spike"] < idm["ai"]:
                        jump = False  # no sudden frame change and someone else is around: keep waiting for OUR person (ok:false meanwhile)
                if sel is not None and lost == 0 and st is not None:
                    jump = gdiff > T["cut_gd"] and (abs(sel["cx"] * ow - st["x"]) > 0.25 * ow or abs(sel["cy"] * oh - st["y"]) > 0.25 * oh
                            or max(sel["size"] * ow / st["s"], st["s"] / (sel["size"] * ow)) > 2.5)
                if jump:
                    seg += 1; cuts.append(i); cur, st, lost, prev_gray, reacq, rej = None, None, 0, None, 0, 0
                    sel = acquire(obs)
        if sel is None and args.head and ((st is None and i % 2 == 0 and not (pickv and seg == 0 and not pick_done)) or (st is not None and lost * dt < T["maxgap"] and lost % 2 == 0)):
            hs = pose_heads(small, ow, oh)
            if st is None:
                if hs:
                    sel = acquire(hs)
            else:
                hs = [apply_off(h, st["off"]) for h in hs]
                gate = 0.45  # pose heads are noisy and neighbours are close: stay tight
                best, bs = None, 1e9
                for o in hs:
                    d = math.hypot(o["cx"] * ow - st["x"], o["cy"] * oh - st["y"]) / st["s"]
                    r = o["size"] * ow / st["s"]
                    if d > gate or r < 0.6 or r > 1.7:
                        continue
                    c = d + abs(math.log(r))
                    if c < bs:
                        best, bs = o, c
                sel = best
        if sel is None and st is not None and args.rescue and lost * dt < T["maxgap"] and lost % 2 == 0:
            gate = 0.9 if has_flow else min(1.0, 0.7 + 0.05 * lost)
            best, bs = None, 1e9
            for o in [as_head(x) if args.head else x for x in rescue_obs(net, small, full, ow, oh, T, True, i)]:
                d = math.hypot(o["cx"] * ow - st["x"], o["cy"] * oh - st["y"]) / st["s"]
                r = o["size"] * ow / st["s"]
                if d > gate or r < 0.5 or r > 2.0:
                    continue
                if idon and (occ or i - idm["intr"] <= T["id_mem"] * fps):
                    a = id_dist(o)
                    if a is None or a > id_thr():
                        continue
                if gal and args.ident and who(o, d <= 1.0, False) == "O":
                    continue
                c = d + abs(math.log(r))
                if c < bs:
                    best, bs = o, c
            sel = best
        # ---- identity: intruders near the target, occlusion detection
        idon = idon and st is not None and idm is not None
        if idon:
            near = T["id_near"] * st["s"]
            for o in obs:
                if o is sel:
                    continue
                dd = math.hypot(o["cx"] * ow - st["x"], o["cy"] * oh - st["y"])
                if dd < near and o["size"] * ow >= T["id_occ_size"] * st["s"]:   # smaller faces are behind us: cannot cover us
                    a = id_dist(o)
                    w_ = who(o) if (a is not None and a <= id_thr()) else None
                    if a is None or a > id_thr() or w_ == "O":
                        idm["intr"] = i
                        if a is not None and dd > T["id_cover"] * st["s"]:
                            id_other(o)
                        if sel is None and dd < T["id_cover"] * st["s"]:
                            idm["cover"] += 1     # a different face sits on our target and the target is not found
            if sel is None and not idm["occ"]:
                hit = idm["cover"] > 0
                if not hit and lost < T["id_patch_max"] * fps and i - idm["intr"] <= T["id_patch_intr"] * fps:
                    fx, fy, fw_, fh_ = id_facebox()
                    pd = id_parts(app_desc(hsv, fx, fy, fw_, fh_))
                    if pd[0] is not None and pd[1] is not None and pd[0] > id_thr() and pd[1] > id_thr_t():
                        idm["pn"] += 1           # face AND torso region both changed: someone is in front
                    else:
                        idm["pn"] = 0
                    hit = idm["pn"] >= 3
                if hit:
                    idm["occ"] = True; occ = True
                    if cur is not None:      # the last few flow frames already followed the occluder: drop them
                        for k in range(1, min(len(cur.flow), lost + 1, int(0.3 * fps) + 1)):
                            if not cur.det[-k]:
                                cur.flow[-k] = False
                    st["x"], st["y"] = id_pred(i)
                    has_flow = False; u = None
            idm["cover"] = 0
        sel_desc = None
        if args.ident and sel is not None and sel.get("kind") not in ("head", "manual"):
            if hsv is None:
                hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            sel_desc = desc_of(sel)
        if os.environ.get("FDBG") and int(os.environ["FDBG"].split(",")[0]) <= i <= int(os.environ["FDBG"].split(",")[1]):
            print("DBG", i, "gd", round(gdiff, 3), "seg", seg, "st", None if st is None else (round(st["x"]), round(st["y"]), round(st["s"])), "lost", lost, "flow", has_flow,
                  "obs", [(round(o["cx"] * ow), round(o["cy"] * oh), round(o["size"] * ow)) for o in obs], "sel", None if sel is None else (sel.get("kind"), round(sel["cx"] * ow), round(sel["size"] * ow)), "id", None if idm is None else (idm["occ"], i - idm["intr"], round(idm["typ"], 3), [None if id_parts(desc_of(o))[0] is None else round(id_parts(desc_of(o))[0], 2) for o in obs] if hsv is not None and idm.get("T0") is not None else None),
                  "emb", [(None if gal_sim(o) is None else round(gal_sim(o), 2), round(oth_sim(o), 2), who(o, True)) for o in obs], len(gal), len(oth), file=sys.stderr)
        if sel is not None and args.refine and sel.get("kind") not in ("head", "manual"):
            if args.head:
                sel = as_head(refine_obs(net, full, sel["_face"], T))
            else:
                sel = refine_obs(net, full, sel, T)
        # calibrate face->pose head offset every 6th face frame
        if sel is not None and sel.get("kind") == "face" and args.head and st is not None and i % 6 == 0:
            for h in pose_heads(small, ow, oh):
                if math.hypot((h["cx"] - sel["cx"]) * ow, (h["cy"] - sel["cy"]) * oh) < 0.6 * sel["size"] * ow and 0.6 < h["size"] / sel["size"] < 1.7:
                    o_ = st["off"]; a_ = 0.3 if o_["n"] else 1.0
                    o_["dx"] += a_ * ((h["cx"] - sel["cx"]) / sel["size"] - o_["dx"])
                    o_["dy"] += a_ * ((h["cy"] - sel["cy"]) * oh / (sel["size"] * ow) - o_["dy"])
                    o_["dw"] += a_ * (math.log(h["size"] / sel["size"]) - o_["dw"]); o_["n"] += 1
                    break
        # ---- record this frame in the shot
        if sel is not None and st is None:
            cur = Shot(i); shots.append((seg, cur)); idm = None
            s_px = sel["size"] * ow
            st = {"x": sel["cx"] * ow, "y": sel["cy"] * oh, "s": s_px, "r": sel["roll"], "hr": sel["_h"] * oh / s_px, "off": {"dx": 0.0, "dy": 0.0, "dw": 0.0, "n": 0}, "prov": sel.get("kind") == "head", "manual": sel.get("kind") == "manual"}
            for c in cur.chs:
                cur.Q[c].append(0.0); cur.u[c].append(0.0)
            use, first = True, True
        elif st is not None:
            use, first = sel is not None, False
            sp = st["s"]
            for c in CH_MAIN:
                if has_flow:
                    q = {"x": T["qf"], "y": T["qf"], "ls": T["qfs"], "r": T["qfr"]}[c]
                elif args.flow:
                    q = {"x": T["qbad"] * sp, "y": T["qbad"] * sp, "ls": T["qbads"], "r": T["qbadr"]}[c]
                else:
                    q = {"x": T["qrw"] * sp, "y": T["qrw"] * sp, "ls": T["qrws"], "r": T["qrwr"]}[c]
                cur.Q[c].append(q * q); cur.u[c].append(u[c] if has_flow else 0.0)
            for c in cur.chs[4:]:
                cur.Q[c].append(T["qo"] ** 2); cur.u[c].append(0.0)
            if use and has_flow:
                lim = T["gate_min"] * sp
                if abs(sel["cx"] * ow - st["x"]) > lim or abs(sel["cy"] * oh - st["y"]) > lim:
                    rej += 1
                    if rej < 3:
                        use = False   # detector disagrees with a trusted flow prediction: treat as outlier
                    else:
                        rej = 0       # ...unless it keeps disagreeing: then the flow has drifted, trust the detector
                        st["x"], st["y"] = sel["cx"] * ow, sel["cy"] * oh
                else:
                    rej = 0
        if st is not None:
            if use:
                s_px = sel["size"] * ow
                Rc = (T["rc"] * s_px) ** 2
                vals = {"x": sel["cx"] * ow, "y": sel["cy"] * oh, "ls": math.log(s_px), "r": sel["roll"]}
                Rs = {"x": Rc, "y": Rc, "ls": T["rs"] ** 2, "r": T["rr"] ** 2}
                cf = max(sel["conf"], 0.3)
                headonly = sel.get("kind") in ("head", "manual")
                if headonly:
                    Rs = {"x": Rc * 4, "y": Rc * 4, "ls": (T["rs"] * 2) ** 2, "r": 1.0}
                for c in CH_MAIN:
                    cur.z[c].append(None if (headonly and c == "r") else vals[c]); cur.R[c].append(Rs[c] / cf)
                for pn in PTS:
                    for ax_, (pi_, ci_, dim_) in (("x", (0, "cx", ow)), ("y", (1, "cy", oh))):
                        cur.z[pn + ax_].append(None if headonly else (sel[pn][pi_] - sel[ci_]) * dim_ / s_px)
                        cur.R[pn + ax_].append(T["ro"] ** 2)
                if "fcx" in sel:
                    cur.z["fx"].append((sel["fcx"] - sel["cx"]) * ow / s_px); cur.z["fy"].append((sel["fcy"] - sel["cy"]) * oh / s_px)
                else:
                    cur.z["fx"].append(None); cur.z["fy"].append(None)
                cur.R["fx"].append(T["ro"] ** 2); cur.R["fy"].append(T["ro"] ** 2)
                if not first:   # light forward correction (the final answer comes from RTS)
                    kg = 0.5 if has_flow else 0.9
                    st["x"] += kg * (vals["x"] - st["x"]); st["y"] += kg * (vals["y"] - st["y"])
                    st["s"] += kg * (s_px - st["s"]); st["r"] += kg * (vals["r"] - st["r"])
                st["hr"] = sel["_h"] * oh / (sel["size"] * ow)
                if sel_desc is not None:
                    id_update(sel, sel_desc, vals["x"], vals["y"], i, g36, first)
                if args.ident and sel.get("kind") not in ("head", "manual"):
                    if seg == 0 and (first or (len(gal) < 3 and i - cur.i0 < fps)):
                        gal_add(sel, force=first)          # the person the user clicked: trusted
                    elif i % int(T["emb_every"]) == 0:
                        alone = idm is None or i - idm["intr"] > T["id_mem"] * fps
                        w_ = who(sel)
                        if (alone and w_ != "O" and (seg == 0 or w_ == "T")) or w_ == "T" or (not gal and alone):
                            gal_add(sel)
                    if gal and i % int(T["emb_every"]) == 0 and sel.get("kind", "face") == "face":
                        # faces next to the confirmed target in the same frame are other people: remember them
                        if who(sel) != "O":
                            for o in sorted([o for o in obs if o is not sel], key=lambda o: -o["size"])[:4]:
                                if who(o) != "T":
                                    oth_add(o)
                lost = 0
            else:
                for c in cur.chs:
                    cur.z[c].append(None); cur.R[c].append(1.0)
                lost += 1
            cur.det.append(bool(use)); cur.flow.append(True if first else has_flow)
            if use and sel.get("kind") in ("face", "head", None):
                st["manual"] = False
            cur.kind.append(sel.get("kind", "face") if use else ("manual" if st.get("manual") else "flow"))
            cur.conf.append(sel["conf"] if use else 0.0)
        segs.append(seg)
        prev_other = [(o["cx"], o["cy"]) for o in obs if o is not sel]
        prev_gray = gray
        i += 1
        prog.write("%d/%d" % (min(i, total), total))
    p.wait()
    if i == 0:
        raise RuntimeError("no frames decoded " + (errf.seek(0) or errf.read()).decode(errors="replace").strip()[:300])
    # ---- per-shot RTS smoothing + reachability of flow-only frames
    out = [None] * i
    for sg, sh in shots:
        n = sh.n
        sm = {c: rts(sh.z[c], sh.R[c], sh.u[c], sh.Q[c], 1e6) for c in sh.chs}
        det = sh.det
        can = args.fill and args.flow
        fok = [False] * n; age = 0
        for k in range(n):
            if det[k]:
                age = 0; fok[k] = True
            elif can and k > 0 and sh.flow[k] and fok[k - 1] and age + 1 <= maxgap:
                age += 1; fok[k] = True
            else:
                age = 10 ** 9
        bok = [False] * n; age = 0
        for k in range(n - 1, -1, -1):
            if det[k]:
                age = 0; bok[k] = True
            elif can and k + 1 < n and sh.flow[k + 1] and bok[k + 1] and age + 1 <= maxgap:
                age += 1; bok[k] = True
            else:
                age = 10 ** 9
        dl = [None] * n; last = None
        for k in range(n):
            if det[k]: last = k
            dl[k] = last
        dr = [None] * n; nxt = None
        for k in range(n - 1, -1, -1):
            if det[k]: nxt = k
            dr[k] = nxt
        for k in range(n):
            if not (det[k] or fok[k] or bok[k]):
                continue
            o = {c: sm[c][k] for c in sh.chs}
            sz = math.exp(o["ls"])
            ob = {"cx": o["x"] / ow, "cy": o["y"] / oh, "size": sz / ow, "roll": o["r"], "isdet": det[k], "kind": sh.kind[k] if (det[k] or sh.kind[k] == "manual") else "flow"}
            ob["fcx"] = ob["cx"] + o["fx"] * sz / ow; ob["fcy"] = ob["cy"] + o["fy"] * sz / oh
            for pn in PTS:
                ob[pn] = [ob["cx"] + o[pn + "x"] * sz / ow, ob["cy"] + o[pn + "y"] * sz / oh]
            if det[k]:
                ob["conf"] = sh.conf[k]
            else:
                dist = min(abs(j - k) for j in (dl[k], dr[k]) if j is not None)
                ob["conf"] = 0.5 * max(0.1, 1 - dist / max(1, maxgap))
                ob["gapframes"] = dist
            out[sh.i0 + k] = ob
    if not (args.flow and args.fill):
        _legacy_fill(out, segs, dt)
    frames = []
    for k in range(i):
        t = round(args.start + k * dt, 4)
        o = out[k]
        if o is None:
            frames.append({"t": t, "ok": False, "seg": segs[k]})
            continue
        cl = lambda v: min(1.0, max(0.0, v))
        f = {"t": t, "ok": True, "cx": r4(cl(o["cx"])), "cy": r4(cl(o["cy"])), "size": r4(o["size"]),
             "roll": round(max(-180, min(180, o["roll"])), 2), "conf": round(o["conf"], 3), "seg": segs[k]}
        for key in PTS:
            f[key] = [r4(cl(o[key][0])), r4(cl(o[key][1]))]
        if args.head and "fcx" in o:
            f["kind"] = o.get("kind", "flow"); f["fcx"] = r4(cl(o["fcx"])); f["fcy"] = r4(cl(o["fcy"]))
        if o.get("isdet"):
            f["track"] = "det"
        else:
            f["track"] = "flow"
            if o.get("gapframes", 99) * dt <= GAP_MAX + 1e-6:
                f["interp"] = True
        frames.append(f)
    return {"engine": "vsvx-face-lab", "video": args.video, "srcW": W, "srcH": H, "fps": round(fps, 4),
            "start": args.start, "frames": frames,
            "cuts": [round(args.start + c * dt, 4) for c in cuts], "segs": seg_summary(frames, segs, args.start, dt),
            "version": VERSION, **({"identity": 2, "idmodel": bool(sfn and sfn.s is not None), "small": small_mode} if args.ident else {})}


def _legacy_fill(out, segs, dt):
    """Linear interpolation of gaps <= GAP_MAX inside a shot (used when flow fill is off)."""
    n = len(out); k = 0
    while k < n:
        if out[k] is None and k > 0 and out[k - 1] is not None:
            j = k
            while j < n and out[j] is None:
                j += 1
            if j < n and (j - k + 1) * dt <= GAP_MAX + 1e-6 and segs[k - 1] == segs[j]:
                a, b = out[k - 1], out[j]
                for m in range(k, j):
                    f = (m - k + 1) / (j - k + 1)
                    o = {"conf": min(a["conf"], b["conf"]) * 0.5, "isdet": False, "gapframes": 0}
                    for c in ("cx", "cy", "size", "roll"):
                        o[c] = a[c] + (b[c] - a[c]) * f
                    for pn in PTS:
                        o[pn] = [a[pn][d] + (b[pn][d] - a[pn][d]) * f for d in (0, 1)]
                    out[m] = o
            k = j
        else:
            k += 1


def seg_summary(frames, segs, start, dt):
    out = []
    for s in range(max(segs) + 1):
        ix = [k for k, v in enumerate(segs) if v == s]
        out.append({"seg": s, "t0": round(start + ix[0] * dt, 4), "t1": round(start + (ix[-1] + 1) * dt, 4),
                    "found": round(sum(1 for k in ix if frames[k]["ok"]) / len(ix), 3)})
    return out


def r4(v):
    return round(float(v), 5)


def selftest(args):
    fps = args.fps or 30.0
    n = int(round((args.dur or 5.0) * fps))
    frames = []
    for i in range(n):
        t = round(args.start + i / fps, 4)
        if 60 <= i < 75 and n > 100:
            frames.append({"t": t, "ok": False})  # 0.5 s gap
            continue
        a = i / fps
        cx = 0.5 + 0.2 * math.sin(a)
        cy = 0.45 + 0.1 * math.cos(a * 1.3)
        size = 0.2 + 0.02 * math.sin(a * 2)
        roll = 10 * math.sin(a * 1.7)
        r = math.radians(roll)
        e = size * 0.25

        def pt(dx, dy):
            return [r4(cx + dx), r4(cy + dy)]
        f = {"t": t, "ok": True, "cx": r4(cx), "cy": r4(cy), "size": r4(size), "roll": round(roll, 2), "conf": 0.9,
             "le": pt(-e * math.cos(r), -e * math.sin(r) - 0.03), "re": pt(e * math.cos(r), e * math.sin(r) - 0.03),
             "nose": pt(0, 0.02), "ml": pt(-e * 0.7, 0.08), "mr": pt(e * 0.7, 0.08)}
        if 55 <= i < 58 and n > 100:
            f["interp"] = True
        frames.append(f)
    segs = [1 if (n > 100 and i >= 100) else 0 for i in range(n)]
    for f, sg in zip(frames, segs):
        f["seg"] = sg
    dt = 1.0 / fps
    return {"engine": "vsvx-face-lab", "video": args.video or "selftest", "srcW": 1920, "srcH": 1080,
            "fps": fps, "start": args.start, "frames": frames,
            "cuts": [round(args.start + 100 * dt, 4)] if n > 100 else [], "segs": seg_summary(frames, segs, args.start, dt)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=0.0)
    ap.add_argument("--fps", type=float, default=0.0)
    ap.add_argument("--out")
    ap.add_argument("--progress")
    ap.add_argument("--pick")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--faces", action="store_true", help="detect faces on one frame at --start, write faces.json")
    ap.add_argument("--refine", type=int, default=1, help="1 = sub-pixel refinement on a full-res crop")
    ap.add_argument("--flow", type=int, default=1, help="1 = optical-flow motion model + Kalman/RTS fusion")
    ap.add_argument("--fill", type=int, default=1, help="1 = follow the face by flow through detector gaps (<=3 s)")
    ap.add_argument("--rescue", type=int, default=1, help="1 = second detection pass (CLAHE / tracker-gated low threshold / tiles) when the first finds nothing")
    ap.add_argument("--head", type=int, default=1, help="1 = track the whole HEAD (face->head box, pose fallback, flow through turn-aways); 0 = face centre")
    ap.add_argument("--pick-size", type=float, default=0.0, help="head width (fraction of frame width) of a MANUAL target when --pick is not inside a detected face/head; 0 = automatic (default)")
    ap.add_argument("--ident", type=int, default=1, help="1 = keep the chosen person through occlusions (appearance memory + predicted gating); 0 = old behaviour")
    ap.add_argument("--ffmpeg", help="path to the ffmpeg executable (default: $FACE_FFMPEG or ffmpeg on PATH)")
    ap.add_argument("--tune", help="k=v,k=v overrides of TUNE constants (lab only)")
    ap.add_argument("--raw", action="store_true", help="debug: add unsmoothed values as frame.raw")
    ap.add_argument("--version", action="version", version="vsvx-face-engine " + VERSION)
    for st_ in (sys.stdout, sys.stderr):
        if st_ is not None and hasattr(st_, 'reconfigure'):
            st_.reconfigure(errors='replace')   # never die on a non-ASCII path in an error message
    args = ap.parse_args()
    global FFMPEG
    if args.ffmpeg:
        FFMPEG = args.ffmpeg
    if not args.out:
        ap.error("--out is required")
    prog = Progress(args.progress)
    if args.faces:
        try:
            if not args.selftest and (not args.video or not os.path.exists(args.video)):
                raise RuntimeError("video not found")
            atomic_json(faces_mode(args), args.out)
        except Exception as e:
            print("ERROR:", e, file=sys.stderr)
            sys.exit(1)
        return
    try:
        if args.selftest:
            res = selftest(args)
        else:
            if not args.video or not os.path.exists(args.video):
                raise RuntimeError("video not found")
            res = analyse(args, prog)
        total = len(res["frames"])
        atomic_json(res, args.out)
        prog.write("%d/%d\nEND" % (total, total), force=True)
    except Exception as e:
        prog.write("ERROR: %s" % str(e).replace("\n", " ")[:300], force=True)
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
