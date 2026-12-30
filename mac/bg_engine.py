"""VSVX background engine: writes a grayscale matte (white = keep) for a video or a picture.
  bg-engine --in FILE --out DIR [--model auto|fast|best] [--start SEC] [--dur SEC] [--still] [--size N] [--smooth F]
Output: DIR/m_00001.png, m_00002.png ... (--still: DIR/matte.png). Stdout: PROGRESS n/total, then DONE n fps w h, or ERROR text."""
import argparse, os, sys, time
import cv2, numpy as np, onnxruntime as ort
ort.set_default_logger_severity(3)

HERE = os.path.dirname(os.path.abspath(sys.argv[0] if getattr(sys, 'frozen', False) else __file__))
MODELS = {'fast': 'modnet_model.onnx', 'best': 'birefnet_lite_model_fp16.onnx'}

OUT = None

def say(*a):
    print(*a, flush=True)
    if a and a[0] in ('DONE', 'ERROR') or (a and str(a[0]).startswith(('DONE', 'ERROR'))):  # the panel reads this file: CEP can lose stdout
        try:
            os.makedirs(OUT, exist_ok=True)
            open(os.path.join(OUT, 'done.txt'), 'w', encoding='utf8').write(' '.join(str(x) for x in a))
        except Exception:
            pass

def die(msg):
    say('ERROR', msg); sys.exit(1)

def session(path):
    o = ort.SessionOptions(); o.enable_mem_pattern = False  # DirectML needs this off
    prov = [p for p in ('DmlExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
    try:
        return ort.InferenceSession(path, o, providers=prov)
    except Exception:
        return ort.InferenceSession(path, providers=['CPUExecutionProvider'])

class Matter:
    def __init__(self, kind, size):
        self.kind, self.size = kind, size
        f = os.path.join(HERE, 'models', MODELS[kind])
        if not os.path.isfile(f):
            die('model missing: ' + MODELS[kind])
        self.s = session(f)
        i = self.s.get_inputs()[0]
        self.name, self.half = i.name, 'float16' in i.type

    def run(self, bgr):
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.kind == 'fast':  # MODNet: any size, multiple of 32, (x-0.5)/0.5
            k = self.size / min(h, w)
            W, H = max(32, round(w * k / 32) * 32), max(32, round(h * k / 32) * 32)
            x = (cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - .5) / .5
        else:  # BiRefNet: fixed 1024, ImageNet normalisation
            x = (cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - [.485, .456, .406]) / [.229, .224, .225]
        x = x.transpose(2, 0, 1)[None].astype(np.float16 if self.half else np.float32)
        a = self.s.run(None, {self.name: x})[0][0, 0].astype(np.float32)
        if self.kind == 'best':
            a = 1 / (1 + np.exp(-a))
        return cv2.resize(np.clip(a, 0, 1), (w, h), interpolation=cv2.INTER_CUBIC)

def png(path, a, frame=None):
    """matte only (grey), or with a frame: the frame itself with the matte as its alpha (a cut-out)"""
    m = (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    img = m if frame is None else np.dstack([frame, m])
    if not cv2.imwrite(path, img, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        die('cannot write ' + path)

class Sky:
    """light CPU sky remover (no model): bluish or bright-grey, smooth areas that connect to the top edge; returns 1 = keep (not sky)"""
    def run(self, bgr):
        h, w = bgr.shape[:2]
        k = min(1, 640 / max(h, w))
        sm = cv2.resize(bgr, (max(8, int(w * k)), max(8, int(h * k))), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(cv2.GaussianBlur(sm, (0, 0), 1.5), cv2.COLOR_BGR2HSV)
        H, S, V = hsv[..., 0].astype(np.int32), hsv[..., 1].astype(np.int32), hsv[..., 2].astype(np.int32)
        blue = (H >= 85) & (H <= 135) & (S >= 30) & (V >= 70)
        grey = (S <= 45) & (V >= 150)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        tex = cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.2), cv2.CV_32F)), (0, 0), 2)
        cand = ((blue | grey) & (tex < 6)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, lab = cv2.connectedComponents(cand, connectivity=4)
        top = np.unique(lab[0][lab[0] > 0])
        sky = np.isin(lab, top).astype(np.float32) if len(top) else np.zeros(cand.shape, np.float32)
        sky = cv2.GaussianBlur(sky, (0, 0), 1.5)
        return cv2.resize(1 - sky, (w, h), interpolation=cv2.INTER_CUBIC)

def probe_frame(a):
    """the first picture the job will see (the still itself, or the video frame at --start)"""
    if a.still:
        return cv2.imread(a.src, cv2.IMREAD_COLOR)
    cap = cv2.VideoCapture(a.src)
    if not cap.isOpened(): return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    if a.start: cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(a.start * fps)))
    ok, f = cap.read(); cap.release()
    return f if ok else None

def pick(a):
    """auto: the fast people model first; if it finds (almost) nothing the picture has no person, so use the any-object model"""
    fast = Matter('fast', a.size)
    f = probe_frame(a)
    if f is None or (fast.run(f) > .5).mean() >= .02:
        return fast
    if not os.path.isfile(os.path.join(HERE, 'models', MODELS['best'])):
        die('No person found, and the any-object model is not installed.')
    best = Matter('best', a.size)  # ponytail: only the first frame decides; a person who walks in later is not noticed, use --model fast then
    if (best.run(f) > .5).mean() < .01:
        die('Nothing to cut out was found. Try a picture with a clear subject.')
    return best

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--in', dest='src', required=True); p.add_argument('--out', required=True)
    p.add_argument('--model', default='auto', choices=['auto', 'sky'] + list(MODELS)); p.add_argument('--start', type=float, default=0)
    p.add_argument('--dur', type=float, default=0); p.add_argument('--still', action='store_true'); p.add_argument('--cut', action='store_true')  # --cut: write the picture with the matte as alpha (cut.png / c_00001.png)
    p.add_argument('--size', type=int, default=640)    # calibration knob: shorter side the fast model sees
    p.add_argument('--smooth', type=float, default=.25)  # 0 = off; blends with the previous matte where it barely moved
    a = p.parse_args()
    global OUT
    OUT = a.out
    os.makedirs(a.out, exist_ok=True)
    m = Sky() if a.model == 'sky' else pick(a) if a.model == 'auto' else Matter(a.model, a.size)
    if a.still:
        img = cv2.imread(a.src, cv2.IMREAD_COLOR)
        if img is None: die('cannot read picture')
        png(os.path.join(a.out, 'cut.png' if a.cut else 'matte.png'), m.run(img), img if a.cut else None); say('DONE 1 0', img.shape[1], img.shape[0], 0); return
    cap = cv2.VideoCapture(a.src)
    if not cap.isOpened(): die('cannot open video')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    first = int(round(a.start * fps))
    last = first + int(round(a.dur * fps)) if a.dur > 0 else total
    if total: last = min(last, total)
    if first: cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    n, prev, w, h, t0 = 0, None, 0, 0, time.time()
    while first + n < last or not total and a.dur <= 0:
        ok, f = cap.read()
        if not ok: break
        h, w = f.shape[:2]
        al = m.run(f)
        if prev is not None and a.smooth > 0:
            still = np.abs(al - prev) < .2
            al = np.where(still, al * (1 - a.smooth) + prev * a.smooth, al)
        prev = al; n += 1
        png(os.path.join(a.out, ('c_%05d.png' if a.cut else 'm_%05d.png') % n), al, f if a.cut else None)
        say('PROGRESS %d/%d' % (n, max(last - first, n)))
    if not n: die('no frames could be read')
    say('DONE %d %.4f %d %d %d' % (n, fps, w, h, first))

if __name__ == '__main__':
    try: main()
    except SystemExit: raise
    except Exception as e: die(str(e)[:300])
