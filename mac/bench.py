"""Speed of the background models on a Mac: processor against CoreML, half against full precision. Prints seconds per picture and the difference to the reference."""
import sys, time, os, numpy as np, onnxruntime as ort
ort.set_default_logger_severity(3)
CPU = ['CPUExecutionProvider']; ML = [('CoreMLExecutionProvider', {}), 'CPUExecutionProvider']; MLS = [('CoreMLExecutionProvider', {'RequireStaticInputShapes': '1'}), 'CPUExecutionProvider']
def run(label, path, shape, prov, ref=None, seq=None, pattern=False):
    try:
        o = ort.SessionOptions(); o.enable_mem_pattern = pattern
        if seq: o.intra_op_num_threads = seq
        t = time.time(); s = ort.InferenceSession(path, o, providers=prov); load = time.time() - t
        i = s.get_inputs()[0]; x = np.random.RandomState(1).randn(*shape).astype(np.float16 if 'float16' in i.type else np.float32)
        ts = []; t0 = time.time()
        for _ in range(4):
            t = time.time(); y = s.run(None, {i.name: x})[0]; ts.append(time.time() - t)
            if time.time() - t0 > 60: break
        y = y.astype(np.float32); d = '' if ref is None else ' | difference %.4f' % np.abs(y - ref).mean()
        print('BENCH %-34s load %5.1f s | first %6.2f s | then %6.2f s%s' % (label, load, ts[0], min(ts), d), flush=True); return y
    except Exception as e: print('BENCH %-34s FAILED %s' % (label, str(e)[:160].replace('\n', ' ')), flush=True)
print('BENCH cores', os.cpu_count(), ort.__version__, ort.get_available_providers())
m, b16, b32 = 'models/modnet_model.onnx', 'models/birefnet_lite_model_fp16.onnx', 'models/birefnet_lite_model.onnx'
S = (1, 3, 640, 1152)
r = run('modnet cpu', m, S, CPU); run('modnet cpu mem pattern', m, S, CPU, r, pattern=True); run('modnet cpu 1152x640 -> 512', m, (1, 3, 512, 896), CPU)
run('modnet coreml', m, S, ML, r); run('modnet coreml static', m, S, MLS, r)
B = (1, 3, 1024, 1024)
r = run('birefnet full cpu', b32, B, CPU); run('birefnet half cpu', b16, B, CPU, r); run('birefnet full coreml', b32, B, ML, r)
