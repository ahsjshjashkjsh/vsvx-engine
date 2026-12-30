"""Schema check. Usage: python contract_test.py [result.json ...]  (no args: runs --selftest first)"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
PTS = ["le", "re", "nose", "ml", "mr"]
def num01(v): return isinstance(v, (int, float)) and 0 <= v <= 1
def check(path):
    d = json.load(open(path))
    assert d["engine"] == "vsvx-face-lab"
    assert isinstance(d["video"], str) and isinstance(d["srcW"], int) and isinstance(d["srcH"], int)
    assert isinstance(d["fps"], (int, float)) and d["fps"] > 0 and isinstance(d["start"], (int, float))
    fr = d["frames"]; assert isinstance(fr, list) and fr
    last = -1
    for f in fr:
        assert isinstance(f["t"], (int, float)) and f["t"] > last; last = f["t"]
        assert isinstance(f["ok"], bool)
        if f["ok"]:
            for k in ("cx", "cy", "conf"): assert num01(f[k]), (k, f)
            assert isinstance(f["size"], (int, float)) and 0 < f["size"] <= 1.5
            assert isinstance(f["roll"], (int, float)) and -180 <= f["roll"] <= 180
            for k in PTS: assert len(f[k]) == 2 and all(num01(x) for x in f[k]), (k, f)
            if "interp" in f: assert f["interp"] is True
            if "track" in f: assert f["track"] in ("det", "flow")
            if "kind" in f: assert f["kind"] in ("face", "head", "flow", "manual")
            if "fcx" in f: assert num01(f["fcx"]) and num01(f["fcy"])
        else:
            assert not any(k in f for k in ["cx", "cy", "size", "roll", "conf"] + PTS)
    cuts = d["cuts"]; assert cuts == sorted(cuts) and all(isinstance(x, (int, float)) for x in cuts)
    nseg = len(cuts) + 1 if False else max(f["seg"] for f in fr) + 1
    assert all(isinstance(f["seg"], int) and f["seg"] >= 0 for f in fr)
    assert [f["seg"] for f in fr] == sorted(f["seg"] for f in fr), "seg must be non-decreasing"
    assert len(d["segs"]) == nseg
    for s in d["segs"]:
        assert set(s) == {"seg", "t0", "t1", "found"} and s["t1"] > s["t0"] and 0 <= s["found"] <= 1
    assert len(cuts) == nseg - 1
    print("OK", path, len(fr), "frames", sum(f["ok"] for f in fr), "ok")
def check_faces(path):
    d = json.load(open(path))
    assert d["engine"] == "vsvx-face-lab" and isinstance(d["srcW"], int) and isinstance(d["srcH"], int)
    assert isinstance(d["faces"], list) and len(d["faces"]) <= 12
    last = 9
    for f in d["faces"]:
        for k in ("x", "y", "w", "h", "cx", "cy", "conf"): assert num01(f[k]), (k, f)
        assert f["x"] + f["w"] <= 1.0001 and f["y"] + f["h"] <= 1.0001 and f["w"] >= 0.02 and f["conf"] >= 0.6
        a = f["w"] * f["h"]; assert a <= last + 1e-9; last = a
    print("OK faces", path, len(d["faces"]))
if __name__ == "__main__":
    if len(sys.argv) > 1:
        for p in sys.argv[1:]:
            (check_faces if "faces" in json.load(open(p)) else check)(p)
    else:
        out = os.path.join(tempfile.gettempdir(), "face_selftest.json"); pr = out + ".progress"
        subprocess.check_call([sys.executable, os.path.join(HERE, "face_engine.py"), "--selftest", "--dur", "5", "--out", out, "--progress", pr])
        assert open(pr).read().strip().endswith("END")
        check(out)
        fo = out + ".faces.json"
        subprocess.check_call([sys.executable, os.path.join(HERE, "face_engine.py"), "--faces", "--selftest", "--out", fo])
        check_faces(fo)
