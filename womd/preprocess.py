"""WOMD Scenario TFRecords + WOMD-Reasoning JSON  ->  compact, ego-centric numpy arrays.

Only scenes that have a WOMD-R record are kept. Each shard is streamed (downloaded, parsed,
deleted), so the full ~TB dataset never sits on disk. Output per split:
    processed/<split>.npz          arrays (N, ...)
    processed/<split>_meta.csv     sid, ego id, cur_idx, speed, ...
    processed/<split>_qa.jsonl     raw Q&A per scene (same order) for text embedding
"""
import glob
import json
import os
import shutil
import subprocess
import tempfile
from multiprocessing import Pool

import numpy as np

from womd.tfrecord import read_records

AGENT_FEATS = 9      # x, y, cos h, sin h, vx, vy, length, width, valid
POINT_FEATS = 4      # x, y, dx, dy
MAP_TYPES = {"lane_freeway": 1, "lane_surface": 2, "lane_bike": 3, "road_line": 4,
             "road_edge": 5, "crosswalk": 6, "stop_sign": 7}            # 0 = padding
N_MAP_TYPES = 8
AGENT_TYPES = 5      # WOMD Track.ObjectType: unset, vehicle, pedestrian, cyclist, other

# ----------------------------------------------------------------------------- WOMD-R
QA_KEYS = ("env", "ego", "sur", "int")


def _iter_json_records(path):
    with open(path) as f:
        txt = f.read().strip()
    if not txt:
        return
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:                      # JSON-lines
        for line in txt.splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)
        return
    if isinstance(obj, list):
        yield from obj
    elif isinstance(obj, dict) and "sid" in obj:
        yield obj
    elif isinstance(obj, dict):                       # {sid: record} or {sid: [records]}
        for k, v in obj.items():
            for r in (v if isinstance(v, list) else [v]):
                if isinstance(r, dict):
                    r.setdefault("sid", k)
                    yield r


def load_womdr(split_dir):
    """Return {sid: record}. If a scene has several records (e.g. several ego agents), keep the first."""
    recs = {}
    files = [p for p in glob.glob(os.path.join(split_dir, "**", "*"), recursive=True)
             if p.endswith((".json", ".jsonl"))]
    for p in sorted(files):
        for r in _iter_json_records(p):
            recs.setdefault(str(r["sid"]), r)
    return recs


# ----------------------------------------------------------------------------- geometry
def _to_ego(xy, x0, y0, c, s):
    dx, dy = xy[..., 0] - x0, xy[..., 1] - y0
    return np.stack([c * dx + s * dy, -s * dx + c * dy], -1)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _polyline_segments(pts, n):
    """Split an (M,2) polyline into chunks of n points (2x subsampled), each (n,4) + mask."""
    pts = pts[::2] if len(pts) > 2 * n else pts
    out = []
    for i in range(0, max(len(pts) - 1, 1), n - 1):
        seg = pts[i:i + n]
        if len(seg) == 0:
            continue
        d = np.diff(seg, axis=0, append=seg[-1:]) if len(seg) > 1 else np.zeros_like(seg)
        if len(seg) > 1:
            d[-1] = d[-2]
        nrm = np.linalg.norm(d, axis=-1, keepdims=True).clip(1e-6)
        feat = np.zeros((n, POINT_FEATS), np.float32)
        mask = np.zeros(n, bool)
        feat[:len(seg), :2] = seg
        feat[:len(seg), 2:] = d / nrm
        mask[:len(seg)] = True
        out.append((feat, mask))
    return out


# ----------------------------------------------------------------------------- one scenario
def parse_scenario(raw, recs, P):
    from waymo_open_dataset.protos import scenario_pb2
    sc = scenario_pb2.Scenario.FromString(raw)
    rec = recs.get(sc.scenario_id)
    if rec is None:
        return None

    T = len(sc.timestamps_seconds)
    cur = sc.current_time_index
    if rec.get("cur_time") is not None:                       # align with WOMD-R's "current moment"
        ts = np.asarray(sc.timestamps_seconds)
        cur = int(np.argmin(np.abs(ts - float(rec["cur_time"]))))
    H, F = P["hist_steps"], P["fut_steps"]
    if cur < H - 1:
        return None

    ids = [t.id for t in sc.tracks]
    ego_id = rec.get("ego")
    try:
        ego = ids.index(int(ego_id)) if ego_id is not None else sc.sdc_track_index
    except ValueError:
        ego = sc.sdc_track_index

    st = np.array([[(s.center_x, s.center_y, s.heading, s.velocity_x, s.velocity_y,
                     s.length, s.width, float(s.valid)) for s in t.states] for t in sc.tracks],
                  np.float32)                                   # (N, T, 8)
    types = np.array([t.object_type for t in sc.tracks], np.int64)
    if not st[ego, cur, 7]:
        return None
    x0, y0, h0 = st[ego, cur, :3]
    c, s = np.cos(h0), np.sin(h0)

    # agents: valid at current step, nearest first, ego at index 0
    valid_now = st[:, cur, 7] > 0
    dist = np.hypot(st[:, cur, 0] - x0, st[:, cur, 1] - y0)
    order = [ego] + [i for i in np.argsort(dist) if i != ego and valid_now[i]]
    order = order[:P["max_agents"]]
    A = P["max_agents"]
    agents = np.zeros((A, H, AGENT_FEATS), np.float32)
    agent_type = np.zeros(A, np.int64)
    agent_mask = np.zeros(A, bool)
    for k, i in enumerate(order):
        h = st[i, cur - H + 1:cur + 1]
        v = h[:, 7] > 0
        xy = _to_ego(h[:, :2], x0, y0, c, s)
        hd = _wrap(h[:, 2] - h0)
        vel = np.stack([c * h[:, 3] + s * h[:, 4], -s * h[:, 3] + c * h[:, 4]], -1)
        f = np.concatenate([xy, np.cos(hd)[:, None], np.sin(hd)[:, None], vel,
                            h[:, 5:7], v[:, None].astype(np.float32)], -1)
        f[~v] = 0
        agents[k] = f
        agent_type[k] = types[i]
        agent_mask[k] = True

    # ego future (may be shorter than F if the scene ends)
    fut = np.zeros((F, 3), np.float32)
    fut_valid = np.zeros(F, bool)
    seg = st[ego, cur + 1:min(cur + 1 + F, T)]
    if len(seg):
        fut[:len(seg), :2] = _to_ego(seg[:, :2], x0, y0, c, s)
        fut[:len(seg), 2] = _wrap(seg[:, 2] - h0)
        fut_valid[:len(seg)] = seg[:, 7] > 0
    if fut_valid.sum() < 10:
        return None

    # map polylines
    n = P["poly_points"]
    segs = []
    for mf in sc.map_features:
        kind = mf.WhichOneof("feature_data")
        if kind == "lane":
            t = {1: "lane_freeway", 2: "lane_surface", 3: "lane_bike"}.get(mf.lane.type, "lane_surface")
            poly = mf.lane.polyline
        elif kind == "road_line":
            t, poly = "road_line", mf.road_line.polyline
        elif kind == "road_edge":
            t, poly = "road_edge", mf.road_edge.polyline
        elif kind == "crosswalk":
            t, poly = "crosswalk", list(mf.crosswalk.polygon)
            poly = poly + poly[:1]
        elif kind == "stop_sign":
            t, poly = "stop_sign", [mf.stop_sign.position]
        else:
            continue
        if not len(poly):
            continue
        xy = _to_ego(np.array([(p.x, p.y) for p in poly], np.float32), x0, y0, c, s)
        for feat, m in _polyline_segments(xy, n):
            d = np.hypot(feat[m, 0], feat[m, 1]).min()
            if d < P["map_radius"]:
                segs.append((d, feat, m, MAP_TYPES[t]))
    segs.sort(key=lambda z: z[0])
    segs = segs[:P["max_polylines"]]
    M = P["max_polylines"]
    poly_feat = np.zeros((M, n, POINT_FEATS), np.float32)
    poly_mask = np.zeros((M, n), bool)
    poly_type = np.zeros(M, np.int64)
    for k, (_, feat, m, t) in enumerate(segs):
        poly_feat[k], poly_mask[k], poly_type[k] = feat, m, t

    meta = dict(sid=sc.scenario_id, ego_id=int(ids[ego]), is_sdc=int(ego == sc.sdc_track_index),
                cur_idx=cur, speed=float(np.hypot(*st[ego, cur, 3:5])), n_agents=len(order),
                n_polys=len(segs))
    qa = {k: [rec.get(f"{k}_q", []), rec.get(f"{k}_a", [])] for k in QA_KEYS}
    qa["sid"] = sc.scenario_id
    return dict(agents=agents, agent_type=agent_type, agent_mask=agent_mask,
                poly_feat=poly_feat, poly_mask=poly_mask, poly_type=poly_type,
                fut=fut, fut_valid=fut_valid), meta, qa


# ----------------------------------------------------------------------------- shard level
_RECS, _P = None, None


def _init(recs, P):
    global _RECS, _P
    _RECS, _P = recs, P


def _fetch(src, tmpdir):
    if src.startswith("gs://"):
        dst = os.path.join(tmpdir, os.path.basename(src))
        cmd = ["gsutil", "-q", "cp", src, dst] if shutil.which("gsutil") else ["gcloud", "storage", "cp", src, dst]
        subprocess.run(cmd, check=True)
        return dst, True
    return src, False


def process_shard(job):
    src, out_path = job
    if os.path.exists(out_path):
        return out_path, -1
    with tempfile.TemporaryDirectory() as tmp:
        local, downloaded = _fetch(src, tmp)
        arrays, metas, qas = [], [], []
        for raw in read_records(local):
            r = parse_scenario(raw, _RECS, _P)
            if r is not None:
                arrays.append(r[0]); metas.append(r[1]); qas.append(r[2])
        if downloaded and _P["delete_raw"]:
            os.remove(local)
    stacked = {k: np.stack([a[k] for a in arrays]) for k in arrays[0]} if arrays else {}
    tmp_out = out_path + ".tmp.npz"
    np.savez(tmp_out, **stacked, meta=json.dumps(metas), qa=json.dumps(qas))
    os.replace(tmp_out, out_path)
    return out_path, len(arrays)


def list_shards(root, n):
    if root.startswith("gs://"):
        cmd = ["gsutil", "ls"] if shutil.which("gsutil") else ["gcloud", "storage", "ls"]
        out = subprocess.run(cmd + [root.rstrip("/") + "/"], check=True,
                             capture_output=True, text=True).stdout.split()
    else:
        out = glob.glob(os.path.join(root, "*"))
    out = sorted(p for p in out if "tfrecord" in os.path.basename(p))
    return out[:n] if n else out


def merge(parts, out_prefix):
    import pandas as pd
    arrays, metas, qas = {}, [], []
    for p in sorted(parts):
        z = np.load(p, allow_pickle=False)
        m = json.loads(str(z["meta"]))
        if not m:
            continue
        for k in z.files:
            if k not in ("meta", "qa"):
                arrays.setdefault(k, []).append(z[k])
        metas += m
        qas += json.loads(str(z["qa"]))
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    # de-duplicate sids (defensive)
    _, keep = np.unique([m["sid"] for m in metas], return_index=True)
    keep = np.sort(keep)
    arrays = {k: v[keep] for k, v in arrays.items()}
    metas = [metas[i] for i in keep]
    qas = [qas[i] for i in keep]
    np.savez(out_prefix + ".npz", **arrays)
    pd.DataFrame(metas).to_csv(out_prefix + "_meta.csv", index=False)
    with open(out_prefix + "_qa.jsonl", "w") as f:
        for q in qas:
            f.write(json.dumps(q) + "\n")
    return len(metas)


def run(cfg, split, src_root, n_shards, womdr_split_dir):
    from tqdm import tqdm
    P = dict(cfg["preprocess"])
    recs = load_womdr(womdr_split_dir)
    print(f"[{split}] WOMD-R records: {len(recs)}")
    shards = list_shards(src_root, n_shards)
    part_dir = os.path.join(cfg["paths"]["processed"], "parts", split)
    os.makedirs(part_dir, exist_ok=True)
    jobs = [(s, os.path.join(part_dir, os.path.basename(s) + ".npz")) for s in shards]
    total = 0
    with Pool(P["workers"], initializer=_init, initargs=(recs, P)) as pool:
        for _, n in tqdm(pool.imap_unordered(process_shard, jobs), total=len(jobs), desc=split):
            total += max(n, 0)
    n = merge([j[1] for j in jobs], os.path.join(cfg["paths"]["processed"], split))
    print(f"[{split}] kept {n} scenes")
    return n
