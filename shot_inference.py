"""ShotAnalyzer for CricketAI Coach (Lightweight 512MB RAM Edition)."""
import json, time
from pathlib import Path
import numpy as np, cv2, torch, torch.nn as nn

L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12
PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
ANG = [(5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16), (7, 5, 11), (8, 6, 12)]

DEFAULT_CFG = dict(person_min_ratio=0.5, ood_thr=-1e9, conf_min=0.5,
                   min_seconds=0.5, max_seconds=60.0, n_frames=16)
MESSAGES = {
    "invalid_video": "This file could not be read as a video. Please upload a normal video (mp4).",
    "too_short": "The video is too short. Please upload a clip of one batting shot (a few seconds).",
    "too_long": "The video is too long. Please upload a short clip of one batting shot.",
    "no_batsman": "No batsman could be found in the video. Keep the whole body in the frame.",
    "not_a_batting_shot": "This does not look like a valid batting shot. Please upload one batting shot clip.",
    "uncertain": "The shot is not clear. Please record again from the side with the whole body visible.",
}

class TemporalNet(nn.Module):
    def __init__(self, f_in, n_classes, hidden, layers, dropout):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(f_in), nn.Linear(f_in, hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.att = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))
    def forward(self, x):
        o, _ = self.gru(self.inp(x))
        w = torch.softmax(self.att(o).squeeze(-1), dim=1).unsqueeze(-1)
        return self.head((o * w).sum(1))

def normalize_pose(kp):
    xy, cf = kp[:, :2].astype(np.float32), kp[:, 2].astype(np.float32)
    good = cf > 0.2
    if good.sum() < 5: return None
    hips = [i for i in (L_HIP, R_HIP) if good[i]]; shs = [i for i in (L_SH, R_SH) if good[i]]
    center = xy[hips].mean(0) if hips else xy[good].mean(0)
    scale = float(np.linalg.norm(xy[shs].mean(0) - center)) if (hips and shs) else 0.0
    if scale < 1e-3: scale = float(xy[good][:, 1].max() - xy[good][:, 1].min()) / 2.5
    if scale < 1e-3: return None
    out = np.zeros((17, 3), np.float32)
    out[:, :2] = (xy - center) / scale; out[:, 2] = cf; out[~good, :2] = 0
    return out

def fill_missing(seq):
    ok = ~np.isnan(seq).any(axis=(1, 2))
    if not ok.any(): return None
    idx = np.where(ok)[0]; out = seq.copy()
    for t in range(len(seq)):
        if not ok[t]: out[t] = seq[idx[np.argmin(np.abs(idx - t))]]
    return out

def flip_seq(S):
    S2 = S.copy(); S2[..., 0] *= -1
    for a, b in PAIRS: S2[..., [a, b], :] = S2[..., [b, a], :]
    return S2

def angle(xy, a, b, c):
    v1, v2 = xy[..., a, :] - xy[..., b, :], xy[..., c, :] - xy[..., b, :]
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6)
    return np.arccos(np.clip(cos, -1, 1)) / np.pi

def make_features(S):
    N, T = S.shape[:2]; xy, cf = S[..., :2], S[..., 2]
    ang = np.stack([angle(xy, *t) for t in ANG], axis=-1)
    base = np.concatenate([xy.reshape(N, T, -1), cf, ang], axis=-1)
    vel = np.diff(base[..., :34], axis=1, prepend=base[:, :1, :34])
    return np.concatenate([base, vel], axis=-1).astype(np.float32)

def summarize(X):
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1)], axis=1)

class ShotAnalyzer:
    def __init__(self, model_dir, device=None):
        import joblib
        from ultralytics import YOLO
        self.dir = Path(model_dir)
        self.meta = json.load(open(self.dir / "meta.json"))
        self.cfg = dict(DEFAULT_CFG); self.cfg.update(self.meta.get("gate", {}))
        self.dev = torch.device("cpu")
        self.classes = self.meta["classes"]
        try: ckpt = torch.load(self.dir / "shot_temporal.pt", map_location="cpu", weights_only=False)
        except TypeError: ckpt = torch.load(self.dir / "shot_temporal.pt", map_location="cpu")
        hp = self.meta["hparams"]; self.nets = []
        for st in ckpt["states"]:
            net = TemporalNet(self.meta["feature_dim"], len(self.classes), hp["hidden"], hp["layers"], hp["dropout"])
            net.load_state_dict(st); self.nets.append(net.to(self.dev).eval())
        self.mu = np.array(self.meta["mu"], np.float32); self.sd = np.array(self.meta["sd"], np.float32)
        self.ood = joblib.load(self.dir / "ood.joblib") if (self.dir / "ood.joblib").exists() else None
        self.pose = YOLO(self.meta["pose_model"])

    @staticmethod
    def read_frames(path, n):
        cap = cv2.VideoCapture(str(path))
        info = dict(ok=False, n_frames=0, fps=0.0, seconds=0.0)
        raw_frames = []
        fps = 25.0
        opened = cap.isOpened()
        if opened:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            while True:
                ok, f = cap.read()
                if not ok or f is None:
                    break
                raw_frames.append(f)
            cap.release()

        total = len(raw_frames)
        info.update(
            n_frames=total,
            fps=fps if opened else 0.0,
            seconds=(total / fps) if (total > 0 and fps > 0) else 0.0,
        )
        if total < 4:
            return [], info

        target_n = min(total, max(4, n))
        idxs = np.linspace(0, total - 1, target_n).round().astype(int)
        frames = [raw_frames[int(i)] for i in idxs]
        info["ok"] = len(frames) >= 4
        return frames, info

    def detect_pose(self, frames):
        res = self.pose.predict(frames, imgsz=640, conf=0.25, verbose=False, device="cpu", half=False)
        out = []
        for r in res:
            if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
                out.append(None); continue
            b = r.boxes.xyxy.cpu().numpy(); c = r.boxes.conf.cpu().numpy(); h, w = r.orig_shape
            area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            d = np.hypot((b[:, 0] + b[:, 2]) / 2 - w / 2, (b[:, 1] + b[:, 3]) / 2 - h / 2) / np.hypot(w, h)
            out.append(r.keypoints.data[int(np.argmax(area * c * (1 - d)))].cpu().numpy())
        return out

    def _z(self, A):
        return ((A - self.mu) / self.sd).astype(np.float32)

    @torch.no_grad()
    def _proba(self, x, xf):
        ps = []
        for net in self.nets:
            for a in (x, xf):
                ps.append(net(torch.tensor(self._z(a)).to(self.dev)).float().softmax(1).cpu().numpy())
        return np.mean(ps, axis=0)[0]

    def analyze(self, path):
        t0 = time.time()
        def out(status, reason=None, **kw):
            d = dict(status=status, reason=reason, message=MESSAGES.get(reason, ""), seconds=round(time.time() - t0, 2))
            d.update(kw); return d
        try:
            frames, info = self.read_frames(path, max(self.cfg["n_frames"], self.meta["seq_len"]))
            if not info["ok"]: return out("rejected", "invalid_video")
            if 0 < info["seconds"] < self.cfg["min_seconds"]: return out("rejected", "too_short")
            if info["seconds"] > self.cfg["max_seconds"]: return out("rejected", "too_long")

            seq = np.full((len(frames), 17, 3), np.nan, np.float32)
            for t, kp in enumerate(self.detect_pose(frames)):
                if kp is not None:
                    n = normalize_pose(kp)
                    if n is not None: seq[t] = n
            ratio = float((~np.isnan(seq).any(axis=(1, 2))).mean())
            if ratio < self.cfg["person_min_ratio"]:
                return out("rejected", "no_batsman", person_ratio=round(ratio, 2))
            seq = fill_missing(seq)

            T = int(self.meta["seq_len"])
            units = [seq[i:i + 1] for i in range(len(seq))] if T == 1 else [seq[np.linspace(0, len(seq) - 1, T).round().astype(int)]]
            probs, oods = [], []
            for u in units:
                x, xf = make_features(u[None]), make_features(flip_seq(u[None]))
                probs.append(self._proba(x, xf))
                if self.ood is not None: oods.append(float(self.ood.decision_function(summarize(x))[0]))
            p = np.mean(probs, axis=0)
            ood_score = float(np.mean(oods)) if oods else None
            common = dict(person_ratio=round(ratio, 2),
                          motion_score=None if ood_score is None else round(ood_score, 3))
            if ood_score is not None and ood_score < self.cfg["ood_thr"]:
                return out("rejected", "not_a_batting_shot", **common)

            top = np.argsort(-p)[:3]; top3 = [(self.classes[i], round(float(p[i]), 3)) for i in top]
            if float(p[top[0]]) < self.cfg["conf_min"]:
                return out("uncertain", "uncertain", top3=top3, **common)
            return out("ok", None, shot=self.classes[int(top[0])], confidence=round(float(p[top[0]]), 3), top3=top3, **common)
        except Exception as e:
            return out("rejected", "invalid_video", message=f"Video error: {str(e)[:200]}", error=str(e)[:200])