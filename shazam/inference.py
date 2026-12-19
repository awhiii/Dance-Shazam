
import numpy as np

from . import config as C
from . import features as F
from . import training as T


def features_for(ckpt, windows):
    cfg = ckpt["cfg"]
    return F.build_features(windows, norm=cfg["norm"], body=cfg["body"], hands=cfg["hands"], vel=cfg["vel"],
                            upright=cfg.get("upright", False))


def predict_windows(model, ckpt, seq, stride=C.STRIDE, min_pose_rate=0.8):

    windows = F.cut_windows(seq, stride=stride, min_pose_rate=min_pose_rate)
    if windows is None:
        return None, None
    probs = T.predict_proba(model, features_for(ckpt, windows))
    return windows["start"], probs


def frame_probs(model, ckpt, seq, smooth=5):

    n_frames = len(seq["pose"])
    out = np.full((n_frames, len(C.CLASSES)), np.nan, dtype=np.float32)
    starts, probs = predict_windows(model, ckpt, seq, stride=1, min_pose_rate=0.0)
    if starts is None:
        return out
    for i, s in enumerate(starts):
        out[s + C.SEQ_LENGTH - 1] = probs[max(0, i - smooth + 1):i + 1].mean(axis=0)
    return out


def tag(probs_mean, tau):

    i = int(np.argmax(probs_mean))
    conf = float(probs_mean[i])
    return (C.UNKNOWN if conf < tau else C.CLASSES[i]), conf
