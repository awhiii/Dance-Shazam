
import numpy as np

from . import config as C

AUG_CODES = {"orig": 0, "mirror": 1, "slow": 2, "fast": 3}
SPEEDS = {"slow": 0.8, "fast": 1.25}

BODY_DIM = C.N_POSE * 3            # 99
HAND_DIM = 2 * C.N_HAND * 3        # 126


def fill_missing_pose(pose, ok):
    pose = pose.copy()
    good = np.flatnonzero(ok)
    if len(good) == 0:
        return np.zeros_like(pose)
    for t in np.flatnonzero(~ok):
        nearest = good[np.argmin(np.abs(good - t))]
        pose[t] = pose[nearest]
    return pose


def hand_shape(hand_img, ok, width, height):

    T = len(hand_img)
    out = np.zeros((T, C.N_HAND, 3), dtype=np.float32)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return out
    pts = hand_img[idx].astype(np.float64) * np.array([width, height, width])   # 화면 비율 보정
    rel = pts - pts[:, 0:1, :]
    palm = np.linalg.norm(rel[:, 9, :], axis=1)
    palm = np.where(palm < 1e-6, 1.0, palm)
    rel = rel / palm[:, None, None]
    rel[:, :, 1] *= -1.0              # 화면 y 는 아래가 + 라서 뒤집어 위쪽을 + 로
    out[idx] = rel.astype(np.float32)
    return out


def frame_range(n_frames, start_sec=None, end_sec=None):

    a = int(round((start_sec or 0.0) * C.FPS))
    b = n_frames if end_sec is None else int(round(end_sec * C.FPS))
    a = max(0, min(a, n_frames))
    b = max(a, min(b, n_frames))
    return a, b


def upright_matrix(pose):

    hip = (pose[:, C.L_HIP] + pose[:, C.R_HIP]) / 2.0
    shoulder = (pose[:, C.L_SHOULDER] + pose[:, C.R_SHOULDER]) / 2.0
    up = (shoulder - hip).mean(axis=0)
    up = up / max(float(np.linalg.norm(up)), 1e-6)
    target = np.array([0.0, 1.0, 0.0])
    axis = np.cross(up, target)                       # 이 축을 중심으로 돌리면 up 이 target 과 겹친다
    s, c = float(np.linalg.norm(axis)), float(up @ target)
    if s < 1e-8:
        return np.eye(3, dtype=np.float32)
    axis = axis / s
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return (np.eye(3) + s * K + (1.0 - c) * (K @ K)).astype(np.float32)        # 로드리게스 회전 공식


def tilt_degrees(pose):

    hip = (pose[:, C.L_HIP] + pose[:, C.R_HIP]) / 2.0
    shoulder = (pose[:, C.L_SHOULDER] + pose[:, C.R_SHOULDER]) / 2.0
    up = (shoulder - hip).mean(axis=0)
    return float(np.degrees(np.arctan2(up[2], up[1])))


def with_upright(seq):

    R = upright_matrix(seq["pose"])
    seq["up"] = np.repeat(R[None], len(seq["pose"]), axis=0)
    return seq


def load_sequence(npz_path, start_sec=None, end_sec=None):

    d = np.load(npz_path, allow_pickle=False)
    a, b = frame_range(len(d["pose_ok"]), start_sec, end_sec)
    pose_ok = d["pose_ok"].astype(bool)
    pose = fill_missing_pose(d["pose_world"].astype(np.float32), pose_ok)
    w, h = int(d["width"]), int(d["height"])
    lok, rok = d["lhand_ok"].astype(bool), d["rhand_ok"].astype(bool)
    lh = hand_shape(d["lhand_img"], lok, w, h)
    rh = hand_shape(d["rhand_img"], rok, w, h)
    return with_upright({
        "pose": pose[a:b],                                           # (T, 33, 3)
        "hands": np.concatenate([lh, rh], axis=1)[a:b],              # (T, 42, 3)
        "hmask": np.stack([lok, rok], axis=1).astype(np.float32)[a:b],   # (T, 2)
        "pose_ok": pose_ok[a:b],                                     # (T,)
    })


def mirror_sequence(seq):

    pose = seq["pose"].copy()
    pose[..., 0] *= -1.0
    for a, b in C.MIRROR_PAIRS:
        pose[..., [a, b], :] = pose[..., [b, a], :]
    hands = seq["hands"].copy()
    hands[..., 0] *= -1.0
    left, right = hands[..., :C.N_HAND, :].copy(), hands[..., C.N_HAND:, :].copy()
    hands = np.concatenate([right, left], axis=-2)
    hmask = seq["hmask"][..., ::-1].copy()
    return with_upright({"pose": pose, "hands": hands, "hmask": hmask, "pose_ok": seq["pose_ok"].copy()})


def speed_sequence(seq, speed):

    T = len(seq["pose"])
    idx = np.round(np.arange(0, T - 1 + 1e-9, speed)).astype(int)
    idx = np.clip(idx, 0, T - 1)
    return {k: v[idx] for k, v in seq.items()}


def make_variants(seq):
    return {
        "orig": seq,
        "mirror": mirror_sequence(seq),
        "slow": speed_sequence(seq, SPEEDS["slow"]),
        "fast": speed_sequence(seq, SPEEDS["fast"]),
    }


def window_starts(n_frames, length=C.SEQ_LENGTH, stride=C.STRIDE):
    return list(range(0, n_frames - length + 1, stride))


def cut_windows(seq, stride=C.STRIDE, min_pose_rate=0.8):

    L = C.SEQ_LENGTH
    out = {"pose": [], "hands": [], "hmask": [], "up": [], "start": []}
    for s in window_starts(len(seq["pose"]), L, stride):
        if seq["pose_ok"][s:s + L].mean() < min_pose_rate:
            continue
        out["up"].append(seq["up"][s])                 # 이 영상의 '세우기' 회전 행렬 (3, 3)
        out["pose"].append(seq["pose"][s:s + L])
        out["hands"].append(seq["hands"][s:s + L])
        out["hmask"].append(seq["hmask"][s:s + L])
        out["start"].append(s)
    if not out["start"]:
        return None
    return {k: np.stack(v) if k != "start" else np.array(v, dtype=np.int32) for k, v in out.items()}



def normalize_body(pose):

    pose = pose.astype(np.float32).copy()
    hip = (pose[:, :, C.L_HIP] + pose[:, :, C.R_HIP]) / 2.0                 # (N, 30, 3)
    pose = pose - hip[:, :, None, :]
    shoulder = (pose[:, :, C.L_SHOULDER] + pose[:, :, C.R_SHOULDER]) / 2.0
    torso = np.linalg.norm(shoulder, axis=-1).mean(axis=1)                  # (N,)
    torso = np.where(torso < 1e-6, 1.0, torso)
    pose = pose / torso[:, None, None, None]

    v = (pose[:, :, C.L_SHOULDER] - pose[:, :, C.R_SHOULDER]).mean(axis=1)  # (N, 3) 평균 어깨선
    r = np.sqrt(v[:, 0] ** 2 + v[:, 2] ** 2)
    r = np.where(r < 1e-6, 1.0, r)
    c, s = (v[:, 0] / r)[:, None, None], (v[:, 2] / r)[:, None, None]
    x, z = pose[..., 0].copy(), pose[..., 2].copy()
    pose[..., 0] = c * x + s * z
    pose[..., 2] = -s * x + c * z
    return pose


def build_features(data, norm=False, body=True, hands=False, vel=False, upright=False):

    pose = data["pose"].astype(np.float32)
    n, length = pose.shape[:2]
    if upright:
        pose = np.einsum("nljc,ndc->nljd", pose, data["up"])       # 관절마다 p -> R p
    pose = normalize_body(pose) if norm else pose
    parts = []
    if body:
        parts.append(pose.reshape(n, length, BODY_DIM))
    if hands:
        parts.append(data["hands"].reshape(n, length, HAND_DIM).astype(np.float32))
        parts.append(data["hmask"].astype(np.float32))
    if vel:
        v = np.diff(pose, axis=1, prepend=pose[:, :1]) * C.FPS       # 프레임 간 차이 -> 초당 이동량
        parts.append(v.reshape(n, length, BODY_DIM))
    if not parts:
        raise ValueError("입력 특징이 하나도 선택되지 않았습니다.")
    return np.concatenate(parts, axis=2).astype(np.float32)


def feature_groups(body=True, hands=False, vel=False):

    groups, offset = {}, 0
    if body:
        for name, joints in C.BODY_GROUPS.items():
            groups[name] = [offset + 3 * j + a for j in joints for a in range(3)]
        offset += BODY_DIM
    if hands:
        groups["hands"] = list(range(offset, offset + HAND_DIM + 2))
        offset += HAND_DIM + 2
    if vel:
        for name, joints in C.BODY_GROUPS.items():
            cols = [offset + 3 * j + a for j in joints for a in range(3)]
            groups[name] = groups.get(name, []) + cols
        offset += BODY_DIM
    return groups


def subset(data, index):
    return {k: v[index] for k, v in data.items()}


def shuffle_frames(data, seed=0):

    rng = np.random.default_rng(seed)
    out = {k: v.copy() for k, v in data.items()}
    for i in range(len(out["pose"])):
        perm = rng.permutation(out["pose"].shape[1])
        for k in ("pose", "hands", "hmask"):
            out[k][i] = out[k][i][perm]
    return out


def freeze_frames(data):

    out = {k: v.copy() for k, v in data.items()}
    mid = out["pose"].shape[1] // 2
    for k in ("pose", "hands", "hmask"):
        out[k][:] = out[k][:, mid:mid + 1]
    return out


def rotate_yaw(data, degrees):

    out = {k: v.copy() for k, v in data.items()}
    a = np.deg2rad(degrees)
    x, z = out["pose"][..., 0].copy(), out["pose"][..., 2].copy()
    out["pose"][..., 0] = np.cos(a) * x + np.sin(a) * z
    out["pose"][..., 2] = -np.sin(a) * x + np.cos(a) * z
    return out


def drop_hands(data):

    out = {k: v.copy() for k, v in data.items()}
    out["hands"][:] = 0.0
    out["hmask"][:] = 0.0
    return out
