
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C               # noqa: E402
from shazam.sources import COLUMNS, kp_path  # noqa: E402

W, H = 720, 1280


def rest_pose():
    p = np.zeros((33, 3), dtype=np.float64)
    p[0] = (0.0, 0.65, -0.08)
    for i, x in zip((1, 2, 3), (0.02, 0.03, 0.04)):
        p[i] = (x, 0.68, -0.07)
        p[i + 3] = (-x, 0.68, -0.07)
    p[7], p[8] = (0.08, 0.66, 0.0), (-0.08, 0.66, 0.0)
    p[9], p[10] = (0.02, 0.61, -0.07), (-0.02, 0.61, -0.07)
    for side, s in ((0, 1.0), (1, -1.0)):          # 0 = 왼쪽(홀수 관절), 1 = 오른쪽
        p[11 + side] = (0.18 * s, 0.48, 0.0)
        p[13 + side] = (0.24 * s, 0.22, 0.0)
        p[15 + side] = (0.26 * s, -0.02, 0.0)
        p[23 + side] = (0.10 * s, 0.0, 0.0)
        p[25 + side] = (0.10 * s, -0.42, 0.0)
        p[27 + side] = (0.10 * s, -0.82, 0.0)
        p[29 + side] = (0.10 * s, -0.86, 0.04)
        p[31 + side] = (0.10 * s, -0.87, -0.10)
    return p


def rest_hand():

    h = np.zeros((21, 3))
    for f in range(5):                         # 엄지~새끼
        x = (f - 2) * 0.28
        for j, y in enumerate((0.45, 1.0, 1.45, 1.8)):
            h[1 + 4 * f + j] = (x, y * (0.7 if f == 0 else 1.0), 0.0)
    h[9] = (0.0, 1.0, 0.0)
    return h


def animate(label, n_frames, rng, style):

    t = np.arange(n_frames) / C.FPS
    tempo, amp = rng.uniform(0.85, 1.15), rng.uniform(0.8, 1.2)
    ph = rng.uniform(0, 2 * np.pi)
    base = rest_pose()
    pose = np.repeat(base[None], n_frames, axis=0)
    curl = np.zeros((n_frames, 2))

    def set_arm(side, wrist):                  # 손목 위치에 맞춰 팔꿈치와 손 3점을 따라 움직임
        s = 1.0 if side == 0 else -1.0
        pose[:, 15 + side] = wrist
        pose[:, 13 + side] = (pose[:, 11 + side] + wrist) / 2 + np.array([0.05 * s, -0.05, 0.05])
        for j, off in zip((17, 19, 21), ((0.02 * s, -0.07, 0), (-0.01 * s, -0.08, 0), (-0.03 * s, -0.04, 0))):
            pose[:, j + side] = wrist + np.array(off)

    if label == "neon":                       # 팔다리를 크게
        a = 2 * np.pi * 1.6 * tempo * t + ph
        for side, sg in ((0, 1.0), (1, -1.0)):
            wrist = np.stack([0.30 * sg + 0.2 * amp * np.sin(a) * sg, 0.25 + 0.35 * amp * np.sin(a + side * np.pi),
                              -0.15 * np.cos(a)], axis=1)
            set_arm(side, wrist)
            pose[:, 25 + side, 1] += 0.08 * amp * np.sin(a + side * np.pi)
            pose[:, 27 + side, 2] += 0.12 * amp * np.sin(a + side * np.pi)
        pose[:, :23, 0] += (0.05 * np.sin(a / 2))[:, None]
        curl[:] = 0.1
    elif label == "redred":                       # 고개를 좌우로 + 팔을 가슴 앞에서 교차
        a = 2 * np.pi * 2.0 * tempo * t + ph
        pose[:, :11, 0] += (0.06 * amp * np.sin(a))[:, None]
        for side, sg in ((0, 1.0), (1, -1.0)):
            wrist = np.stack([-0.08 * sg + 0.05 * np.sin(a), 0.36 + 0.04 * amp * np.sin(2 * a),
                              np.full(n_frames, -0.2)], axis=1)
            set_arm(side, wrist)
        curl[:] = 0.9
    elif label == "bad":                  # 몸은 거의 가만히, 얼굴 옆에서 손가락만
        a = 2 * np.pi * 2.2 * tempo * t + ph
        for side, sg in ((0, 1.0), (1, -1.0)):
            wrist = np.stack([0.13 * sg + 0.02 * np.sin(a), 0.55 + 0.02 * np.sin(a),
                              np.full(n_frames, -0.15)], axis=1)
            set_arm(side, wrist)
        curl[:, 0] = 0.5 + 0.5 * amp * np.sin(a)
        curl[:, 1] = 0.5 + 0.5 * amp * np.sin(a + np.pi)
    else:                                      # other: 걷기 또는 스트레칭
        if style % 2 == 0:
            a = 2 * np.pi * 1.0 * tempo * t + ph
            for side in (0, 1):
                pose[:, 27 + side, 2] += 0.15 * amp * np.sin(a + side * np.pi)
                pose[:, 25 + side, 2] += 0.08 * amp * np.sin(a + side * np.pi)
                pose[:, [15 + side, 17 + side, 19 + side, 21 + side], 2] += \
                    (0.10 * np.sin(a + (1 - side) * np.pi))[:, None]
        else:
            a = 2 * np.pi * 0.3 * tempo * t + ph
            for side, sg in ((0, 1.0), (1, -1.0)):
                wrist = np.stack([0.28 * sg * np.ones(n_frames), 0.4 + 0.4 * amp * np.sin(a),
                                  np.zeros(n_frames)], axis=1)
                set_arm(side, wrist)
        curl[:] = 0.4
    return pose, np.clip(curl, 0, 1)


def hand_from_curl(curl, label):

    base = rest_hand()
    out = np.repeat(base[None], len(curl), axis=0)
    fingers = (0, 1) if label == "bad" else (0, 1, 2, 3, 4)          # 한 클래스는 엄지·검지만 움직임
    for f in fingers:
        for j in (2, 3):
            out[:, 1 + 4 * f + j, 1] *= (1 - 0.7 * curl)
            out[:, 1 + 4 * f + j, 2] -= 0.4 * curl
    return out


def dropout_track(n_frames, p_lose, rng):
    ok = np.ones(n_frames, dtype=bool)
    state = True
    for t in range(n_frames):
        if state and rng.random() < p_lose:
            state = False
        elif not state and rng.random() < 0.2:
            state = True
        ok[t] = state
    return ok


def make_video(label, index, rng):
    n_frames = int(rng.uniform(5, 10) * C.FPS)
    pose, curl = animate(label, n_frames, rng, style=index)
    pose *= rng.uniform(0.9, 1.1)                                    # 체격 차이
    yaw = np.deg2rad(rng.uniform(-25, 25))                           # 카메라 각도 차이
    x, z = pose[..., 0].copy(), pose[..., 2].copy()
    pose[..., 0], pose[..., 2] = np.cos(yaw) * x + np.sin(yaw) * z, -np.sin(yaw) * x + np.cos(yaw) * z
    pose += rng.normal(0, 0.012, pose.shape)                         # 추정 잡음

    px = 0.45 * H
    pose_img = np.stack([(W / 2 + pose[..., 0] * px) / W, (H * 0.52 - pose[..., 1] * px) / H,
                         pose[..., 2]], axis=-1)
    p_lose = {"neon": 0.08, "redred": 0.05, "bad": 0.03, "other": 0.04}[label]
    hands, oks = [], []
    for side in (0, 1):
        shape = hand_from_curl(curl[:, side], label) + rng.normal(0, 0.03, (n_frames, 21, 3))
        palm_px = 0.09 * px
        wrist = pose_img[:, 15 + side, :] * np.array([W, H, W])
        pts = wrist[:, None, :] + shape * np.array([1, -1, 1]) * palm_px
        hand = (pts / np.array([W, H, W])).astype(np.float32)
        ok = dropout_track(n_frames, p_lose, rng)
        hand[~ok] = np.nan
        hands.append(hand)
        oks.append(ok)
    return dict(pose_world=pose.astype(np.float32), pose_vis=np.ones((n_frames, 33), dtype=np.float32),
                pose_img=pose_img.astype(np.float32), lhand_img=hands[0], rhand_img=hands[1],
                pose_ok=np.ones(n_frames, dtype=bool), lhand_ok=oks[0], rhand_ok=oks[1],
                fps=np.float32(C.FPS), src_fps=np.float32(C.FPS), width=np.int32(W), height=np.int32(H))


def write_list():

    C.ensure_dirs()
    rows = []
    for label in C.CLASSES:
        for i in range(9):
            rows.append(dict(video_id=f"fake_{label}_{i + 1:02d}", label=label, split="",
                             performer=f"fake_person_{label}_{i + 1}", source="FAKE", start_sec="", end_sec="",
                             angle="front", place="none", note="FAKE stick figure - pipeline test only"))
    pd.DataFrame(rows, columns=COLUMNS).to_csv(C.SOURCES_CSV, index=False, encoding="utf-8-sig")
    print(f"가짜 영상 목록 {len(rows)}줄 생성: {C.SOURCES_CSV}")


def write_keypoints(seed=7):

    from shazam.sources import read_sources
    rng = np.random.default_rng(seed)
    df = read_sources()
    for _, row in df.iterrows():
        index = int(row["video_id"].split("_")[-1]) - 1
        arrays = make_video(row["label"], index, rng)
        path = kp_path(row)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, video_id=row["video_id"], label=row["label"], **arrays)
    print(f"가짜 키포인트 {len(df)}개 생성: {C.DATA_DIR}  (동작 확인 전용, 결과 숫자는 의미 없음)")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("list", "all"):
        write_list()
    if stage in ("keypoints",):
        write_keypoints()
    if stage == "all":
        print("다음: python scripts/p0_split_videos.py 를 실행한 뒤  python tests/make_fake_keypoints.py keypoints")
