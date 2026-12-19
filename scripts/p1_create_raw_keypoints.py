
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                                   # noqa: E402
from shazam.sources import kp_path, read_sources, safe_console   # noqa: E402
from shazam.video import find_local_video, frames_at_30fps       # noqa: E402

def download_youtube(url, video_id):
    from pytubefix import YouTube

    def height(stream):
        try:
            return int(str(stream.resolution).replace("p", ""))
        except (TypeError, ValueError):
            return 0

    yt = YouTube(url)
    streams = [s for s in yt.streams.filter(file_extension="mp4") if s.includes_video_track]
    h264 = [s for s in streams if "avc1" in str(getattr(s, "video_codec", ""))]   # OpenCV 가 잘 읽는 코덱
    pool = h264 or streams
    pool = [s for s in pool if height(s) <= 1080] or pool
    if not pool:
        raise RuntimeError("내려받을 수 있는 mp4 스트림이 없습니다.")
    best = max(pool, key=height)
    best.download(output_path=str(C.RAW_VIDEO_DIR), filename=f"{video_id}.mp4")
    return C.RAW_VIDEO_DIR / f"{video_id}.mp4"


def landmarks_to_array(landmark_list, n, flip_y=False):
    if landmark_list is None:
        return np.full((n, 3), np.nan, dtype=np.float32)
    sign = -1.0 if flip_y else 1.0
    return np.array([[lm.x, sign * lm.y, lm.z] for lm in landmark_list.landmark], dtype=np.float32)


def extract_keypoints(video_path, complexity=1, log_every=300):
    import mediapipe as mp

    if not hasattr(mp, "solutions"):
        raise SystemExit(
            "[오류] 이 mediapipe 버전에는 mp.solutions 가 없습니다. 교수님 코드와 같은 환경이 필요합니다.\n"
            "       Python 3.9~3.12 에서  pip install mediapipe==0.10.21  로 설치하세요.")

    # Holistic = 전신(Pose) + 양손(Hands)을 한 번에. 손은 전신의 손목 위치 주변을 확대해서 찾는다.
    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False,       # 영상이므로 앞 프레임 결과를 이어서 추적
        model_complexity=complexity,   # 0/1/2. 클수록 정확하지만 느림
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    keys = ["pose_world", "pose_vis", "pose_img", "lhand_img", "rhand_img",
            "pose_ok", "lhand_ok", "rhand_ok"]
    out = {k: [] for k in keys}
    width = height = 0
    src_fps = float(C.FPS)
    n = 0
    started = time.time()

    # frames_at_30fps: 원본이 몇 fps 든 30fps 로 맞춰서 (프레임, 반복 횟수)를 준다
    for frame, copies, src_fps in frames_at_30fps(video_path):
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)      # OpenCV 는 BGR, MediaPipe 는 RGB
        rgb.flags.writeable = False
        res = holistic.process(rgb)

        # 전신: world 좌표(골반 중심이 원점, 단위 m). 교수님 코드처럼 y 를 뒤집어 위쪽을 + 로 둔다.
        pose_world = landmarks_to_array(res.pose_world_landmarks, C.N_POSE, flip_y=True)
        pose_img = landmarks_to_array(res.pose_landmarks, C.N_POSE)          # 화면 좌표(0~1), 그리기용
        if res.pose_world_landmarks is not None:
            vis = np.array([lm.visibility for lm in res.pose_world_landmarks.landmark], dtype=np.float32)
        else:
            vis = np.zeros(C.N_POSE, dtype=np.float32)
        # 양손: 화면 좌표(0~1). 못 찾으면 NaN + '못 찾음' 표시
        lhand = landmarks_to_array(res.left_hand_landmarks, C.N_HAND)
        rhand = landmarks_to_array(res.right_hand_landmarks, C.N_HAND)

        for _ in range(copies):
            out["pose_world"].append(pose_world)
            out["pose_vis"].append(vis)
            out["pose_img"].append(pose_img)
            out["lhand_img"].append(lhand)
            out["rhand_img"].append(rhand)
            out["pose_ok"].append(res.pose_world_landmarks is not None)
            out["lhand_ok"].append(res.left_hand_landmarks is not None)
            out["rhand_ok"].append(res.right_hand_landmarks is not None)
        n += copies
        if log_every and n % log_every < copies:
            print(f"      {n} 프레임 처리 ({time.time() - started:.0f}초)", flush=True)

    holistic.close()
    if n == 0:
        raise RuntimeError("프레임을 하나도 읽지 못했습니다.")

    arrays = {name: np.stack(vals) for name, vals in out.items()}
    for name in ("pose_ok", "lhand_ok", "rhand_ok"):
        arrays[name] = arrays[name].astype(bool)
    arrays.update(fps=np.float32(C.FPS), src_fps=np.float32(src_fps),
                  width=np.int32(width), height=np.int32(height))
    return arrays



def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="쉼표로 구분한 video_id 만 처리")
    ap.add_argument("--force", action="store_true", help="이미 뽑은 영상도 다시 처리")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2],
                    help="MediaPipe 전신 모델 크기 (기본 1)")
    args = ap.parse_args()

    C.ensure_dirs()
    df = read_sources()
    only = {v.strip() for v in args.only.split(",") if v.strip()}
    done, failed = 0, []

    for _, row in df.iterrows():
        vid = row["video_id"]
        if only and vid not in only:
            continue
        out_path = kp_path(row)
        if out_path.exists() and not args.force:
            print(f"[건너뜀] {vid}: 이미 추출됨")
            continue
        print(f"[추출] {vid} ({row['label']}, {row['split']})", flush=True)
        try:
            video = find_local_video(vid, row["source"])
            if video is None:
                if row["source"].lower().startswith("http"):
                    print("      유튜브에서 내려받는 중...", flush=True)
                    video = download_youtube(row["source"], vid)
                else:
                    raise RuntimeError(f"data/raw_videos/{vid}.mp4 파일이 없습니다.")
            arrays = extract_keypoints(video, complexity=args.complexity)
        except Exception as e:          # 한 영상이 실패해도 나머지는 계속 진행
            print(f"      [실패] {e}")
            if row["source"].lower().startswith("http"):
                print(f"      (내려받기가 안 되면 영상을 직접 받아 data/raw_videos/{vid}.mp4 로 넣고 다시 실행하세요)")
            failed.append((vid, str(e)))
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, video_id=vid, label=row["label"], **arrays)
        n = len(arrays["pose_ok"])
        print(f"      저장: {n} 프레임 ({n / C.FPS:.1f}초) | 전신 {arrays['pose_ok'].mean():.0%} | "
              f"왼손 {arrays['lhand_ok'].mean():.0%} | 오른손 {arrays['rhand_ok'].mean():.0%}")
        done += 1

    print(f"\n완료: 새로 추출 {done}개, 실패 {len(failed)}개")
    for vid, msg in failed:
        print(f"  - {vid}: {msg}")
    print("다음 단계: python scripts/p1_2_check_keypoints.py")


if __name__ == "__main__":
    main()
