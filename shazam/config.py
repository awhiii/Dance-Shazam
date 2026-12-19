
import os
from pathlib import Path

# 코드가 들어 있는 레포 폴더
REPO = Path(__file__).resolve().parent.parent

ROOT = Path(os.environ.get("SHAZAM_WORKDIR", REPO))

DATA_DIR = ROOT / "data"
SOURCES_CSV = DATA_DIR / "sources.csv"          # 영상 목록 (라벨·분할·출연자·출처)
RAW_VIDEO_DIR = DATA_DIR / "raw_videos"         # 원본 영상 (GitHub에는 올리지 않음)
TRAIN_KP_DIR = DATA_DIR / "raw_keypoints"       # 학습·검증 키포인트
TEST_KP_DIR = DATA_DIR / "test_keypoints"       # 시험 키포인트 (학습 코드는 읽지 않음)
DATASET_DIR = DATA_DIR / "dataset"              # p2 가 만드는 윈도우 데이터
CKPT_DIR = ROOT / "checkpoints"                 # 학습된 모델
RESULT_DIR = ROOT / "results"                   # 표·그래프
DEMO_DIR = ROOT / "demo"                        # 데모 영상 (GitHub에는 올리지 않음)
FINAL_CONFIG = ROOT / "configs" / "final.json"  # 최종 모델로 고른 실험 이름과 '모름' 기준

# 
CLASSES = ["neon", "redred", "bad", "other"]
DISPLAY = {"neon": "NEON", "redred": "REDRED", "bad": "BAD", "other": "OTHER"}
UNKNOWN = "UNKNOWN"   # 확신도가 낮을 때의 '모름'

# 
FPS = 30          # 모든 영상을 초당 30프레임으로 통일
SEQ_LENGTH = 30   # 윈도우 길이 = 30프레임 = 1초
STRIDE = 15       # 윈도우를 15프레임(0.5초)씩 밀면서 자름

#
N_POSE = 33       # MediaPipe 전신 관절
N_HAND = 21       # 한 손의 관절

# 
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
# 
MIRROR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
# 
BODY_GROUPS = {
    "head": list(range(0, 11)),        
    "torso": [11, 12, 23, 24],           
    "arms": list(range(13, 23)),           
    "legs": list(range(25, 33)),           
}

POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (23, 25), (25, 27), (24, 26), (26, 28), (27, 29), (29, 31), (27, 31),
              (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]


def ensure_dirs():
    for d in [DATA_DIR, RAW_VIDEO_DIR, TRAIN_KP_DIR, TEST_KP_DIR, DATASET_DIR,
              CKPT_DIR, RESULT_DIR, DEMO_DIR, FINAL_CONFIG.parent]:
        d.mkdir(parents=True, exist_ok=True)
