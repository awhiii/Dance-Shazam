
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                    # noqa: E402
from shazam import features as F                  # noqa: E402
from shazam import plots                          # noqa: E402
from shazam import training as T                  # noqa: E402
from shazam.sources import safe_console           # noqa: E402


def main():
    safe_console()
    C.ensure_dirs()
    data = T.load_windows("trainval")
    data = T.select(data, data["aug"] == F.AUG_CODES["orig"])          # 변형본 제외, 원본만

    pose = F.normalize_body(data["pose"])                              # (N, 30, 33, 3)
    speed = np.linalg.norm(np.diff(pose, axis=1), axis=-1) * C.FPS     # (N, 29, 33) 관절별 속도
    hands = data["hands"]                                              # (N, 30, 42, 3)
    hmask = data["hmask"]                                              # (N, 30, 2)
    hand_speed = np.linalg.norm(np.diff(hands, axis=1), axis=-1) * C.FPS      # (N, 29, 42)
    both = np.repeat(hmask[:, 1:] * hmask[:, :-1], C.N_HAND, axis=2)   # 앞뒤 프레임 모두 손을 찾은 곳만

    rows = []
    for i, c in enumerate(C.CLASSES):
        m = data["y"] == i
        if not m.any():
            continue
        row = {"label": c, "windows": int(m.sum())}
        for name, joints in C.BODY_GROUPS.items():
            row[name] = float(speed[m][:, :, joints].mean())
        valid = both[m] > 0
        row["hand_shape"] = float(hand_speed[m][valid].mean()) if valid.any() else float("nan")
        row["hand_found"] = float(hmask[m].mean())
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(C.RESULT_DIR / "motion_profile.csv", index=False, encoding="utf-8-sig")
    print("=== 클래스별 움직임 크기 (학습·검증 영상, 원본 윈도우) ===")
    print(table.round(2).to_string(index=False))

    parts = ["head", "torso", "arms", "legs", "hand_shape"]
    values = table[parts].to_numpy()
    relative = values / np.nanmax(values, axis=0, keepdims=True)       # 열(부위)마다 가장 큰 클래스를 1 로
    plots.plot_matrix(relative, [C.DISPLAY[c] for c in table["label"]],
                      ["head", "torso", "arms", "legs", "hand shape"], C.RESULT_DIR / "motion_profile.png",
                      title="How much each body part moves, by class (1.0 = the class that moves it most)",
                      fmt="{:.2f}", vmin=0.0, vmax=1.0)
    for part in parts:
        order = table.sort_values(part, ascending=False)["label"].tolist()
        print(f"  {part:10s} 많이 움직이는 순서: " + " > ".join(order))
    print(f"저장: {C.RESULT_DIR / 'motion_profile.csv'}, motion_profile.png")


if __name__ == "__main__":
    main()
