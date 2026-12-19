
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                                   # noqa: E402
from shazam import features as F                                 # noqa: E402
from shazam.sources import kp_path, read_sources, safe_console, to_float   # noqa: E402


def build(rows, with_variants):
    store = {k: [] for k in ["pose", "hands", "hmask", "up", "y", "vid", "aug", "start"]}
    summary = []
    for vid, row in rows:
        path = kp_path(row)
        if not path.exists():
            print(f"  [없음] {row['video_id']}: {path.name} 가 없습니다 (p1 을 먼저 실행)")
            continue
        # 춤이 아닌 앞뒤 구간은 여기서 뺀다 (sources.csv 의 start_sec ~ end_sec)
        seq = F.load_sequence(path, to_float(row["start_sec"]), to_float(row["end_sec"]))
        n_frames = len(seq["pose"])
        variants = F.make_variants(seq) if with_variants else {"orig": seq}
        n_orig = 0
        for name, variant in variants.items():
            win = F.cut_windows(variant)
            if win is None:
                continue
            n = len(win["start"])
            if name == "orig":
                n_orig = n
            for k in ("pose", "hands", "hmask", "up", "start"):
                store[k].append(win[k])
            store["y"].append(np.full(n, C.CLASSES.index(row["label"]), dtype=np.int64))
            store["vid"].append(np.full(n, vid, dtype=np.int32))
            store["aug"].append(np.full(n, F.AUG_CODES[name], dtype=np.int8))
        if n_orig == 0:
            print(f"  [제외] {row['video_id']}: 너무 짧거나({n_frames}프레임) 전신 검출이 부족합니다")
        summary.append({
            "vid": vid, "video_id": row["video_id"], "label": row["label"], "split": row["split"],
            "performer": row["performer"], "frames": n_frames, "seconds": round(n_frames / C.FPS, 1),
            "windows": n_orig,
            "tilt_deg": round(F.tilt_degrees(seq["pose"]), 1),      # 몸통의 평균 앞뒤 기울기 = 카메라 기울기 추정
            "pose_rate": round(float(seq["pose_ok"].mean()), 3),
            "lhand_rate": round(float(seq["hmask"][:, 0].mean()), 3),
            "rhand_rate": round(float(seq["hmask"][:, 1].mean()), 3),
        })
    if not store["y"]:
        return None, summary
    arrays = {k: np.concatenate(v) for k, v in store.items()}
    return arrays, summary


def main():
    safe_console()
    C.ensure_dirs()
    df = read_sources()                      # 여기서 '같은 사람이 여러 분할에' 같은 실수를 검사한다
    df = df.reset_index(drop=True)
    rows = list(df.iterrows())               # (영상 번호, 행)

    trainval_rows = [(i, r) for i, r in rows if r["split"] in ("train", "val")]
    test_rows = [(i, r) for i, r in rows if r["split"] == "test"]

    print("[학습·검증 영상]")
    trainval, s1 = build(trainval_rows, with_variants=True)
    print("[시험 영상]")
    test, s2 = build(test_rows, with_variants=False)

    videos = pd.DataFrame(s1 + s2)
    videos.to_csv(C.DATASET_DIR / "videos.csv", index=False, encoding="utf-8-sig")
    if trainval is not None:
        np.savez_compressed(C.DATASET_DIR / "trainval.npz", **trainval)
    if test is not None:
        np.savez_compressed(C.DATASET_DIR / "test.npz", **test)

    print("\n=== 원본 윈도우 수 (클래스 x 분할) ===")
    if len(videos):
        table = videos.pivot_table(index="label", columns="split", values="windows",
                                   aggfunc="sum", fill_value=0)
        print(table.reindex(C.CLASSES).fillna(0).astype(int).to_string())
        count = videos.pivot_table(index="label", columns="split", values="video_id",
                                   aggfunc="count", fill_value=0)
        print("\n=== 영상 수 (클래스 x 분할) ===")
        print(count.reindex(C.CLASSES).fillna(0).astype(int).to_string())
    if trainval is not None:
        print(f"\ntrainval.npz: 윈도우 {len(trainval['y'])}개 (변형본 포함), "
              f"pose {trainval['pose'].shape}, hands {trainval['hands'].shape}")
    if test is not None:
        print(f"test.npz    : 윈도우 {len(test['y'])}개, pose {test['pose'].shape}")
    print("다음 단계: python scripts/p3_train.py --exp baseline")


if __name__ == "__main__":
    main()
