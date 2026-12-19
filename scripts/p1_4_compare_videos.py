
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                    # noqa: E402
from shazam import features as F                  # noqa: E402
from shazam import plots                          # noqa: E402
from shazam.sources import kp_path, read_sources, safe_console, to_float   # noqa: E402

BODY = list(range(11, 33))          # 어깨부터 발까지 22개 관절 (얼굴 점은 뺀다)
MAX_SHIFT = 14 * C.FPS              # 최대 14초까지 밀어 본다
MIN_OVERLAP = 5 * C.FPS             # 5초 이상 겹칠 때만 비교한다
MATCH_RATIO, MATCH_SHIFT, MATCH_GAP = 0.85, 5.0, 0.05


def frame_poses(seq):
    return F.normalize_body(seq["pose"][:, None])[:, 0]      # 프레임 1개를 길이 1짜리 윈도우로 보고 정규화


def best_shift(a, b):

    best, best_d, all_d = None, 1e9, []
    for shift in range(-MAX_SHIFT, MAX_SHIFT + 1, 3):
        i0, j0 = max(0, shift), max(0, -shift)
        n = min(len(a) - i0, len(b) - j0)
        if n < MIN_OVERLAP:
            continue
        d = float(np.linalg.norm(a[i0:i0 + n, BODY] - b[j0:j0 + n, BODY], axis=2).mean())
        all_d.append(d)
        if d < best_d:
            best, best_d = shift, d
    if best is None:
        return 1.0, 0.0
    return best_d / float(np.median(all_d)), best / C.FPS


def compare(seq_a, seq_b):
    a = frame_poses(seq_a)
    same, shift_s = best_shift(a, frame_poses(seq_b))
    mirror, shift_m = best_shift(a, frame_poses(F.mirror_sequence(seq_b)))
    ratio, shift, kind = (same, shift_s, "same") if same <= mirror else (mirror, shift_m, "mirror")
    if ratio > MATCH_RATIO or abs(shift) > MATCH_SHIFT or abs(same - mirror) < MATCH_GAP:
        kind = "-"
    return {"same": round(same, 2), "mirror": round(mirror, 2), "shift_sec": round(shift, 1), "result": kind}


def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-test", action="store_true", help="시험 영상도 포함 (시험 평가가 끝난 뒤에만)")
    args = ap.parse_args()
    C.ensure_dirs()

    df = read_sources()
    if not args.include_test:
        df = df[df["split"] != "test"]
    seqs = {}
    for _, row in df.iterrows():
        path = kp_path(row)
        if path.exists():
            seqs[row["video_id"]] = F.load_sequence(path, to_float(row["start_sec"]), to_float(row["end_sec"]))

    rows, grids = [], {}
    for label in C.CLASSES:
        ids = [v for v in df.loc[df["label"] == label, "video_id"] if v in seqs]
        grid = {a: {b: None for b in ids} for a in ids}
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                r = compare(seqs[a], seqs[b])
                rows.append({"label": label, "A": a, "B": b, **r})
                grid[a][b] = grid[b][a] = r
        grids[label] = (ids, grid)

    stem = "video_pairs_all" if args.include_test else "video_pairs"
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULT_DIR / f"{stem}.csv", index=False, encoding="utf-8-sig")

    print("=== 같은 라벨 영상 쌍 비교 (same/mirror 숫자가 작을수록 잘 맞음) ===")
    print(out.to_string(index=False))
    print("\n=== 라벨별 요약 ===")
    for label in C.CLASSES:
        sub = out[out["label"] == label]
        if len(sub) == 0:
            continue
        n = sub["result"].value_counts()
        print(f"  {label:7s} 쌍 {len(sub):2d}개: 같은 방향 {n.get('same', 0)}, 좌우 반대 {n.get('mirror', 0)}, "
              f"못 찾음 {n.get('-', 0)}")
    plots.plot_video_pairs(grids, C.RESULT_DIR / f"{stem}.png")
    print(f"\n저장: {C.RESULT_DIR / (stem + '.csv')}, {stem}.png")
    print("읽는 법: mirror 가 많으면 좌우 반전 영상이 섞여 있다는 뜻 -> 좌우 반전 증강(E2)을 시험해 볼 근거.")
    print("        한 라벨 안에서 '-' 가 많으면 서로 다른 구간(또는 다른 춤)이 섞여 있다는 뜻.")


if __name__ == "__main__":
    main()
