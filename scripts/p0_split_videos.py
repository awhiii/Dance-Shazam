
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                                              # noqa: E402
from shazam.sources import COLUMNS, SPLITS, read_sources, safe_console, validate   # noqa: E402


def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test", type=int, default=3, help="클래스당 시험 영상 수")
    ap.add_argument("--val", type=int, default=1, help="클래스당 검증 영상 수")
    args = ap.parse_args()

    df = read_sources(check=False)
    assigned = {}                                   # 출연자 -> 분할
    for _, row in df[df["split"].isin(SPLITS)].iterrows():
        if assigned.get(row["performer"], row["split"]) != row["split"]:
            raise SystemExit(f"[오류] 출연자 '{row['performer']}' 의 split 이 영상마다 다릅니다.")
        assigned[row["performer"]] = row["split"]

    rng = np.random.default_rng(args.seed)
    for c in C.CLASSES:
        g = df[df["label"] == c]
        count = {s: int(g["performer"].map(assigned).eq(s).sum()) for s in SPLITS}
        people = sorted(p for p in g["performer"].unique() if p not in assigned)
        rng.shuffle(people)                         # 시드 고정 무작위
        for p in people:
            n_videos = int((g["performer"] == p).sum())
            if count["test"] < args.test:
                split = "test"
            elif count["val"] < args.val:
                split = "val"
            else:
                split = "train"
            assigned[p] = split
            count[split] += n_videos

    df["split"] = df["performer"].map(assigned)
    validate(df)
    df[COLUMNS].to_csv(C.SOURCES_CSV, index=False, encoding="utf-8-sig")

    print(f"시드 {args.seed} 로 나눈 결과 (영상 수)")
    table = df.pivot_table(index="label", columns="split", values="video_id", aggfunc="count", fill_value=0)
    print(table.reindex(C.CLASSES).fillna(0).astype(int).to_string())
    for c in C.CLASSES:
        tests = df[(df["label"] == c) & (df["split"] == "test")]["video_id"].tolist()
        print(f"  {c:7s} 시험 영상: {', '.join(tests)}")
    print(f"저장: {C.SOURCES_CSV}")


if __name__ == "__main__":
    main()
