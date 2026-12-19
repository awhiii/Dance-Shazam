import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                    # noqa: E402
from shazam import features as F                  # noqa: E402
from shazam import inference as I                 # noqa: E402
from shazam import training as T                  # noqa: E402
from shazam import viz                            # noqa: E402
from shazam.sources import read_sources, safe_console, to_float   # noqa: E402
from shazam.video import Mp4Writer                # noqa: E402


def lookup_range(video_id):
    """data/sources.csv 에서 이 영상의 사용 구간(start_sec, end_sec)을 찾는다. 없으면 (None, None)."""
    try:
        df = read_sources(check=False)
    except SystemExit:
        return None, None
    rows = df[df["video_id"] == video_id]
    if len(rows) == 0:
        return None, None
    return to_float(rows.iloc[0]["start_sec"]), to_float(rows.iloc[0]["end_sec"])


def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="p1 이 만든 키포인트 파일(.npz)")
    ap.add_argument("--exp", default="final", help="사용할 모델 (checkpoints/<이름>.pth)")
    ap.add_argument("--render", default="", help="스켈레톤 데모 영상을 저장할 경로(.mp4)")
    ap.add_argument("--true", default="", help="정답 라벨 (화면 표시용, 선택)")
    args = ap.parse_args()

    path = Path(args.input)
    if not path.exists():
        raise SystemExit(f"[오류] 파일이 없습니다: {path}")
    model, ckpt = T.load_checkpoint(args.exp)
    tau = ckpt["threshold"]
    start, end = lookup_range(path.stem)             # sources.csv 에 적힌 사용 구간(없으면 영상 전체)
    seq = F.load_sequence(path, start, end)
    starts, probs = I.predict_windows(model, ckpt, seq)
    if starts is None:
        raise SystemExit("[오류] 영상이 1초(30프레임)보다 짧거나 전신이 잡히지 않았습니다.")

    print(f"\nInput: {path.name} | Frames: {len(seq['pose'])} | Sequences: {len(starts)} | Model: {args.exp}")
    print("\n1초 윈도우별 예측:")
    for s, p in zip(starts, probs):
        label, conf = I.tag(p, tau)
        print(f"  {s / C.FPS:5.1f}~{(s + C.SEQ_LENGTH) / C.FPS:5.1f}초  {C.DISPLAY.get(label, label):9s} {conf:.2f}")

    mean = probs.mean(axis=0)                     # 윈도우 확률의 평균 = 영상 단위 확률
    print("\nPrediction probabilities (영상 전체 평균):")
    for c, p in zip(C.CLASSES, mean):
        print(f"  {C.DISPLAY[c]:9s}: {p:.4f}")
    video_tau = ckpt["video_threshold"]           # 영상 전체용 '모름' 기준 (윈도우용과 따로 정한 값)
    label, conf = I.tag(mean, video_tau)
    print(f"\nPredicted action: {C.DISPLAY.get(label, label)}  (confidence {conf:.2f}, unknown below {video_tau:.2f})")

    if args.render:
        with np.load(path) as d:
            kp = {k: d[k] for k in d.files}
        per_frame = I.frame_probs(model, ckpt, seq)
        true = args.true if args.true in C.CLASSES else None
        first, _ = F.frame_range(len(kp["pose_ok"]), start, end)
        writer = Mp4Writer(args.render, viz.CANVAS_W, viz.CANVAS_H)
        for i in range(len(seq["pose"])):
            t = first + i                              # 영상 전체 기준 프레임 번호
            p = None if np.isnan(per_frame[i, 0]) else per_frame[i]
            state = viz.make_state(path.stem, p, tau, true, kp, t, footer="skeleton view (no raw video)")
            writer.write(viz.compose(None, kp, t, state))
        out = writer.close()
        print(f"스켈레톤 데모 저장: {out}")


if __name__ == "__main__":
    main()
