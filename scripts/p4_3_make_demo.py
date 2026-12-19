
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                                   # noqa: E402
from shazam import features as F                                 # noqa: E402
from shazam import inference as I                                # noqa: E402
from shazam import training as T                                 # noqa: E402
from shazam import viz                                           # noqa: E402
from shazam.sources import kp_path, read_sources, safe_console, to_float   # noqa: E402
from shazam.video import Mp4Writer, find_local_video, frames_at_30fps      # noqa: E402


def round_robin(rows):
    by_class = {c: [r for r in rows if r["label"] == c] for c in C.CLASSES}
    ordered = []
    while any(by_class.values()):
        for c in C.CLASSES:
            if by_class[c]:
                ordered.append(by_class[c].pop(0))
    return ordered


def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="final")
    ap.add_argument("--out", default=str(C.DEMO_DIR / "demo.mp4"))
    ap.add_argument("--max-sec", type=float, default=40.0, help="영상 한 편에서 쓸 최대 길이(초)")
    ap.add_argument("--no-bones", action="store_true", help="영상 위에 관절을 그리지 않음")
    ap.add_argument("--only", default="", help="쉼표로 구분한 video_id 만 사용")
    args = ap.parse_args()

    C.ensure_dirs()
    model, ckpt = T.load_checkpoint(args.exp)
    tau = ckpt["threshold"]
    df = read_sources()
    rows = [r for _, r in df[df["split"] == "test"].iterrows()]
    only = {v.strip() for v in args.only.split(",") if v.strip()}
    if only:
        rows = [r for r in rows if r["video_id"] in only]
    rows = round_robin(rows)
    if not rows:
        raise SystemExit("[오류] sources.csv 에 split=test 인 영상이 없습니다.")

    writer = Mp4Writer(args.out, viz.CANVAS_W, viz.CANVAS_H)
    names = " / ".join(C.DISPLAY[c] for c in C.CLASSES)
    writer.write(viz.title_card(
        ["DANCE SHAZAM", "Which challenge is it? (no sound)"],
        [(f"Classes: {names}", viz.WHITE),
         ("Unseen test videos. The label is the model's guess for the last 1 second.", viz.GRAY),
         ("CORRECT / WRONG compares it with the true label. UNKNOWN = low confidence.", viz.GRAY)]),
        repeat=3 * C.FPS)

    report, shown = [], set()
    for n, row in enumerate(rows, start=1):
        vid = row["video_id"]
        video = find_local_video(vid, row["source"])
        npz = kp_path(row)
        if video is None or not npz.exists():
            print(f"[건너뜀] {vid}: 원본 영상 또는 키포인트가 없습니다")
            continue
        with np.load(npz) as d:
            kp = {k: d[k] for k in d.files}
        start, end = to_float(row["start_sec"]), to_float(row["end_sec"])
        first, last = F.frame_range(len(kp["pose_ok"]), start, end)      # 사용할 구간의 프레임 번호
        seq = F.load_sequence(npz, start, end)
        per_frame = I.frame_probs(model, ckpt, seq)            # 프레임별 확률 (직전 1초 기준)
        starts, probs = I.predict_windows(model, ckpt, seq)    # 0.5초 간격 윈도우 (영상 태그용)
        if starts is None:
            print(f"[건너뜀] {vid}: 너무 짧습니다")
            continue

        clip = f"clip {n}/{len(rows)}  {vid}"
        limit = first + min(len(seq["pose"]), int(args.max_sec * C.FPS))
        t, live_wrong, live_all = 0, 0, 0                      # t = 영상 전체 기준 프레임 번호
        for frame, copies, _ in frames_at_30fps(video):
            for _ in range(copies):
                if first <= t < limit:
                    i = t - first                              # 사용할 구간 안에서의 번호
                    p = None if np.isnan(per_frame[i, 0]) else per_frame[i]
                    state = viz.make_state(clip, p, tau, row["label"], kp, t,
                                           footer="prediction = last 1 s (30 frames), smoothed over 5 frames")
                    writer.write(viz.compose(frame, kp, t, state, draw_bones=not args.no_bones))
                    if p is not None:
                        live_all += 1
                        live_wrong += state["label"] not in (row["label"], C.UNKNOWN)
                t += 1
            if t >= limit:
                break

        tag, conf = I.tag(probs.mean(axis=0), ckpt["video_threshold"])      # 영상 전체용 기준
        n_ok = int((probs.argmax(axis=1) == C.CLASSES.index(row["label"])).sum())
        writer.write(viz.clip_card(clip, row["label"], tag, conf, n_ok, len(starts)), repeat=int(1.5 * C.FPS))
        shown.add(row["label"])
        report.append((vid, row["label"], tag, conf, live_wrong / max(1, live_all)))
        print(f"[{n}/{len(rows)}] {vid}: 정답 {row['label']} / 영상 태그 {tag} ({conf:.0%}) / "
              f"틀린 화면 비율 {live_wrong / max(1, live_all):.0%}")

    seconds = writer.frames / C.FPS
    out = writer.close()
    print(f"\n데모 저장: {out}  (길이 {seconds:.0f}초 = {seconds / 60:.1f}분)")

    missing = [c for c in C.CLASSES if c not in shown]
    has_failure = any(tag != true or wrong > 0.05 for _, true, tag, _, wrong in report)
    print("요건 점검")
    print(f"  - 길이 1~3분: {'충족' if 60 <= seconds <= 180 else '벗어남 (--max-sec 로 조절하거나 영상 수를 조정)'}")
    print(f"  - 모든 클래스 등장: {'충족' if not missing else '빠진 클래스 ' + str(missing)}")
    print(f"  - 틀리는 장면 포함: {'충족' if has_failure else '없음 (요건상 최소 1개 필요: 더 어려운 시험 영상을 추가)'}")


if __name__ == "__main__":
    main()
