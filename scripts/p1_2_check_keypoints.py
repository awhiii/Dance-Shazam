
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                                   # noqa: E402
from shazam import plots, viz                                    # noqa: E402
from shazam.sources import kp_path, read_sources, safe_console   # noqa: E402

PLAN = {"train": 4, "val": 1, "test": 1}     


def preview(kp, path, n=6):

    T = len(kp["pose_ok"])
    w, h = int(kp["width"]), int(kp["height"])
    cell_h = 260
    cell_w = max(80, int(cell_h * w / h))
    sheet = np.full((cell_h, cell_w * n, 3), 18, dtype=np.uint8)
    for i, t in enumerate(np.linspace(0, T - 1, n).astype(int)):
        viz.draw_skeleton(sheet, kp, t, i * cell_w, 0, cell_w, cell_h)
        viz.text(sheet, f"{t / C.FPS:.1f}s", (i * cell_w + 6, 18), 0.45, viz.GRAY, 1)
    ok, buf = cv2.imencode(".jpg", sheet)      # imwrite 는 한글 경로에서 실패할 수 있어 직접 저장
    if ok:
        buf.tofile(str(path))


def ranges(seconds):
    """[0, 1, 2, 7] -> '0-2, 7' (초 번호 목록을 읽기 쉽게)"""
    if not seconds:
        return ""
    out, start, prev = [], seconds[0], seconds[0]
    for s in seconds[1:] + [None]:
        if s is None or s != prev + 1:
            out.append(str(start) if start == prev else f"{start}-{prev}")
            start = s
        prev = s
    return ", ".join(out)


def odd_seconds(kp):

    y = kp["pose_img"][:, :, 1].astype(np.float32)
    y[~kp["pose_ok"].astype(bool)] = np.nan
    with np.errstate(all="ignore"), warnings_off():
        height = np.nanmax(y[:, 27:33], axis=1) - np.nanmin(y[:, :5], axis=1)
        ankle = np.nanmax(y[:, [27, 28]], axis=1)
        median = np.nanmedian(height)
        big, out = [], []
        for sec in range(int(np.ceil(len(y) / C.FPS))):
            a, b = sec * C.FPS, min(len(y), (sec + 1) * C.FPS)
            if np.isnan(height[a:b]).all():
                continue
            if np.nanmedian(height[a:b]) > 1.3 * median:
                big.append(sec)
            if np.nanmedian(ankle[a:b]) > 1.0:
                out.append(sec)
    return big, out, height


class warnings_off:

    def __enter__(self):
        import warnings
        self._cm = warnings.catch_warnings()
        self._cm.__enter__()
        warnings.simplefilter("ignore")

    def __exit__(self, *exc):
        return self._cm.__exit__(*exc)


def flag_preview(kp, sec, height, path):
    w, h = int(kp["width"]), int(kp["height"])
    cell_h = 300
    cell_w = max(90, int(cell_h * w / h))
    t_bad = min(len(height) - 1, sec * C.FPS + C.FPS // 2)
    t_ok = int(np.nanargmin(np.abs(height - np.nanmedian(height))))
    sheet = np.full((cell_h, cell_w * 2 + 12, 3), 18, dtype=np.uint8)
    for i, (t, name) in enumerate(((t_bad, "flagged"), (t_ok, "normal"))):
        x0 = i * (cell_w + 12)
        cv2.rectangle(sheet, (x0, 0), (x0 + cell_w - 1, cell_h - 1), (70, 70, 70), 1)
        viz.draw_skeleton(sheet, kp, t, x0, 0, cell_w, cell_h)
        viz.text(sheet, f"{name} {t / C.FPS:.1f}s", (x0 + 6, 18), 0.45, viz.GRAY, 1)
    ok, buf = cv2.imencode(".jpg", sheet)
    if ok:
        buf.tofile(str(path))


def main():
    safe_console()
    C.ensure_dirs()
    df = read_sources()
    out_dir = C.RESULT_DIR / "keypoint_preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, warnings = [], []
    for _, row in df.iterrows():
        path = kp_path(row)
        if not path.exists():
            warnings.append(f"{row['video_id']}: 키포인트 파일이 없습니다 (p1 미실행 또는 실패)")
            continue
        with np.load(path) as d:
            kp = {k: d[k] for k in d.files}
        n = len(kp["pose_ok"])
        info = {
            "video_id": row["video_id"], "label": row["label"], "split": row["split"],
            "performer": row["performer"], "angle": row["angle"], "place": row["place"],
            "seconds": round(n / C.FPS, 1), "frames": n, "src_fps": round(float(kp["src_fps"]), 1),
            "size": f"{int(kp['width'])}x{int(kp['height'])}",
            "pose_rate": round(float(kp["pose_ok"].mean()), 3),
            "lhand_rate": round(float(kp["lhand_ok"].mean()), 3),
            "rhand_rate": round(float(kp["rhand_ok"].mean()), 3),
        }
        big, feet_out, height = odd_seconds(kp)
        info["size_jump_sec"], info["feet_out_sec"] = ranges(big), ranges(feet_out)
        info["use_from"], info["use_to"] = row["start_sec"], row["end_sec"]      # sources.csv 에 적은 사용 구간
        rows.append(info)
        preview(kp, out_dir / f"{row['video_id']}.jpg")
        if big:
            flag_preview(kp, big[0], height, out_dir / f"{row['video_id']}_flag.jpg")
        if n < C.SEQ_LENGTH + 2 * C.STRIDE:
            warnings.append(f"{row['video_id']}: {info['seconds']}초로 너무 짧습니다 (2초 이상 권장)")
        if info["pose_rate"] < 0.9:
            warnings.append(f"{row['video_id']}: 전신 검출률 {info['pose_rate']:.0%} (사람이 가려지거나 화면 밖?)")

    if not rows:
        raise SystemExit("[오류] 키포인트 파일이 하나도 없습니다. p1 을 먼저 실행하세요.")
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULT_DIR / "data_quality.csv", index=False, encoding="utf-8-sig")

    print("=== 영상별 품질 ===")
    print(table[["video_id", "label", "split", "seconds", "size", "pose_rate",
                 "lhand_rate", "rhand_rate"]].to_string(index=False))

    flagged = table[(table["size_jump_sec"] != "") | (table["feet_out_sec"] != "")]
    if len(flagged):
        print("\n=== 뼈대가 이상한 구간 (초) : 눈으로 확인하고 sources.csv 의 start_sec / end_sec 로 잘라 낸다 ===")
        print(flagged[["video_id", "seconds", "size_jump_sec", "feet_out_sec", "use_from", "use_to"]]
              .to_string(index=False))
        print("  (keypoint_preview/<영상>_flag.jpg 에 이상한 장면과 보통 장면의 뼈대를 나란히 그려 둠)")

    by_class = (table.groupby("label")[["pose_rate", "lhand_rate", "rhand_rate"]].mean()
                .reindex([c for c in C.CLASSES if c in set(table["label"])]).reset_index())
    print("\n=== 클래스별 평균 검출률 ===")
    print(by_class.round(3).to_string(index=False))
    plots.plot_detection(by_class.to_dict("records"), C.RESULT_DIR / "hand_detection.png")

    print(f"\n=== 수량 확인 (클래스당 학습 {PLAN['train']} / 검증 {PLAN['val']} / 시험 {PLAN['test']}) ===")
    count = table.pivot_table(index="label", columns="split", values="video_id",
                              aggfunc="count", fill_value=0)
    for c in C.CLASSES:
        got = {s: int(count.loc[c, s]) if c in count.index and s in count.columns else 0 for s in PLAN}
        short = [f"{s} {got[s]}/{PLAN[s]}" for s in PLAN if got[s] < PLAN[s]]
        status = "충족" if not short else "부족: " + ", ".join(short)
        print(f"  {c:9s} 학습 {got['train']} / 검증 {got['val']} / 시험 {got['test']}  -> {status}")

    if warnings:
        print("\n=== 확인이 필요한 영상 ===")
        for w in warnings:
            print("  -", w)
    print(f"\n저장: {C.RESULT_DIR / 'data_quality.csv'}, hand_detection.png, keypoint_preview/")
    print("다음 단계: python scripts/p2_create_dataset.py")


if __name__ == "__main__":
    main()
