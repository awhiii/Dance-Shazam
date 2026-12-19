
import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                    # noqa: E402
from shazam import experiments as E               # noqa: E402
from shazam import inference as I                 # noqa: E402
from shazam import plots                          # noqa: E402
from shazam import training as T                  # noqa: E402
from shazam.sources import safe_console           # noqa: E402


def evaluate(name, test, videos, out_dir):
    model, ckpt = T.load_checkpoint(name)
    tau, video_tau = ckpt["threshold"], ckpt["video_threshold"]      # '모름' 기준: 윈도우용, 영상용
    y, vid = test["y"].astype(np.int64), test["vid"]
    probs = T.predict_proba(model, I.features_for(ckpt, test))
    pred, conf = probs.argmax(axis=1), probs.max(axis=1)

    cm = T.confusion_matrix(y, pred)
    m = T.metrics_from_cm(cm)
    answered = conf >= tau                                   # '모름'이 아닌 윈도우
    acc_answered = float((pred[answered] == y[answered]).mean()) if answered.any() else 0.0

    # 영상 단위: 윈도우 확률 평균 -> 라벨 (낮으면 '모름')
    vrows, v_ok, v_ok_strict, v_unknown = [], 0, 0, 0
    for v, p in T.video_level(probs, vid).items():
        info = videos.loc[videos["vid"] == v].iloc[0]
        mask = vid == v
        label, c = I.tag(p, video_tau)
        top = C.CLASSES[int(np.argmax(p))]
        v_ok += top == info["label"]
        v_ok_strict += label == info["label"]
        v_unknown += label == C.UNKNOWN
        vrows.append({"video_id": info["video_id"], "true": info["label"], "performer": info["performer"],
                      "windows": int(mask.sum()), "window_acc": round(float((pred[mask] == y[mask]).mean()), 3),
                      "video_top": top, "video_tag": label, "confidence": round(c, 3),
                      "result": "모름" if label == C.UNKNOWN else ("정답" if label == info["label"] else "오답")})
    n_videos = len(vrows)

    name_of = dict(zip(videos["vid"], videos["video_id"]))
    windows = []                                             # 모든 윈도우의 예측 (시간 순서)
    for i in range(len(y)):
        s = int(test["start"][i])
        windows.append({"video_id": name_of[int(vid[i])], "start_sec": round(s / C.FPS, 1),
                        "end_sec": round((s + C.SEQ_LENGTH) / C.FPS, 1), "true": C.CLASSES[int(y[i])],
                        "pred": C.CLASSES[int(pred[i])], "confidence": round(float(conf[i]), 3),
                        "answered": bool(answered[i])})
    wrong = [w for w in windows if w["pred"] != w["true"]]
    cols = ["video_id", "start_sec", "end_sec", "true", "pred", "confidence", "answered"]

    pd.DataFrame(vrows).to_csv(out_dir / f"{name}_videos.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(windows, columns=cols).to_csv(out_dir / f"{name}_windows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(wrong, columns=cols).to_csv(out_dir / f"{name}_wrong_windows.csv", index=False,
                                             encoding="utf-8-sig")
    plots.plot_timeline(windows, out_dir / f"{name}_timeline.png",
                        title=f"{name}: prediction for every 1-second window of the TEST videos")
    plots.plot_confusion(cm, out_dir / f"{name}_confusion.png", title=f"{name}: TEST windows (unseen videos)",
                         subtitle=f"accuracy {m['accuracy']:.1%}, {n_videos} videos")

    row = {"model": name, "setting": f"{ckpt['cfg']['model']}, D={ckpt['feat_dim']}",
           "test_windows": len(y), "window_acc": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
           "video_acc": round(v_ok / n_videos, 4), "tau": tau, "video_tau": video_tau,
           "window_coverage": round(float(answered.mean()), 4), "window_acc_answered": round(acc_answered, 4),
           "video_correct": int(v_ok_strict), "video_unknown": int(v_unknown),
           "video_wrong": int(n_videos - v_ok_strict - v_unknown), "videos": n_videos}
    row.update({f"recall_{c}": round(r, 4) for c, r in zip(C.CLASSES, m["recall"])})
    return row, cm, wrong


def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default="", help="비우면 baseline, final, 그리고 손 입력만 다른 짝")
    args = ap.parse_args()
    if not args.exps:
        args.exps = f"baseline,final,{E.hands_pair()}"
    C.ensure_dirs()
    out_dir = C.RESULT_DIR / "test"
    out_dir.mkdir(parents=True, exist_ok=True)

    test = T.load_windows("test")
    videos = T.load_videos()
    rows = []
    for name in [n.strip() for n in args.exps.split(",") if n.strip()]:
        if not (C.CKPT_DIR / f"{name}.pth").exists():
            print(f"[건너뜀] checkpoints/{name}.pth 가 없습니다 (python scripts/p3_train.py --exp {name})")
            continue
        row, cm, wrong = evaluate(name, test, videos, out_dir)
        rows.append(row)
        print(f"\n[{name}] 윈도우 정확도 {row['window_acc']:.1%} | 영상 단위 {row['video_acc']:.1%} | "
              f"macro-F1 {row['macro_f1']:.3f}")
        print("   클래스별 재현율: " + ", ".join(f"{C.DISPLAY[c]} {row['recall_' + c]:.0%}" for c in C.CLASSES))
        print(f"   '모름' 기준(윈도우) {row['tau']:.2f}: 답한 비율 {row['window_coverage']:.0%}, "
              f"답한 것 중 정답 {row['window_acc_answered']:.1%}")
        print(f"   '모름' 기준(영상) {row['video_tau']:.2f}: 영상 {row['videos']}편 = 정답 {row['video_correct']} / "
              f"모름 {row['video_unknown']} / 오답 {row['video_wrong']}")
        pairs = {}
        for w in wrong:
            pairs[(w["true"], w["pred"])] = pairs.get((w["true"], w["pred"]), 0) + 1
        top = sorted(pairs.items(), key=lambda kv: -kv[1])[:3]
        if top:
            print("   많이 헷갈린 쌍(정답->예측): " + ", ".join(f"{a}->{b} {n}회" for (a, b), n in top))
    if not rows:
        raise SystemExit("[오류] 평가할 모델이 없습니다.")

    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    lines = ["| 모델 | 윈도우 정확도 | 영상 단위 | macro-F1 | " + " | ".join(C.DISPLAY[c] for c in C.CLASSES)
             + " | 모름 적용: 정답/모름/오답 |", "|---|---|---|---|" + "---|" * len(C.CLASSES) + "---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['window_acc']:.1%} | {r['video_acc']:.1%} | {r['macro_f1']:.3f} | "
                     + " | ".join(f"{r['recall_' + c]:.0%}" for c in C.CLASSES)
                     + f" | {r['video_correct']}/{r['video_unknown']}/{r['video_wrong']} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out_dir / "eval_log.txt", "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}  evaluated: "
                f"{', '.join(r['model'] for r in rows)}\n")
    print(f"\n저장: {out_dir}/summary.csv, <모델>_confusion.png, <모델>_videos.csv, <모델>_wrong_windows.csv")


if __name__ == "__main__":
    main()
