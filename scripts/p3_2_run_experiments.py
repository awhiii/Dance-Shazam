
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                    # noqa: E402
from shazam import experiments as E               # noqa: E402
from shazam import features as F                  # noqa: E402
from shazam import plots                          # noqa: E402
from shazam import training as T                  # noqa: E402
from shazam.sources import safe_console           # noqa: E402

EXP_DIR = C.RESULT_DIR / "experiments"


def assign_folds(videos, n_folds=0, seed=0):
    tv = videos[videos["split"].isin(["train", "val"]) & (videos["windows"] > 0)]
    people = {c: sorted(tv.loc[tv["label"] == c, "performer"].unique()) for c in C.CLASSES}
    smallest = min((len(p) for p in people.values() if len(p) > 0), default=0)
    k = n_folds or min(6, smallest)
    if k < 2:
        raise SystemExit("[오류] 교차검증을 하려면 클래스마다 서로 다른 출연자의 영상이 2개 이상 필요합니다.")
    rng = np.random.default_rng(seed)
    fold_of = {}
    for c in C.CLASSES:
        new_people = [p for p in people[c] if p not in fold_of]
        rng.shuffle(new_people)
        used = Counter(fold_of[p] for p in people[c] if p in fold_of)
        order = sorted(range(k), key=lambda f: used[f])      # 이 클래스가 아직 적게 들어간 묶음부터
        for i, p in enumerate(new_people):
            fold_of[p] = order[i % k]
    return {int(r.vid): fold_of[r.performer] for r in tv.itertuples()}, k


def top_confusions(cm, k=3):
    cm = np.asarray(cm)
    pairs = []
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": C.CLASSES[i], "pred": C.CLASSES[j], "count": int(cm[i, j]),
                              "rate": float(cm[i, j] / max(1, cm[i].sum()))})
    return sorted(pairs, key=lambda d: -d["count"])[:k]


def accuracy(model, X, y, device):
    if len(y) == 0:
        return 0, 0
    pred = T.predict_proba(model, X, device).argmax(axis=1)
    return int((pred == y).sum()), len(y)


def run_experiment(name, data, videos, folds, k, seeds, device):
    spec = E.EXPERIMENTS[name]
    cfg = spec["cfg"]
    n_cls = len(C.CLASSES)
    orig = data["aug"] == F.AUG_CODES["orig"]
    fold_arr = np.array([folds.get(int(v), -1) for v in data["vid"]])
    in_cv = fold_arr >= 0
    eval_idx = np.flatnonzero(orig & in_cv)                 # 평가 대상: 원본 윈도우 전부
    y_eval = data["y"][eval_idx].astype(np.int64)
    vid_eval = data["vid"][eval_idx]

    groups = F.feature_groups(cfg["body"], cfg["hands"], cfg["vel"])
    diag = Counter()                                        # 진단별 (맞은 수, 전체 수)
    group_cm = {g: np.zeros((n_cls, n_cls), dtype=np.int64) for g in groups}
    histories, seed_rows, oof_all = [], [], []
    cm_sum = np.zeros((n_cls, n_cls), dtype=np.int64)
    best_accs, train_accs, feat_dim, n_params, n_train = [], [], 0, 0, []

    for seed in seeds:
        oof = np.zeros((len(eval_idx), n_cls), dtype=np.float32)   # out-of-fold 예측
        for fold in range(k):
            is_val = fold_arr == fold
            train = T.select(data, in_cv & ~is_val & T.aug_mask(data, cfg["aug"]))
            val = T.select(data, is_val & orig)
            if len(val["y"]) == 0:
                continue
            X_tr, y_tr = T.make_xy(train, cfg)
            X_va, y_va = T.make_xy(val, cfg)
            model, history, best = T.train_model(cfg, X_tr, y_tr, X_va, y_va,
                                                 seed=seed * 100 + fold, device=device)
            feat_dim, n_params = X_tr.shape[2], T.count_parameters(model)
            n_train.append(len(y_tr))
            histories.append(history)
            best_accs.append(best["val_acc"])
            train_accs.append(history[-1]["train_acc"])


            probs = T.predict_proba(model, X_va, device)
            oof[np.isin(eval_idx, np.flatnonzero(is_val & orig))] = probs


            checks = {
                "shuffle": F.shuffle_frames(val, seed=seed),     
                "freeze": F.freeze_frames(val),                  
                "yaw+45": F.rotate_yaw(val, 45),                 
                "yaw-45": F.rotate_yaw(val, -45),
            }
            if cfg["hands"]:
                checks["nohands"] = F.drop_hands(val)             
            for aug_name in ("mirror", "slow", "fast"):           
                checks[aug_name] = T.select(data, is_val & (data["aug"] == F.AUG_CODES[aug_name]))
            for check, d in checks.items():
                if len(d["y"]) == 0:
                    continue
                Xc, yc = T.make_xy(d, cfg)
                ok, n = accuracy(model, Xc, yc, device)
                diag[check, "ok"] += ok
                diag[check, "n"] += n

            perm = np.random.default_rng(seed).permutation(len(y_va))
            for g, cols in groups.items():
                Xp = X_va.copy()
                Xp[:, :, cols] = X_va[perm][:, :, cols]
                pred = T.predict_proba(model, Xp, device).argmax(axis=1)
                group_cm[g] += T.confusion_matrix(y_va, pred)

        cm = T.confusion_matrix(y_eval, oof.argmax(axis=1))
        cm_sum += cm
        m = T.metrics_from_cm(cm)
        per_video = T.video_level(oof, vid_eval)
        truth = {int(v): int(y_eval[vid_eval == v][0]) for v in np.unique(vid_eval)}
        m["video_acc"] = float(np.mean([int(np.argmax(p)) == truth[v] for v, p in per_video.items()]))
        seed_rows.append(m)
        oof_all.append(oof)

    acc = np.array([r["accuracy"] for r in seed_rows])
    recall = np.mean([r["recall"] for r in seed_rows], axis=0)
    mean_oof = np.mean(oof_all, axis=0)
    tau, tau_rows = T.choose_threshold(np.concatenate(oof_all), np.tile(y_eval, len(seeds)))

    video_probs, video_true = [], []
    for o in oof_all:
        for v, p in T.video_level(o, vid_eval).items():
            video_probs.append(p)
            video_true.append(truth[v])
    video_tau, video_tau_rows = T.choose_threshold(np.array(video_probs), np.array(video_true))


    diag_acc = {c: diag[c, "ok"] / diag[c, "n"] for c in {k_[0] for k_ in diag} if diag[c, "n"] > 0}
    if "yaw+45" in diag_acc and "yaw-45" in diag_acc:
        diag_acc["yaw45"] = (diag_acc.pop("yaw+45") + diag_acc.pop("yaw-45")) / 2
    base_recall = np.array(T.metrics_from_cm(cm_sum)["recall"])
    group_drop = {g: (base_recall - np.array(T.metrics_from_cm(m_)["recall"])).tolist()
                  for g, m_ in group_cm.items()}


    vrows = []
    for v in np.unique(vid_eval):
        mask = vid_eval == v
        info = videos.loc[videos["vid"] == v].iloc[0]
        p = mean_oof[mask].mean(axis=0)
        win_acc = float(np.mean([(o[mask].argmax(axis=1) == y_eval[mask]).mean() for o in oof_all]))
        vrows.append({"video_id": info["video_id"], "label": info["label"], "performer": info["performer"],
                      "windows": int(mask.sum()), "window_acc": round(win_acc, 3),
                      "video_pred": C.CLASSES[int(np.argmax(p))], "video_conf": round(float(p.max()), 3)})

    out = EXP_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(vrows).to_csv(out / "videos.csv", index=False, encoding="utf-8-sig")
    plots.plot_confusion(cm_sum, out / "confusion.png", title=f"{name}: cross-validation windows",
                         subtitle=f"accuracy {acc.mean():.1%} (sum over {len(seeds)} seeds)")
    plots.plot_curves(histories, out / "curves.png", title=f"{name}: learning curves ({len(histories)} runs)")
    plots.plot_threshold(tau_rows, tau, out / "threshold.png")
    if group_drop:
        names = list(group_drop)
        plots.plot_matrix([group_drop[g] for g in names], names, plots.class_names(),
                          out / "body_part_importance.png",
                          title=f"{name}: recall drop (points) when one body part is scrambled",
                          fmt="{:.0%}", vmin=0.0, vmax=max(0.3, float(np.max(list(group_drop.values())))))

    summary = {
        "exp": name, "parent": spec["parent"], "change": spec["change"], "cfg": cfg,
        "setting": E.describe(cfg), "feat_dim": int(feat_dim), "params": int(n_params),
        "train_windows": int(np.mean(n_train)), "folds": k, "seeds": list(seeds),
        "val_acc": float(acc.mean()), "val_acc_std": float(acc.std()),
        "val_acc_best_epoch": float(np.mean(best_accs)),
        "train_acc": float(np.mean(train_accs)),
        "gap": float(np.mean(train_accs) - acc.mean()),
        "macro_f1": float(np.mean([r["macro_f1"] for r in seed_rows])),
        "video_acc": float(np.mean([r["video_acc"] for r in seed_rows])),
        "recall": {c: float(recall[i]) for i, c in enumerate(C.CLASSES)},
        "other_false_tag": float(1.0 - recall[C.CLASSES.index("other")]),
        "diag": {k_: float(v) for k_, v in sorted(diag_acc.items())},
        "body_part_drop": group_drop, "threshold": float(tau), "threshold_table": tau_rows,
        "video_threshold": float(video_tau), "video_threshold_table": video_tau_rows,
        "confusion": cm_sum.tolist(), "top_confusions": top_confusions(cm_sum),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


def rebuild_tables():

    rows = []
    for name in E.DEFAULT_ORDER:
        p = EXP_DIR / name / "summary.json"
        if p.exists():
            rows.append(json.loads(p.read_text(encoding="utf-8")))
    if not rows:
        return rows
    flat = []
    for r in rows:
        d = {"exp": r["exp"], "parent": r["parent"] or "-", "change": r["change"], "setting": r["setting"],
             "input_dim": r["feat_dim"], "params": r["params"],
             "val_acc": round(r["val_acc"], 4), "val_acc_std": round(r["val_acc_std"], 4),
             "video_acc": round(r["video_acc"], 4), "macro_f1": round(r["macro_f1"], 4),
             "train_acc": round(r["train_acc"], 4), "gap": round(r["gap"], 4)}
        d.update({f"recall_{c}": round(v, 4) for c, v in r["recall"].items()})
        d.update({f"diag_{k_}": round(v, 4) for k_, v in r["diag"].items()})
        d["threshold"] = r["threshold"]
        flat.append(d)
    table = pd.DataFrame(flat)
    table.to_csv(C.RESULT_DIR / "experiments.csv", index=False, encoding="utf-8-sig")

    lines = ["| 실험 | 바꾼 것 (부모) | 입력 D | 검증 정확도 | 영상 단위 | Train-Val 차 | "
             + " | ".join(C.DISPLAY[c] for c in C.CLASSES) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(C.CLASSES)]
    for r in rows:
        lines.append(f"| {r['exp']} | {r['change']} ({r['parent'] or '-'}) | {r['feat_dim']} | "
                     f"{r['val_acc']:.1%} ± {r['val_acc_std']:.1%} | {r['video_acc']:.1%} | {r['gap']:+.1%} | "
                     + " | ".join(f"{r['recall'][c]:.0%}" for c in C.CLASSES) + " |")
    (C.RESULT_DIR / "experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    k = rows[0]["folds"]
    # 최종 모델(configs/final.json)까지 이어진 실험들 = 채택한 변경. 최종 모델을 정하기 전에는 전부 같은 색.
    kept = None
    if C.FINAL_CONFIG.exists():
        kept, name = set(), E.read_final()["exp"]
        while name:
            kept.add(name)
            name = E.EXPERIMENTS[name]["parent"] if name in E.EXPERIMENTS else None
    plots.plot_experiments(rows, C.RESULT_DIR / "experiments.png", kept=kept,
                           title=f"Cross-validation accuracy by experiment ({k} folds, split by performer)")
    plots.plot_matrix([[r["recall"][c] for c in C.CLASSES] for r in rows], [r["exp"] for r in rows],
                      plots.class_names(), C.RESULT_DIR / "recall_by_experiment.png",
                      title="Per-class recall by experiment (cross-validation)")
    return rows


def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default="", help="쉼표로 구분한 실험 이름 (비우면 전체)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", type=int, default=0, help="묶음 수 (0 = 자동, 최대 6)")
    ap.add_argument("--set-final", default="", help="이 실험을 최종 모델로 지정하고 종료")
    ap.add_argument("--tables-only", action="store_true", help="실험은 돌리지 않고 저장된 결과로 표·그래프만 다시 만든다")
    args = ap.parse_args()
    C.ensure_dirs()
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    if args.tables_only:
        rows = rebuild_tables()
        print(f"표 다시 만듦: 실험 {len(rows)}개 -> {C.RESULT_DIR / 'experiments.csv'}, experiments.md, experiments.png")
        return

    if args.set_final:
        p = EXP_DIR / args.set_final / "summary.json"
        if not p.exists():
            raise SystemExit(f"[오류] {args.set_final} 실험 결과가 없습니다. 먼저 실험을 돌리세요.")
        s = json.loads(p.read_text(encoding="utf-8"))
        final = {"exp": args.set_final, "threshold": s["threshold"],
                 "video_threshold": s.get("video_threshold", s["threshold"])}
        C.FINAL_CONFIG.write_text(json.dumps(final, indent=1), encoding="utf-8")
        rebuild_tables()                 # 그래프에 '채택한 실험' 색을 반영
        print(f"최종 모델 지정: {final}  -> {C.FINAL_CONFIG}")
        print("다음 단계: python scripts/p3_train.py --exp final")
        return

    names = [n.strip() for n in args.exps.split(",") if n.strip()] or E.DEFAULT_ORDER
    for n in names:
        if n not in E.EXPERIMENTS:
            raise SystemExit(f"[오류] 모르는 실험: {n}. 가능한 이름: {', '.join(E.EXPERIMENTS)}")
    seeds = [int(s) for s in args.seeds.split(",")]

    data = T.load_windows("trainval")
    videos = T.load_videos()
    folds, k = assign_folds(videos, args.folds)
    device = T.get_device()
    print(f"Device: {device} | 교차검증 {k}묶음 | 시드 {seeds} | 실험 {len(names)}개")
    for f in range(k):
        ids = [v for v, ff in folds.items() if ff == f]
        print(f"  묶음 {f}: " + ", ".join(videos.loc[videos['vid'].isin(ids), 'video_id']))

    for name in names:
        t0 = time.time()
        s = run_experiment(name, data, videos, folds, k, seeds, device)
        rec = " ".join(f"{C.DISPLAY[c]} {v:.0%}" for c, v in s["recall"].items())
        print(f"[{name}] 검증 {s['val_acc']:.1%} ± {s['val_acc_std']:.1%} | 영상 단위 {s['video_acc']:.1%} | "
              f"학습 {s['train_acc']:.1%} | {rec} | {time.time() - t0:.0f}초")
        print("    진단: " + ", ".join(f"{k_} {v:.0%}" for k_, v in s["diag"].items()))
        if s["top_confusions"]:
            print("    가장 헷갈린 쌍(정답->예측): " + ", ".join(
                f"{C.DISPLAY[d['true']]}->{C.DISPLAY[d['pred']]} {d['rate']:.0%}" for d in s["top_confusions"]))
    rebuild_tables()
    print(f"\n저장: {C.RESULT_DIR / 'experiments.csv'}, experiments.md, experiments.png, experiments/<실험>/")


if __name__ == "__main__":
    main()
