
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from shazam import config as C                    # noqa: E402
from shazam import plots                          # noqa: E402
from shazam.sources import safe_console           # noqa: E402


def load(name):
    p = C.RESULT_DIR / "experiments" / name / "summary.json"
    if not p.exists():
        raise SystemExit(f"[오류] {name} 실험 결과가 없습니다. python scripts/p3_2_run_experiments.py --exps {name}")
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    safe_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    args = ap.parse_args()
    a, b = load(args.before), load(args.after)

    out = C.RESULT_DIR / "compare"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.before}__{args.after}.png"
    plots.plot_confusion_pair(
        a["confusion"], b["confusion"], path,
        title_before=f"Before: {args.before}  ({a['val_acc']:.1%})",
        title_after=f"After: {args.after}  ({b['val_acc']:.1%})")

    print(f"바꾼 것: {b['change']}")
    print(f"검증 정확도: {a['val_acc']:.1%} ± {a['val_acc_std']:.1%}  ->  {b['val_acc']:.1%} ± {b['val_acc_std']:.1%}"
          f"   (변화 {100 * (b['val_acc'] - a['val_acc']):+.1f}%p)")
    noise = max(a["val_acc_std"], b["val_acc_std"])
    if abs(b["val_acc"] - a["val_acc"]) <= noise:
        print(f"  * 변화가 시드 간 표준편차({noise:.1%}) 안쪽이다. 좋아졌다/나빠졌다고 말하기 어렵다.")
    print("클래스별 재현율 변화")
    for c in C.CLASSES:
        d = b["recall"][c] - a["recall"][c]
        mark = "  <- 나빠짐" if d < -0.03 else ""
        print(f"  {C.DISPLAY[c]:7s} {a['recall'][c]:.0%} -> {b['recall'][c]:.0%}  ({100 * d:+.0f}%p){mark}")
    for name, s in ((args.before, a), (args.after, b)):
        pairs = ", ".join(f"{C.DISPLAY[d['true']]}->{C.DISPLAY[d['pred']]} {d['rate']:.0%}"
                          for d in s.get("top_confusions", []))
        print(f"가장 헷갈린 쌍 [{name}]: {pairs or '없음'}")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
