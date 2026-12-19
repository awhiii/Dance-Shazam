
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def run(args, env):
    print("\n$ python " + " ".join(args), flush=True)
    result = subprocess.run([sys.executable] + args, cwd=REPO, env=env)
    if result.returncode != 0:
        raise SystemExit(f"[실패] {' '.join(args)}")


def main():
    work = Path(os.environ.get("SMOKE_DIR") or REPO / "_smoke_tmp")
    if work.exists() and work.name == "_smoke_tmp":
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SHAZAM_WORKDIR=str(work), PYTHONIOENCODING="utf-8")
    print(f"임시 작업 폴더: {work}")

    run(["tests/make_fake_keypoints.py", "list"], env)
    run(["scripts/p0_split_videos.py"], env)
    run(["tests/make_fake_keypoints.py", "keypoints"], env)
    run(["scripts/p1_2_check_keypoints.py"], env)
    run(["scripts/p2_create_dataset.py"], env)
    run(["scripts/p1_3_motion_profile.py"], env)
    run(["scripts/p1_4_compare_videos.py"], env)
    run(["scripts/p3_train.py", "--exp", "baseline"], env)
    run(["scripts/p3_2_run_experiments.py", "--exps", "E0_baseline,E2_mirror,E3_hands,E8_cnn,E11_upright",
         "--seeds", "0", "--folds", "3"], env)
    run(["scripts/p3_3_compare.py", "--before", "E0_baseline", "--after", "E2_mirror"], env)
    run(["scripts/p3_2_run_experiments.py", "--set-final", "E11_upright"], env)
    run(["scripts/p3_train.py", "--exp", "final"], env)
    run(["scripts/p3_train.py", "--exp", "final_hands"], env)
    run(["scripts/p4_2_evaluate_test.py"], env)
    sample = sorted((work / "data" / "test_keypoints").rglob("*.npz"))[0]
    run(["scripts/p4_predict.py", "--input", str(sample), "--true", sample.parent.name,
         "--render", str(work / "demo" / "skeleton_demo.mp4")], env)

    expected = ["data/dataset/trainval.npz", "data/dataset/test.npz", "checkpoints/baseline.pth",
                "checkpoints/final.pth", "results/experiments.csv", "results/experiments.png",
                "results/test/summary.csv", "results/test/final_confusion.png", "demo/skeleton_demo.mp4",
                "results/motion_profile.png", "results/video_pairs.png", "results/test/final_timeline.png",
                "results/compare/E0_baseline__E2_mirror.png"]
    missing = [p for p in expected if not (work / p).exists()]
    if missing:
        raise SystemExit(f"[실패] 만들어지지 않은 파일: {missing}")
    print("\n모든 단계 통과. (가짜 데이터라서 위 정확도 숫자는 의미가 없습니다)")
    print(f"결과물 위치: {work}")


if __name__ == "__main__":
    main()
