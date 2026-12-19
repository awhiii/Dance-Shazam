
import sys

import pandas as pd

from . import config as C

COLUMNS = ["video_id", "label", "split", "performer", "source",
           "start_sec", "end_sec", "angle", "place", "note"]
SPLITS = ["train", "val", "test"]


def safe_console():

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass


def read_sources(path=None, check=True):
    path = path or C.SOURCES_CSV
    if not path.exists():
        raise SystemExit(f"[오류] 영상 목록 파일이 없습니다: {path}")
    df = None
    for enc in ("utf-8-sig", "cp949"):          # 엑셀에서 저장하면 cp949 일 수 있음
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise SystemExit(f"[오류] {path} 의 글자 인코딩을 읽지 못했습니다 (UTF-8 로 저장하세요).")

    df.columns = [c.strip().lower() for c in df.columns]
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df = df[COLUMNS].apply(lambda s: s.astype(str).str.strip())
    df = df[df["video_id"] != ""].reset_index(drop=True)
    df["label"] = df["label"].str.lower()
    df["split"] = df["split"].str.lower()

    empty = df["source"] == ""
    if empty.any():
        print(f"[안내] sources.csv 에서 source 가 빈 {int(empty.sum())}개 행은 아직 준비 전으로 보고 건너뜁니다.")
        df = df[~empty].reset_index(drop=True)
    if len(df) == 0:
        raise SystemExit(f"[오류] {path} 에 채워진 영상이 없습니다. source 칸에 유튜브 주소나 self 를 적으세요.")
    if check:
        validate(df)
    return df


def validate(df):

    problems = []
    dup = df["video_id"][df["video_id"].duplicated()].unique().tolist()
    if dup:
        problems.append(f"video_id 가 겹칩니다: {dup}")
    bad = df[~df["label"].isin(C.CLASSES)]
    if len(bad):
        problems.append(f"label 은 {C.CLASSES} 중 하나여야 합니다: {bad['video_id'].tolist()}")
    bad = df[~df["split"].isin(SPLITS)]
    if len(bad):
        problems.append(f"split 은 {SPLITS} 중 하나여야 합니다: {bad['video_id'].tolist()}")
    bad = df[df["performer"] == ""]
    if len(bad):
        problems.append(f"performer(출연자)가 비어 있습니다: {bad['video_id'].tolist()}")


    for person, g in df[df["performer"] != ""].groupby("performer"):
        splits = sorted(g["split"].unique().tolist())
        if len(splits) > 1:
            problems.append(f"출연자 '{person}' 가 여러 분할에 걸쳐 있습니다 {splits}: "
                            f"{g['video_id'].tolist()}")
    if problems:
        print("[오류] data/sources.csv 를 고쳐야 합니다.")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)


def kp_path(row):

    base = C.TEST_KP_DIR if row["split"] == "test" else C.TRAIN_KP_DIR
    return base / row["label"] / f"{row['video_id']}.npz"


def to_float(text, default=None):
    try:
        return float(text)
    except (TypeError, ValueError):
        return default
