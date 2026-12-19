
import json
from collections import OrderedDict

from . import config as C

BASE = dict(model="mlp", norm=False, upright=False, body=True, hands=False, vel=False, aug=[],
            dropout=0.0, weight_decay=0.0, epochs=30, lr=0.001, batch_size=16)

EXPERIMENTS = OrderedDict()


def add(name, parent, change, **diff):
    cfg = dict(EXPERIMENTS[parent]["cfg"]) if parent else dict(BASE)
    cfg.update(diff)
    EXPERIMENTS[name] = {"name": name, "parent": parent, "change": change, "cfg": cfg}



add("E0_baseline", None, "제공 베이스라인 MLP + 전신 33관절 원본 좌표")
add("E1_norm", "E0_baseline", "전신 정규화(위치·크기·방향) 추가", norm=True)
add("E2_mirror", "E0_baseline", "좌우 반전 증강 추가", aug=["mirror"])


add("E3_hands", "E2_mirror", "양손 42관절 추가 (계획서의 핵심 비교)", hands=True)
add("E4_vel", "E2_mirror", "전신 속도 특징 추가", vel=True)
add("E5_speed", "E2_mirror", "속도 변경 증강(0.8배, 1.25배) 추가", aug=["mirror", "slow", "fast"])
add("E6_dropout", "E2_mirror", "MLP 에 드롭아웃 0.3 추가", dropout=0.3)
add("E7_gru", "E2_mirror", "MLP 를 GRU 로 교체", model="gru", dropout=0.3)
add("E8_cnn", "E2_mirror", "MLP 를 시간축 1D-CNN 으로 교체", model="cnn", dropout=0.3)


add("E9_cnn_hands", "E8_cnn", "CNN 에 양손 42관절 추가", hands=True)
add("E10_cnn_vel", "E8_cnn", "CNN 에 전신 속도 특징 추가", vel=True)


add("E11_upright", "E10_cnn_vel", "영상별 카메라 기울기 보정 추가", upright=True)


add("E12_upright_hands", "E11_upright", "최종 설정에 양손 42관절 추가", hands=True)


add("X1_norm_mirror", "E2_mirror", "반전 증강 위에 전신 정규화 추가", norm=True)

DEFAULT_ORDER = list(EXPERIMENTS.keys())
DEFAULT_FINAL = {"exp": "E11_upright", "threshold": 0.5, "video_threshold": 0.5}


def read_final():
    if C.FINAL_CONFIG.exists():
        return json.loads(C.FINAL_CONFIG.read_text(encoding="utf-8"))
    return dict(DEFAULT_FINAL)


def resolve(name):
    if name == "baseline":
        return "baseline", dict(EXPERIMENTS["E0_baseline"]["cfg"])
    if name in ("final", "final_nohands", "final_hands"):
        final = read_final()
        cfg = dict(EXPERIMENTS[final["exp"]]["cfg"])
        if name == "final_nohands":
            cfg["hands"] = False      
        if name == "final_hands":
            cfg["hands"] = True
        return name, cfg
    if name in EXPERIMENTS:
        return name, dict(EXPERIMENTS[name]["cfg"])
    raise SystemExit(f"[오류] 모르는 실험 이름: {name}\n  가능한 이름: baseline, final, final_nohands, "
                     + ", ".join(EXPERIMENTS))


def hands_pair():
    final = read_final()
    return "final_nohands" if EXPERIMENTS[final["exp"]]["cfg"]["hands"] else "final_hands"


def describe(cfg):
    parts = ["body" if cfg["body"] else None, "hands" if cfg["hands"] else None,
             "vel" if cfg["vel"] else None]
    feats = "+".join(p for p in parts if p)
    aug = "+".join(cfg["aug"]) if cfg["aug"] else "none"
    extra = " | upright=on" if cfg.get("upright") else ""
    return f"{cfg['model']} | {feats} | norm={'on' if cfg['norm'] else 'off'} | aug={aug}{extra}"
