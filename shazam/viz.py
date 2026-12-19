
import cv2
import numpy as np

from . import config as C

CANVAS_W, CANVAS_H = 1280, 720
VIDEO_W = 760
PANEL_X = VIDEO_W
FONT = cv2.FONT_HERSHEY_SIMPLEX


BG, PANEL = (10, 10, 10), (24, 22, 20)
WHITE, GRAY, DIM = (240, 240, 240), (150, 150, 150), (90, 90, 90)
GREEN, RED = (35, 172, 10), (61, 60, 220)
LEFT_C, RIGHT_C = (224, 125, 37), (48, 114, 244)          # 왼손 파랑, 오른손 주황
CLASS_COLORS = {"neon": (240, 215, 60), "redred": (70, 130, 255), "bad": (255, 125, 170),
                "other": (160, 198, 38), C.UNKNOWN: (140, 140, 140)}


def text(img, s, org, scale=0.6, color=WHITE, thick=1):
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def fit_box(src_w, src_h, box_w, box_h):

    scale = min(box_w / src_w, box_h / src_h)
    w, h = max(1, int(src_w * scale)), max(1, int(src_h * scale))
    return w, h, (box_w - w) // 2, (box_h - h) // 2


def draw_skeleton(img, kp, t, x0, y0, w, h):

    def to_px(points):
        return [(int(x0 + p[0] * w), int(y0 + p[1] * h)) for p in points]

    if kp["pose_ok"][t]:
        pts = to_px(kp["pose_img"][t])
        for a, b in C.POSE_EDGES:
            cv2.line(img, pts[a], pts[b], WHITE, 2, cv2.LINE_AA)
        for j in range(11, C.N_POSE):
            cv2.circle(img, pts[j], 3, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, pts[0], 5, WHITE, -1, cv2.LINE_AA)
    for key, ok_key, color in (("lhand_img", "lhand_ok", LEFT_C), ("rhand_img", "rhand_ok", RIGHT_C)):
        if kp[ok_key][t]:
            pts = to_px(kp[key][t])
            for a, b in C.HAND_EDGES:
                cv2.line(img, pts[a], pts[b], color, 1, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, p, 2, color, -1, cv2.LINE_AA)


def draw_panel(canvas, state):
    x = PANEL_X + 28
    cv2.rectangle(canvas, (PANEL_X, 0), (CANVAS_W, CANVAS_H), PANEL, -1)
    text(canvas, "DANCE SHAZAM", (x, 44), 0.62, GRAY, 2)
    text(canvas, state.get("clip", ""), (x, 72), 0.5, DIM, 1)


    text(canvas, "PREDICTION (last 1 second)", (x, 122), 0.5, GRAY, 1)
    label = state["label"]
    if label is None:
        text(canvas, "ANALYZING...", (x, 176), 1.2, GRAY, 2)
    else:
        name = C.DISPLAY.get(label, label)
        text(canvas, name, (x, 180), 1.5, CLASS_COLORS[label], 3)
        text(canvas, f"confidence {state['conf']:.0%}", (x, 212), 0.6, WHITE, 1)


    bar_x, bar_w, y = x + 118, 300, 262
    for i, c in enumerate(C.CLASSES):
        p = float(state["probs"][i]) if state["probs"] is not None else 0.0
        yy = y + i * 46
        text(canvas, C.DISPLAY[c], (x, yy + 6), 0.5, WHITE, 1)
        cv2.rectangle(canvas, (bar_x, yy - 10), (bar_x + bar_w, yy + 10), (52, 50, 48), -1)
        cv2.rectangle(canvas, (bar_x, yy - 10), (bar_x + int(bar_w * p), yy + 10), CLASS_COLORS[c], -1)
        text(canvas, f"{p:.0%}", (bar_x + bar_w + 10, yy + 6), 0.5, WHITE, 1)
    tau_x = bar_x + int(bar_w * state["tau"])            # '모름' 기준선
    cv2.line(canvas, (tau_x, y - 22), (tau_x, y + 3 * 46 + 18), GRAY, 1, cv2.LINE_AA)
    text(canvas, f"unknown below {state['tau']:.0%}", (tau_x - 70, y + 3 * 46 + 38), 0.42, GRAY, 1)


    y2 = 500
    if state.get("true") is not None:
        text(canvas, "TRUE LABEL", (x, y2), 0.5, GRAY, 1)
        text(canvas, C.DISPLAY[state["true"]], (x, y2 + 36), 0.9, CLASS_COLORS[state["true"]], 2)
        if label is not None:
            if label == C.UNKNOWN:
                verdict, color = "UNKNOWN", (120, 120, 120)
            elif label == state["true"]:
                verdict, color = "CORRECT", GREEN
            else:
                verdict, color = "WRONG", RED
            cv2.rectangle(canvas, (x + 250, y2 + 8), (x + 250 + 190, y2 + 48), color, -1)
            text(canvas, verdict, (x + 266, y2 + 37), 0.8, WHITE, 2)


    y3 = 610
    text(canvas, "HAND TRACKING", (x, y3), 0.5, GRAY, 1)
    for i, (name, ok, color) in enumerate((("L", state["lhand"], LEFT_C), ("R", state["rhand"], RIGHT_C))):
        cx = x + 16 + i * 150
        cv2.circle(canvas, (cx, y3 + 30), 9, color if ok else (60, 60, 60), -1, cv2.LINE_AA)
        text(canvas, f"{name}: {'found' if ok else 'lost'}", (cx + 18, y3 + 36), 0.5, WHITE if ok else DIM, 1)
    if state.get("footer"):
        text(canvas, state["footer"], (x, CANVAS_H - 24), 0.45, DIM, 1)


def compose(frame, kp, t, state, draw_bones=True):

    canvas = np.full((CANVAS_H, CANVAS_W, 3), BG, dtype=np.uint8)
    src_w, src_h = int(kp["width"]), int(kp["height"])
    w, h, ox, oy = fit_box(src_w, src_h, VIDEO_W, CANVAS_H)
    if frame is not None:
        canvas[oy:oy + h, ox:ox + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
    if draw_bones or frame is None:
        draw_skeleton(canvas, kp, t, ox, oy, w, h)
    draw_panel(canvas, state)
    return canvas


def title_card(lines_big, lines_small):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), PANEL, dtype=np.uint8)
    y = 230
    for s in lines_big:
        text(canvas, s, (90, y), 1.6, WHITE, 3)
        y += 70
    y += 20
    for s, color in lines_small:
        text(canvas, s, (92, y), 0.8, color, 2)
        y += 48
    return canvas


def clip_card(clip, true_label, tag, conf, n_ok, n_all):

    canvas = np.full((CANVAS_H, CANVAS_W, 3), PANEL, dtype=np.uint8)
    text(canvas, clip, (90, 170), 0.8, GRAY, 2)
    text(canvas, "VIDEO TAG (average of all windows)", (90, 250), 0.7, GRAY, 1)
    text(canvas, C.DISPLAY.get(tag, tag), (90, 330), 2.0, CLASS_COLORS[tag], 4)
    text(canvas, f"confidence {conf:.0%}", (92, 376), 0.8, WHITE, 2)
    text(canvas, f"TRUE LABEL: {C.DISPLAY[true_label]}", (90, 460), 0.9, CLASS_COLORS[true_label], 2)
    if tag == C.UNKNOWN:
        verdict, color = "UNKNOWN", (120, 120, 120)
    elif tag == true_label:
        verdict, color = "CORRECT", GREEN
    else:
        verdict, color = "WRONG", RED
    cv2.rectangle(canvas, (90, 500), (330, 560), color, -1)
    text(canvas, verdict, (112, 543), 1.1, WHITE, 3)
    text(canvas, f"1-second windows correct: {n_ok}/{n_all}", (90, 620), 0.7, GRAY, 1)
    return canvas


def decide(probs, tau):

    i = int(np.argmax(probs))
    conf = float(probs[i])
    return (C.UNKNOWN if conf < tau else C.CLASSES[i]), conf


def make_state(clip, probs, tau, true_label, kp, t, footer=""):
    label, conf = (None, 0.0) if probs is None else decide(probs, tau)
    return {"clip": clip, "probs": probs, "label": label, "conf": conf, "tau": tau,
            "true": true_label, "lhand": bool(kp["lhand_ok"][t]), "rhand": bool(kp["rhand_ok"][t]),
            "footer": footer}
