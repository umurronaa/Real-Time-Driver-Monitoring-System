"""Kamera ve model gerektirmeyen testler: sentetik veriyle ön işleme, öznitelik ve karar mantığının
doğrulanması.  Çalıştırma:  python tests/test_all.py
"""
import json
import math
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import features as F
import evaluation as E
from logic import Config, DriverState, Features, Gate, Vote, NORMAL, DISTRACTED, DROWSY, PHONE
from preprocessing import Preprocessor, gamma_table, gamma_for_mean, mean_and_std


# ---------------------------------------------------------------------------
# Ön işleme
# ---------------------------------------------------------------------------
def test_gamma_table():
    assert np.array_equal(gamma_table(1.0), np.arange(256, dtype=np.uint8))
    assert gamma_table(0.5)[64] > 64 and gamma_table(2.0)[64] < 64      # γ<1 aydınlatır, γ>1 karartır


def test_gamma_moves_mean_to_target():
    rng = np.random.default_rng(0)
    for mean in (30, 220):
        img = np.clip(rng.normal(mean, 10, (240, 320)), 0, 255).astype(np.uint8)
        out = cv2.LUT(img, gamma_table(gamma_for_mean(img.mean())))
        assert abs(out.mean() - 128) < abs(img.mean() - 128)          # ortalama hedefe yaklaşmalı
    assert gamma_for_mean(128) == 1.0                                      # ışık yeterli: dokunma


def test_conditional_clahe():
    rng = np.random.default_rng(1)
    flat = np.clip(rng.normal(128, 8, (240, 320, 3)), 0, 255).astype(np.uint8)       # düşük kontrast
    wide = np.clip(rng.normal(128, 70, (240, 320, 3)), 0, 255).astype(np.uint8)      # yüksek kontrast
    p = Preprocessor()
    _, info = p(flat)
    assert info["clahe"]
    p = Preprocessor()
    _, info = p(wide)
    assert not info["clahe"]


# ---------------------------------------------------------------------------
# Öznitelikler
# ---------------------------------------------------------------------------
def project(yaw, pitch, w=640, h=480, tz=600.0):
    y, p = math.radians(yaw), math.radians(pitch)
    Ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    pts = (Ry @ Rx @ F.MODEL_POINTS.T).T + np.array([0, 0, tz])
    f = float(w)
    img = np.stack([f * pts[:, 0] / pts[:, 2] + w / 2, f * pts[:, 1] / pts[:, 2] + h / 2], 1)
    lm = np.zeros((478, 2))
    lm[F.POSE_IDX] = img
    return lm


def test_head_pose_recovery():
    for yaw in (-40, -20, 0, 15, 35):
        for pitch in (-20, 0, 12, 30):
            r = F.head_pose(project(yaw, pitch), 640, 480)
            assert r is not None
            assert abs(r[0] - yaw) < 1.5 and abs(r[1] - pitch) < 1.5, (yaw, pitch, r)


def test_pitch_positive_is_down():
    """Baş öne eğilince çene kameradan uzaklaşır (z artar); bu dönüş pozitif pitch vermeli."""
    p = math.radians(20)
    chin = F.MODEL_POINTS[1]
    chin_z = math.sin(p) * chin[1] + math.cos(p) * chin[2]
    assert chin_z > chin[2]
    assert F.head_pose(project(0, 20), 640, 480)[1] > 0


def eye(lm, idx, open_h, x0=0.0):
    lm[idx[0]] = (x0, 0); lm[idx[3]] = (x0 + 30, 0)
    lm[idx[1]] = (x0 + 10, -open_h); lm[idx[2]] = (x0 + 20, -open_h)
    lm[idx[5]] = (x0 + 10, open_h); lm[idx[4]] = (x0 + 20, open_h)


def test_ear_and_mar():
    lm = np.zeros((478, 2))
    eye(lm, F.RIGHT_EYE, 5); eye(lm, F.LEFT_EYE, 5, 60)
    assert abs(F.mean_ear(lm) - 10 / 30) < 1e-6
    eye(lm, F.RIGHT_EYE, 1); eye(lm, F.LEFT_EYE, 1, 60)
    assert F.mean_ear(lm) < 0.1
    lm[78], lm[308] = (0, 0), (40, 0)
    for a, b in F.MOUTH_PAIRS:
        lm[a], lm[b] = (20, -10), (20, 10)
    assert abs(F.mouth_aspect_ratio(lm) - 0.5) < 1e-6


def synthetic_face():
    gx, gy = np.meshgrid(np.linspace(270, 370, 20), np.linspace(120, 240, 24))
    face = np.column_stack([gx.ravel(), gy.ravel()])[:478].astype(np.float32)
    ys = np.linspace(135, 225, 5)
    face[F.FACE_SIDES[0]] = np.column_stack([np.full(5, 270.0), ys])
    face[F.FACE_SIDES[1]] = np.column_stack([np.full(5, 370.0), ys])
    return face


def blob(cx, cy, size=40):
    a = np.linspace(0, 2 * np.pi, 21, endpoint=False)
    return np.column_stack([cx + size / 2 * np.cos(a), cy + size / 2 * np.sin(a)]).astype(np.float32)


def test_hand_at_ear():
    face = synthetic_face()
    assert F.hand_at_ear(blob(255, 175), face)[0]          # sol kulak
    assert F.hand_at_ear(blob(390, 228), face)[0]          # telefonu alttan tutan el
    assert not F.hand_at_ear(blob(320, 255), face)[0]      # çeneye dayalı
    assert not F.hand_at_ear(blob(320, 210), face)[0]      # ağız önünde
    assert not F.hand_at_ear(blob(250, 420), face)[0]      # direksiyonda


def test_phone_location():
    rect = (270, 120, 100, 120)
    assert F.phone_location((370, 140, 402, 240), rect) == "EAR"       # dar kutu, yüz yanında
    assert F.phone_location((375, 135, 435, 215), rect) == "OTHER"     # geniş kutu: arkası dönük
    assert F.phone_location((290, 300, 350, 380), rect) == "BELOW"


# ---------------------------------------------------------------------------
# Karar mantığı
# ---------------------------------------------------------------------------
def test_gate_ignores_blink_and_holds():
    g = Gate(1.0, 0.3)
    states = [g.update(1.0 <= i / 30 < 1.3 or 4.0 <= i / 30 < 6.0, i / 30) for i in range(300)]
    assert not any(states[:90]), "kisa goz kirpma uyari vermemeli"
    assert states[int(5.5 * 30)] and not states[int(7.0 * 30)]


def test_vote():
    v = Vote(1.0, 0.5, 0.2)
    for i in range(30):
        v.update(i / 30, i % 3 != 0)        # %67 kanıt
    assert v.active


def base(**k):
    d = dict(face=True, ear=0.30, mar=0.30, yaw=0.0, pitch=0.0, gaze=0.5, hand_at_ear=False)
    d.update(k)
    return Features(**d)


def run(state, segments, fps=30, t0=0.0):
    out, t = [], t0
    for dur, make in segments:
        for i in range(int(round(dur * fps))):
            f = make(i) if callable(make) else make
            out.append((t, state.update(f, t)))
            t += 1 / fps
    return out, t


def calibrated():
    s = DriverState(Config())
    r, t = run(s, [(7, base())])
    assert r[-1][1].stage == "running"
    return s, t


def test_calibration_retries_when_head_moves():
    s = DriverState(Config())
    moving = lambda i: base(yaw=15 * math.sin(i / 5))
    r, t = run(s, [(3, base()), (4, moving)])
    assert r[-1][1].stage == "calibrating" and s.calib_retries >= 1
    r, _ = run(s, [(7, base())], t0=t)      # baş sabitlenince kalibrasyon tamamlanmalı
    assert r[-1][1].stage == "running"


def test_blink_no_alarm_look_away_alarm():
    s, t = calibrated()
    blink = lambda i: base(ear=0.08) if i % 90 < 6 else base()
    r, t = run(s, [(6, blink)], t0=t)
    assert all(x.alert == NORMAL for _, x in r)
    assert any(x.raw == DROWSY for _, x in r), "ham karar kirpmada uyari uretmeli (sure esiginin etkisi)"
    r, t = run(s, [(1.5, base(yaw=40)), (2, base())], t0=t)       # ayna bakışı
    assert all(x.alert == NORMAL for _, x in r)
    r, t = run(s, [(3, base(yaw=40))], t0=t)
    assert r[-1][1].alert == DISTRACTED and r[30][1].alert == NORMAL


def test_eyes_only_glance():
    s, t = calibrated()
    r, _ = run(s, [(3, base(gaze=0.75))], t0=t)
    assert r[-1][1].alert == DISTRACTED and r[-1][1].direction == "GOZLE YANA"


def test_sleep_and_sleep_lock():
    s, t = calibrated()
    r, t = run(s, [(1.5, base(ear=0.05))], t0=t)
    assert r[-1][1].alert == DROWSY
    # baş öne düştü: göz ölçülemiyor ama uyarı susmamalı
    r, t = run(s, [(3, base(ear=0.05, pitch=30))], t0=t)
    assert all(x.alert == DROWSY for _, x in r)
    r, t = run(s, [(1, base())], t0=t)
    assert r[-1][1].alert == NORMAL


def test_closed_eyes_ignored_when_head_turned():
    s, t = calibrated()
    r, _ = run(s, [(1.5, base(ear=0.05, yaw=40))], t0=t)
    assert all(x.alert != DROWSY for _, x in r)


def test_yawns_fatigue():
    s, t = calibrated()
    yawn = base(mar=0.9)
    r, t = run(s, [(2, yawn), (5, base())], t0=t)
    assert not r[-1][1].fatigue, "tek esneme yorgunluk sayilmamali"
    r, t = run(s, [(2, yawn), (2, base())], t0=t)
    assert r[-1][1].fatigue and r[-1][1].alert == NORMAL           # bilgi düzeyi, uyarı değil
    r, t = run(s, [(200, base())], t0=t, fps=5)                    # 5 dakika boyunca ekranda kalır
    assert r[-1][1].fatigue, "yorgunluk tespit edilince 5 dk gosterilmeli"
    r, t = run(s, [(200, base())], t0=t, fps=5)                    # belirti bittikten 5 dk sonra kalkar
    assert not r[-1][1].fatigue
    r, t = run(s, [(2, yawn), (2, base()), (2, yawn), (2, base())], t0=t)
    assert r[-1][1].fatigue
    s.recalibrate()                                                # 'c' tuşu sıfırlar
    r, t = run(s, [(7, base())], t0=t)
    assert not r[-1][1].fatigue
    s2, t2 = calibrated()
    r, _ = run(s2, [(2, yawn), (65, base()), (2, yawn), (2, base())], t0=t2)
    assert not r[-1][1].fatigue, "1 dakikadan uzun aralikli iki esneme yorgunluk sayilmamali"


def test_blink_not_shown_as_eyes_closed():
    """Kırpma (0.2 sn) ekranda GOZ KAPALI gösterilmez; 0.7 sn kapanma gösterilir."""
    s, t = calibrated()
    r, t = run(s, [(0.2, base(ear=0.08)), (1, base())], t0=t)
    assert all(x.drowsiness != "EYES_CLOSED" for _, x in r)
    r, t = run(s, [(0.7, base(ear=0.08))], t0=t)
    assert r[-1][1].drowsiness == "EYES_CLOSED" and r[-1][1].alert == NORMAL


def test_eyes_closed_during_yawn_not_sleep():
    """Esnerken gözler kısılır/kapanır: uyku sayılmaz, esneme yine sayılır."""
    s, t = calibrated()
    r, t = run(s, [(2.5, base(mar=0.9, ear=0.08)), (0.3, base(ear=0.08)), (1, base())], t0=t)
    assert all(x.alert != DROWSY for _, x in r), "esneme sirasinda goz kapanmasi uyku sayilmamali"
    assert r[-1][1].values["yawns"] == 1
    r, t = run(s, [(2, base(ear=0.08))], t0=t)                     # esneme yokken kapanma: uyku
    assert r[-1][1].alert == DROWSY


def test_phone_call_text_hold():
    s, t = calibrated()
    r, t = run(s, [(3, base(hand_at_ear=True))], t0=t)
    assert r[-1][1].alert == PHONE and r[-1][1].phone == "CALL"
    r, t = run(s, [(2, base())], t0=t)
    seen = lambda pitch: (lambda i: base(pitch=pitch, yolo_ran=i % 3 == 0, phone_seen=i % 3 == 0,
                                         phone_location="BELOW"))
    r, t = run(s, [(4, seen(2.0))], t0=t)                           # elde, yola bakıyor
    assert all(x.alert == NORMAL for _, x in r) and r[-1][1].phone == "HOLD"
    r, t = run(s, [(2.5, seen(12.0))], t0=t)                        # ekrana bakıyor
    assert r[-1][1].alert == PHONE and r[-1][1].phone == "TEXT"


def test_yolo_ear_evidence_not_diluted():
    """YOLO 3 karede bir 'kulakta' der, el modeli hiç demez: konuşma yine yakalanmalı."""
    s, t = calibrated()
    f = lambda i: base(yolo_ran=i % 3 == 0, phone_seen=i % 3 == 0, phone_location="EAR")
    r, _ = run(s, [(3, f)], t0=t)
    assert r[-1][1].alert == PHONE and r[-1][1].phone == "CALL"


def test_face_lost_is_distraction_not_phone():
    s, t = calibrated()
    r, _ = run(s, [(3, Features(face=False))], t0=t)
    assert r[-1][1].alert == DISTRACTED and r[-1][1].phone == "NONE"


def test_priority_sleep_over_phone():
    s, t = calibrated()
    r, _ = run(s, [(3, base(ear=0.05, hand_at_ear=True))], t0=t)
    assert r[-1][1].alert == DROWSY and PHONE in r[-1][1].alerts


# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------
def test_evaluation_on_synthetic_session():
    tmp = tempfile.mkdtemp()
    try:
        folder = os.path.join(tmp, "S_normal_front")
        os.makedirs(folder)
        scenario = [s for s in E.SCENARIO if not s.get("phone")]
        segs, t = [], 0.0
        for s in scenario:
            segs.append(dict(s, start=t, end=t + s["dur"]))
            t += s["dur"]
        json.dump(segs, open(os.path.join(folder, "scenario.json"), "w"))
        json.dump({"person": "S", "light": "normal", "angle": "front", "glasses": False, "phone": False},
                  open(os.path.join(folder, "meta.json"), "w"))
        state, rows, fps = DriverState(Config()), [], 15
        for k in range(int(t * fps)):
            tt = k / fps
            seg = next(s for s in segs if s["start"] <= tt < s["end"])
            r = tt - seg["start"]
            f = base()
            if r > 0.7:                                        # katılımcının tepki süresi
                if seg["name"] == "look_left": f = base(yaw=40)
                if seg["name"] == "mirror" and r < 1.5: f = base(yaw=-40)
                if seg["name"] == "look_down": f = base(pitch=25)
                if seg["name"] == "eyes_closed": f = base(ear=0.05)
            res = state.update(f, tt)
            truth, start = E.truth_at(segs, tt)
            rows.append([f"{tt:.4f}", truth, int(tt - start < E.FRAME_TOL_S), int(res.stage != "running"),
                         res.raw, res.alert, "|".join(E.ALERT_NAMES[a] for a in res.alerts), int(res.fatigue)])
        with open(os.path.join(folder, "log.csv"), "w", newline="") as fh:
            import csv
            w = csv.writer(fh)
            w.writerow(["t", "truth", "transition", "calibrating", "raw", "alert", "alerts", "fatigue"])
            w.writerows(rows)
        m = E.event_metrics(folder)
        assert all(d["correct"] for d in m["detections"]), m["detections"]
        assert not m["false_alarms"], m["false_alarms"]
        E.report([folder], out=os.path.join(tmp, "results"))
        assert os.path.exists(os.path.join(tmp, "results", "confusion_alert.png"))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try:
                fn()
                print("OK  ", name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL", name, "->", repr(e))
    print(f"\n{'Tum testler gecti' if not failed else f'{failed} test basarisiz'}")
    sys.exit(1 if failed else 0)
