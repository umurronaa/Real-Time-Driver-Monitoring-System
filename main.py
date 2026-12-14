"""Görüntü İşleme ile Sürücü Dikkat Durumu Analizi — canlı uygulama.

Kullanım:
  python main.py                         kamera ile canlı çalıştırma
  python main.py --record                ayrıca ham görüntüyü recordings/ altına kaydet
  python main.py --source video.mp4      kayıtlı bir videoyu işle
  python main.py --source recordings/20261203_101500/raw.mp4    kaydı aynı zamanlamayla tekrar işle
Tuşlar: q çıkış | c yeniden kalibrasyon | d detay görünümü | p ön işleme aç/kapa

Her kare için işlem hattı (Hafta 5-6, Slayt 158: işlem hattı tasarımı):
  kare -> aynalama -> ön işleme -> yüz/el landmark'ları -> öznitelikler -> (3 karede bir) YOLO
       -> karar mantığı -> çizim ve uyarı
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time

import cv2
import numpy as np

import features as F
from detection import LandmarkDetector, PhoneDetector, face_box
from logic import Config, DriverState, Features, DISTRACTED, DROWSY, NORMAL, PHONE
from preprocessing import Preprocessor

FRAME_SIZE = (640, 480)   # Hafta 12-13, Slayt 6: N = W × H; 640×480 gerçek zamanlı çalışma için yeterli
YOLO_EVERY = 3            # YOLO en ağır adım; telefon kullanımı saniyeler sürdüğü için 3 karede bir yeterli


class DriverMonitor:
    """Bir kareyi alır, tüm adımları çalıştırır, kararı ve çizim için ara sonuçları döndürür."""

    def __init__(self, cfg: Config | None = None, use_phone: bool = True):
        self.pre = Preprocessor()
        self.landmarks = LandmarkDetector(hands=use_phone)
        self.phone = PhoneDetector() if use_phone else None
        self.state = DriverState(cfg)
        self.preprocess_on = True
        self.frame_no = 0
        self.last_boxes, self.last_roi = [], None
        self.times_ms: dict[str, float] = {}

    def _timed(self, name: str, start: float):
        """Hafta 12-13, Slayt 7: işlem süresi time.perf_counter() ile ölçülür.
        Tek ölçüm yerine üstel ortalama tutulur (ilk çalıştırma ve sistem yükü sapmasını azaltır)."""
        ms = 1000 * (time.perf_counter() - start)
        prev = self.times_ms.get(name)
        self.times_ms[name] = ms if prev is None else 0.9 * prev + 0.1 * ms

    def process(self, frame: np.ndarray, t: float):
        h, w = frame.shape[:2]
        s = time.perf_counter()
        image, pre_info = self.pre(frame) if self.preprocess_on else (frame, {"gamma": 1.0, "clahe": False})
        self._timed("pre", s)

        s = time.perf_counter()
        face, hands = self.landmarks(image, t)
        self._timed("landmarks", s)

        f = Features()
        rect = None
        hand_info = []
        if face is not None:
            pose = F.head_pose(face, w, h)
            if pose is not None:
                f.face = True
                f.yaw, f.pitch, _ = pose
                f.ear, f.mar = F.mean_ear(face), F.mouth_aspect_ratio(face)
                g = F.gaze_ratio(face)
                f.gaze = 0.5 if g is None else g
                rect = face_box(face)
                hand_info = [F.hand_at_ear(hd, face) for hd in hands]
                f.hand_at_ear = any(info[0] for info in hand_info)

        if self.phone is not None and self.frame_no % YOLO_EVERY == 0:
            s = time.perf_counter()
            self.last_boxes, self.last_roi = self.phone(image, rect)
            self._timed("yolo", s)
            f.yolo_ran = True
            if self.last_boxes:
                best = max(self.last_boxes, key=lambda b: b[4])
                f.phone_seen = True
                f.phone_location = F.phone_location(best, rect)
        self.frame_no += 1

        res = self.state.update(f, t)
        view = dict(image=image, face=face if f.face else None, hands=hands, hand_info=hand_info,
                    rect=rect, boxes=self.last_boxes, roi=self.last_roi, pre=pre_info, features=f)
        return res, view

    def close(self):
        self.landmarks.close()


# ---------------------------------------------------------------------------
# Uyarı sesi
# ---------------------------------------------------------------------------
class Beeper:
    """Sesi döngüyü durdurmadan çalar. Windows: winsound; macOS: afplay; diğerleri: terminal zili."""
    MAC = {"critical": "/System/Library/Sounds/Sosumi.aiff", "warning": "/System/Library/Sounds/Funk.aiff",
           "info": "/System/Library/Sounds/Glass.aiff"}
    WIN = {"critical": "SystemHand", "warning": "SystemExclamation", "info": "SystemAsterisk"}

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.last: dict[str, float] = {}

    def __call__(self, kind: str, repeat_s: float):
        now = time.monotonic()
        if not self.enabled or now - self.last.get(kind, -1e9) < repeat_s:
            return
        self.last[kind] = now
        try:
            import winsound
            winsound.PlaySound(self.WIN[kind], winsound.SND_ALIAS | winsound.SND_ASYNC)
        except ImportError:
            if sys.platform == "darwin" and os.path.exists(self.MAC[kind]):
                subprocess.Popen(["afplay", self.MAC[kind]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                print("\a", end="", flush=True)

    def alert(self, res):
        if res.alert == DROWSY:
            self("critical", 1.0)
        elif res.alert in (PHONE, DISTRACTED):
            self("warning", 1.5)
        elif res.fatigue:
            self("info", 60.0)        # yorgunluk hatırlatması dakikada bir


# ---------------------------------------------------------------------------
# Çizim (Hafta 3 ve 6: cv2.circle, cv2.rectangle, cv2.putText, cv2.polylines)
# ---------------------------------------------------------------------------
ALERT_TEXT = {DROWSY: "UYANIN!", PHONE: "TELEFONU BIRAKIN!", DISTRACTED: "YOLA BAKIN!"}
# Ekrandaki durum adları (OpenCV'nin yazı tipi Türkçe karakter çizemediği için ASCII)
STATE_TEXT = {"ON_ROAD": "YOLDA", "LOOKING_AWAY": "BAKMIYOR", "ALERT": "UYARI", "AWAKE": "UYANIK",
              "EYES_CLOSED": "GOZ KAPALI", "SLEEP": "UYKU", "FATIGUE": "YORGUN", "NONE": "YOK",
              "HOLD": "ELDE", "CALL": "KONUSMA", "TEXT": "MESAJ"}
STATE_COLOR = {"ON_ROAD": (0, 200, 0), "AWAKE": (0, 200, 0), "NONE": (0, 200, 0),
               "ALERT": (0, 0, 255), "SLEEP": (0, 0, 255), "FATIGUE": (0, 200, 230)}


def write_lines(img, lines, x=10, y=25):
    """Satırları yarı saydam koyu zemin üzerine yazar (zemin: Hafta 5, görüntüyü sabitle çarpma)."""
    for text, color in lines:
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y1, y2, x2 = max(y - th - 4, 0), min(y + base + 2, img.shape[0]), min(x + tw + 4, img.shape[1])
        img[y1:y2, max(x - 4, 0):x2] = (img[y1:y2, max(x - 4, 0):x2] * 0.35).astype(np.uint8)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        y += 20


def draw(res, view, monitor: DriverMonitor, fps: float, detail: bool):
    img = view["image"].copy()
    h, w = img.shape[:2]
    v = res.values

    if detail:
        face = view["face"]
        if face is not None:
            for i in F.RIGHT_EYE + F.LEFT_EYE:
                cv2.circle(img, tuple(face[i].astype(int)), 2, (0, 255, 0), -1)
            for a, b in F.MOUTH_PAIRS:
                for i in (a, b):
                    cv2.circle(img, tuple(face[i].astype(int)), 2, (255, 200, 0), -1)
            for i in F.POSE_IDX:
                cv2.circle(img, tuple(face[i].astype(int)), 3, (0, 0, 255), -1)
            for side in F.FACE_SIDES:
                cv2.polylines(img, [face[side].astype(np.int32)], False, (255, 0, 255), 2)
        for k, hand in enumerate(view["hands"]):
            at_ear = k < len(view["hand_info"]) and view["hand_info"][k][0]
            for p in hand:
                cv2.circle(img, tuple(p.astype(int)), 2, (0, 255, 255) if at_ear else (255, 255, 0), -1)
        if view["roi"] is not None:
            cv2.rectangle(img, view["roi"][:2], view["roi"][2:], (255, 128, 0), 1)
        for x1, y1, x2, y2, conf in view["boxes"]:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            loc = F.phone_location((x1, y1, x2, y2), view["rect"])
            cv2.putText(img, f"telefon {conf:.2f} {loc}", (int(x1), max(15, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)

        ms = "  ".join(f"{k}:{t:.0f}" for k, t in monitor.times_ms.items())
        lines = [(f"FPS: {fps:.1f}   ms -> {ms}", (255, 255, 255)),
                 (f"Gamma: {view['pre']['gamma']:.2f}  CLAHE: {'acik' if view['pre']['clahe'] else 'kapali'}",
                  (200, 200, 200))]
        if v.get("dyaw") is not None:
            lines.append((f"Sapma yaw: {v['dyaw']:+.0f}  pitch: {v['dpitch']:+.0f}", (255, 255, 255)))
        if v.get("ear") is not None:
            perclos = "-" if v["perclos"] is None else f"%{100 * v['perclos']:.0f}"
            lines.append((f"EAR: {v['ear']:.2f}/{v['ear0']:.2f}  MAR: {v['mar']:.2f}  PERCLOS: {perclos}  "
                          f"Esneme: {v['yawns']}", (255, 255, 255)))
        write_lines(img, lines)

    # Sağ üst: modül durumları
    if res.stage == "running":
        panel = [("Dikkat", res.attention, res.direction), ("Uyku", res.drowsiness, ""),
                 ("Telefon", res.phone, "")]
        x0 = w - 230
        img[8:8 + 24 * len(panel) + 8, x0:w - 8] = (img[8:8 + 24 * len(panel) + 8, x0:w - 8] * 0.4).astype(np.uint8)
        for i, (name, state, extra) in enumerate(panel):
            y = 28 + 24 * i
            cv2.circle(img, (x0 + 12, y - 5), 6, STATE_COLOR.get(state, (0, 140, 255)), -1)
            label = STATE_TEXT.get(state, state) + (f" {extra}" if extra else "")
            cv2.putText(img, f"{name}: {label}", (x0 + 24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)

    # Alt bant: tek ana mesaj
    if res.stage == "countdown":
        text, color = f"Yola donun, kalibrasyon {int(np.ceil(res.remaining))} sn sonra", (0, 200, 255)
    elif res.stage == "calibrating":
        hint = "basinizi sabit tutun, " if res.values.get("retries") else ""
        text, color = f"KALIBRASYON: {hint}yola bakin ({res.remaining:.1f} sn)", (0, 200, 255)
    elif res.alert != NORMAL:
        text, color = ALERT_TEXT[res.alert], (0, 0, 255)
        if res.alert == DISTRACTED and res.direction:
            text += f" ({res.direction})"
        if res.alert == PHONE:
            text += f" ({'KONUSMA' if res.phone == 'CALL' else 'MESAJ' if res.phone == 'TEXT' else ''})"
    elif res.fatigue:
        text, color = "YORGUNLUK BELIRTISI: mola verin", (0, 200, 230)
    elif res.pending > 0:
        text, color = f"Dikkat ({res.pending:.1f} sn)", (0, 140, 255)
    elif res.phone == "HOLD":
        text, color = "Telefon elde (yola bakiyor)", (0, 140, 255)
    else:
        text, color = "NORMAL", (0, 170, 0)
    cv2.rectangle(img, (0, h - 40), (w, h), color, -1)
    cv2.putText(img, text, (10, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    if res.alert != NORMAL:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
    return img


# ---------------------------------------------------------------------------
# Kayıt (Hafta 12-13, Slayt 5: cv2.VideoWriter)
# ---------------------------------------------------------------------------
class Recorder:
    """Ham (işlenmemiş) kareleri ve zaman damgalarını kaydeder; kayıt sonradan aynı zamanlamayla
    tekrar işlenebilir (--source ile)."""

    def __init__(self, folder: str, size: tuple[int, int], fps: float = 30.0):
        os.makedirs(folder, exist_ok=True)
        self.folder = folder
        self.writer = cv2.VideoWriter(os.path.join(folder, "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.writer.isOpened():
            raise RuntimeError("Çıktı videosu oluşturulamadı.")
        self.times = open(os.path.join(folder, "times.csv"), "w", encoding="utf-8")
        self.times.write("frame,t\n")
        self.n = 0

    def write(self, frame, t):
        self.writer.write(frame)
        self.times.write(f"{self.n},{t:.4f}\n")
        self.n += 1

    def close(self):
        self.writer.release()
        self.times.close()


def load_times(video_path: str):
    path = os.path.join(os.path.dirname(os.path.abspath(video_path)), "times.csv")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return [float(r["t"]) for r in csv.DictReader(fh)]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Surucu dikkat durumu analizi")
    ap.add_argument("--source", default="0", help="kamera numarası ya da video dosyası")
    ap.add_argument("--record", action="store_true", help="ham görüntüyü recordings/ altına kaydet")
    ap.add_argument("--no-phone", action="store_true", help="telefon modülünü kapat (daha hızlı)")
    ap.add_argument("--no-sound", action="store_true")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    from_file = not isinstance(source, int)

    # Hafta 12-13, Slayt 1 ve 4: kameradan ya da video dosyasından kare okuma
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("Kamera ya da video açılamadı.")
    if not from_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 30.0
    times = load_times(source) if from_file else None

    monitor = DriverMonitor(use_phone=not args.no_phone)
    beeper = Beeper(enabled=not args.no_sound and not from_file)
    recorder = None
    detail, fps, prev, n, t0 = True, 0.0, time.perf_counter(), 0, time.monotonic()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Kare alınamadı ya da video bitti.")
                break
            if from_file:
                t = times[n] if times and n < len(times) else n / video_fps
            else:
                t = time.monotonic() - t0
                if args.record and recorder is None:
                    folder = os.path.join("recordings", time.strftime("%Y%m%d_%H%M%S"))
                    recorder = Recorder(folder, (frame.shape[1], frame.shape[0]))
                    print("Kayıt:", folder)
                if recorder:
                    recorder.write(frame, t)
            n += 1

            frame = cv2.flip(frame, 1)     # Hafta 3, Slayt 40: yatay aynalama (ayna görünümü)
            res, view = monitor.process(frame, t)
            beeper.alert(res)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now
            cv2.imshow("Surucu Dikkat Analizi", draw(res, view, monitor, fps, detail))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                monitor.state.recalibrate()
            if key == ord("d"):
                detail = not detail
            if key == ord("p"):
                monitor.preprocess_on = not monitor.preprocess_on
    finally:
        cap.release()
        if recorder:
            recorder.close()
        monitor.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
