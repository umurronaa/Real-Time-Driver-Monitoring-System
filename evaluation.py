"""Test ve doğruluk ölçümü.

  python evaluation.py record --person K1 --light normal --angle front     yönlendirmeli test kaydı
  python evaluation.py process tests_data/*                               kayıtları sistemden geçir
  python evaluation.py report tests_data/* --out results                  ölçütleri hesapla, rapor üret
  python evaluation.py sweep tests_data/* --out results                   süre eşiği deneyi

Yaklaşım:
  1) Yönlendirmeli kayıt: ekranda talimatlar çıkar ("SOLA bakin", "Gozlerinizi kapatin"...), her talimat
     değişiminde ses çalar. Talimat zamanları kaydedildiği için her karenin GERÇEK etiketi bilinir;
     videoyu elle etiketlemeye gerek kalmaz.
  2) İşleme: ham video canlı sistemle aynı kodla (main.DriverMonitor) işlenir, ~15 FPS'e seyreltilerek.
  3) İki tür ölçüm:
     - Olay bazlı: beklenen her olayda uyarı verildi mi, doğru türde mi, ne kadar gecikmeyle?
       Beklenmeyen yerde başlayan uyarılar yanlış alarm sayılır (dakika başına).
     - Kare bazlı: karışıklık matrisi, precision, recall, F1 (Hafta 9'un ölçütleri). Hem ham (süre eşiği
       uygulanmamış) hem doğrulanmış karar için hesaplanır; aradaki fark süre eşiklerinin etkisini gösterir.
Kayıtlar yüz görüntüsü içerir: tests_data/ klasörü paylaşılmamalıdır.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import time

import cv2
import numpy as np

from logic import Config, LABELS, NORMAL, DISTRACTED, DROWSY, PHONE

DATA_DIR = "tests_data"
ALERT_NAMES = {DISTRACTED: "DISTRACTED", DROWSY: "DROWSY", PHONE: "PHONE"}

# beklenen: bu bölümde verilmesi gereken uyarı (NORMAL: uyarı VERİLMEMELİ)
SCENARIO = [
    {"name": "calibration",  "text": "Yola (kameraya) bakin, basinizi sabit tutun", "dur": 9, "expect": NORMAL},
    {"name": "normal_1",     "text": "Normal surus: yola bakin, dogal goz kirpin", "dur": 20, "expect": NORMAL},
    {"name": "mirror",       "text": "Kisa bakis: SAG aynaya bakip hemen donun", "dur": 2, "expect": NORMAL},
    {"name": "normal_2",     "text": "Yola bakin", "dur": 5, "expect": NORMAL},
    {"name": "look_left",    "text": "SOLA bakin (pencereden disari), sesle donun", "dur": 5, "expect": DISTRACTED},
    {"name": "normal_3",     "text": "Yola bakin", "dur": 5, "expect": NORMAL},
    {"name": "look_down",    "text": "ASAGI bakin (kucaginiza), sesle donun", "dur": 5, "expect": DISTRACTED},
    {"name": "normal_4",     "text": "Yola bakin", "dur": 5, "expect": NORMAL},
    {"name": "eyes_closed",  "text": "Gozlerinizi KAPATIN, sesle acin", "dur": 3, "expect": DROWSY},
    {"name": "normal_5",     "text": "Yola bakin", "dur": 5, "expect": NORMAL},
    {"name": "talking",      "text": "Yola bakarak sesli konusun (1'den 20'ye sayin)", "dur": 6, "expect": NORMAL},
    {"name": "normal_6",     "text": "Yola bakin", "dur": 5, "expect": NORMAL},
    {"name": "phone_call",   "text": "Telefonu KULAGINIZA goturup konusun", "dur": 6, "expect": PHONE, "phone": True},
    {"name": "normal_7",     "text": "Telefonu birakin, yola bakin", "dur": 5, "expect": NORMAL, "phone": True},
    {"name": "phone_text",   "text": "Telefonu elinize alip EKRANINA bakin", "dur": 5, "expect": PHONE, "phone": True},
    {"name": "normal_8",     "text": "Yola bakin", "dur": 5, "expect": NORMAL, "phone": True},
    {"name": "phone_hold",   "text": "Telefon elinizde dursun ama YOLA bakin", "dur": 5, "expect": NORMAL, "phone": True},
    {"name": "scratch_ear",  "text": "Kulaginizi KISACA kasiyin, yola bakin", "dur": 3, "expect": NORMAL},
    {"name": "normal_end",   "text": "Yola bakin", "dur": 8, "expect": NORMAL},
]
TOLERANCE_S = 1.5        # olay bazlı: bölüm bittikten sonra bu süre içinde başlayan uyarı o bölüme sayılır
FRAME_TOL_S = 2.5        # kare bazlı: talimat değişiminden sonraki bu süre değerlendirme dışı (tepki + süre eşiği)
TARGET_FPS = 15.0


# ---------------------------------------------------------------------------
# 1) Yönlendirmeli kayıt
# ---------------------------------------------------------------------------
def _centered(img, text, y, scale, color, thick=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x = max((img.shape[1] - tw) // 2, 5)
    cv2.rectangle(img, (x - 8, y - th - 8), (x + tw + 8, y + 8), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def record(person, light, angle, glasses=False, with_phone=True):
    from main import Beeper, Recorder, FRAME_SIZE
    scenario = [s for s in SCENARIO if with_phone or not s.get("phone")]
    name = f"{person}_{light}_{angle}" + ("_glasses" if glasses else "") + time.strftime("_%Y%m%d_%H%M%S")
    folder = os.path.join(DATA_DIR, name)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Kamera açılamadı.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_SIZE[1])
    beep = Beeper()
    recorder, segments = None, []
    try:
        t0 = time.monotonic()
        while (left := 5.0 - (time.monotonic() - t0)) > 0:          # 5 sn hazırlık
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Kare alınamadı.")
            view = cv2.flip(frame, 1)
            _centered(view, f"Kayit {int(np.ceil(left))} sn sonra basliyor", 60, 0.9, (0, 255, 255))
            _centered(view, "Ilk talimat: " + scenario[0]["text"], 110, 0.5, (255, 255, 255), 1)
            cv2.imshow("Test kaydi", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt("Kayıt iptal edildi.")

        t_start, seg_start = time.monotonic(), 0.0
        for i, seg in enumerate(scenario):
            beep("info", 0.0)                                       # talimat değişti
            seg_end = seg_start + seg["dur"]
            while True:
                ret, frame = cap.read()
                if not ret:
                    raise RuntimeError("Kare alınamadı.")
                t = time.monotonic() - t_start
                if t >= seg_end:
                    break
                if recorder is None:
                    recorder = Recorder(folder, (frame.shape[1], frame.shape[0]))
                recorder.write(frame, t)
                view = cv2.flip(frame, 1)
                h, w = view.shape[:2]
                _centered(view, seg["text"], 60, 0.65, (0, 165, 255) if seg["expect"] else (255, 255, 255))
                _centered(view, f"{seg_end - t:.1f} sn", 110, 0.9, (0, 255, 255))
                if i + 1 < len(scenario):
                    _centered(view, "Sonraki: " + scenario[i + 1]["text"], h - 50, 0.5, (200, 200, 200), 1)
                progress = (i + (t - seg_start) / seg["dur"]) / len(scenario)
                cv2.rectangle(view, (0, h - 12), (int(w * progress), h), (0, 200, 0), -1)
                cv2.imshow("Test kaydi", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt("Kayıt yarıda kesildi.")
            segments.append(dict(seg, start=seg_start, end=seg_end))
            seg_start = seg_end
        beep("info", 0.0)
    finally:
        cap.release()
        if recorder:
            recorder.close()
        cv2.destroyAllWindows()

    with open(os.path.join(folder, "scenario.json"), "w", encoding="utf-8") as fh:
        json.dump(segments, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"person": person, "light": light, "angle": angle, "glasses": glasses,
                   "phone": with_phone}, fh, indent=1)
    print("Kaydedildi:", folder)
    return folder


# ---------------------------------------------------------------------------
# 2) Çevrimdışı işleme
# ---------------------------------------------------------------------------
def truth_at(segments, t):
    for s in segments:
        if s["start"] <= t < s["end"]:
            return s["expect"], s["start"]
    return NORMAL, segments[-1]["start"]


def process(folder, cfg: Config | None = None, log_name="log.csv"):
    from main import DriverMonitor, load_times
    video = os.path.join(folder, "raw.mp4")
    segments = json.load(open(os.path.join(folder, "scenario.json"), encoding="utf-8"))
    times = load_times(video)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError("Video açılamadı.")
    monitor = DriverMonitor(cfg)
    rows, n, last_t, start = [], 0, -1e9, time.perf_counter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t = times[n] if times and n < len(times) else n / 30.0
            n += 1
            if t - last_t < 1.0 / TARGET_FPS - 1e-3:          # canlı sistemin hızına seyrelt
                continue
            last_t = t
            res, _ = monitor.process(cv2.flip(frame, 1), t)
            truth, seg_start = truth_at(segments, t)
            rows.append([f"{t:.4f}", truth, int(t - seg_start < FRAME_TOL_S), int(res.stage != "running"),
                         res.raw, res.alert, "|".join(ALERT_NAMES[a] for a in res.alerts), int(res.fatigue)])
    finally:
        cap.release()
        monitor.close()
    with open(os.path.join(folder, log_name), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "truth", "transition", "calibrating", "raw", "alert", "alerts", "fatigue"])
        w.writerows(rows)
    print(f"{os.path.basename(folder)}: işlendi ({time.perf_counter() - start:.0f} sn)")


# ---------------------------------------------------------------------------
# 3) Ölçütler
# ---------------------------------------------------------------------------
def load_log(folder, log_name="log.csv"):
    with open(os.path.join(folder, log_name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def alert_events(log):
    """Log'dan her uyarı türü için (başlangıç, bitiş) aralıkları."""
    events, open_ = [], {}
    for r in log:
        t = float(r["t"])
        active = set(filter(None, r["alerts"].split("|")))
        for name in active - open_.keys():
            open_[name] = t
        for name in list(open_.keys() - active):
            events.append({"alert": name, "start": open_.pop(name), "end": t})
    for name, start in open_.items():
        events.append({"alert": name, "start": start, "end": float(log[-1]["t"])})
    return sorted(events, key=lambda e: e["start"])


def event_metrics(folder, log_name="log.csv"):
    segments = json.load(open(os.path.join(folder, "scenario.json"), encoding="utf-8"))
    log = load_log(folder, log_name)
    events = alert_events(log)
    calib_end = next((float(r["t"]) for r in log if r["calibrating"] == "0"), None)
    positives = [s for s in segments if s["expect"] != NORMAL]
    windows = [(s["start"], s["end"] + TOLERANCE_S) for s in positives]

    detections = []
    for s, (w0, w1) in zip(positives, windows):
        inside = [e for e in events if w0 <= e["start"] <= w1]
        correct = [e for e in inside if e["alert"] == ALERT_NAMES[s["expect"]]]
        detections.append({"segment": s["name"], "expect": ALERT_NAMES[s["expect"]],
                           "any": bool(inside), "correct": bool(correct),
                           "given": ",".join(sorted({e["alert"] for e in inside})) or "-",
                           "latency": (min(e["start"] for e in correct) - s["start"]) if correct else None})
    false_alarms = []
    for e in events:
        if calib_end is None or e["start"] < calib_end or any(w0 <= e["start"] <= w1 for w0, w1 in windows):
            continue
        seg = next((s["name"] for s in segments if s["start"] <= e["start"] < s["end"]), "?")
        false_alarms.append(dict(e, segment=seg))
    negative_min = ((segments[-1]["end"] - (calib_end or 0)) - sum(w1 - w0 for w0, w1 in windows)) / 60
    return {"detections": detections, "false_alarms": false_alarms, "negative_min": max(negative_min, 1e-6),
            "events": events, "segments": segments, "calib_end": calib_end}


def confusion(truth, pred, k=4):
    m = np.zeros((k, k), int)
    for a, b in zip(truth, pred):
        m[a, b] += 1
    return m


def precision_recall_f1(m):
    """Her sınıf için: precision = TP / (TP + FP),  recall = TP / (TP + FN),  F1 = 2PR / (P + R)"""
    rows = []
    for i, name in enumerate(LABELS):
        tp, fp, fn = m[i, i], m[:, i].sum() - m[i, i], m[i].sum() - m[i, i]
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * p * r / (p + r) if (tp + fp) and (tp + fn) and p + r else float("nan")
        rows.append((name, int(m[i].sum()), p, r, f1))
    return rows


def plot_confusion(m, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{m[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(4), [l.split()[0] for l in LABELS], rotation=30)
    ax.set_yticks(range(4), [l.split()[0] for l in LABELS])
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report(folders, out="results", log_name="log.csv"):
    os.makedirs(out, exist_ok=True)
    metas = {f: json.load(open(os.path.join(f, "meta.json"), encoding="utf-8")) for f in folders}
    md = [f"# Test sonuclari\n\nKayit sayisi: {len(folders)}\n"]

    # --- Olay bazlı ---
    em = {f: event_metrics(f, log_name) for f in folders}
    md.append("## Olay bazli\n\n| Uyari | n | Tespit | Dogru tur | Ort. gecikme (sn) |\n|---|---|---|---|---|")
    all_det = [d for f in folders for d in em[f]["detections"]]
    for kind in sorted({d["expect"] for d in all_det}) + ["TOPLAM"]:
        ds = [d for d in all_det if kind == "TOPLAM" or d["expect"] == kind]
        lat = [d["latency"] for d in ds if d["latency"] is not None]
        md.append(f"| {kind} | {len(ds)} | {np.mean([d['any'] for d in ds]):.0%} | "
                  f"{np.mean([d['correct'] for d in ds]):.0%} | {np.mean(lat) if lat else float('nan'):.1f} |")
    fa = sum(len(em[f]["false_alarms"]) for f in folders)
    neg = sum(em[f]["negative_min"] for f in folders)
    correct = sum(d["correct"] for d in all_det)
    md.append(f"\nYanlis alarm: {fa} ({fa / neg:.2f} / dk, {neg:.1f} dk uyarisiz sure). "
              f"Kesinlik (olay): {correct / max(correct + fa, 1):.0%}\n")
    for f in folders:
        for e in em[f]["false_alarms"]:
            md.append(f"- Yanlis alarm: {os.path.basename(f)} / {e['segment']}: {e['alert']} "
                      f"({e['start']:.1f}-{e['end']:.1f} sn)")

    # --- Kare bazlı ---
    logs = {f: [r for r in load_log(f, log_name) if r["calibrating"] == "0" and r["transition"] == "0"]
            for f in folders}
    truth = [int(r["truth"]) for f in folders for r in logs[f]]
    for col, title in [("raw", "Ham karar (sure esigi yok)"), ("alert", "Dogrulanmis karar (sure esigi + histerezis)")]:
        pred = [int(r[col]) for f in folders for r in logs[f]]
        m = confusion(truth, pred)
        md.append(f"\n## Kare bazli: {title}\n\nDogruluk: **{np.trace(m) / max(m.sum(), 1):.1%}** "
                  f"({m.sum()} kare)\n\n| Sinif | Kare | Precision | Recall | F1 |\n|---|---|---|---|---|")
        for name, n, p, r, f1 in precision_recall_f1(m):
            md.append(f"| {name} | {n} | {p:.2f} | {r:.2f} | {f1:.2f} |")
        plot_confusion(m, title, os.path.join(out, f"confusion_{col}.png"))

    # --- Koşullara göre ---
    for key in ["person", "light", "angle", "glasses"]:
        values = sorted({str(metas[f][key]) for f in folders})
        if len(values) < 2:
            continue
        md.append(f"\n## Kosula gore: {key}\n\n| Deger | Kayit | Dogru tur (olay) | Yanlis alarm/dk | Dogruluk (kare) |\n|---|---|---|---|---|")
        for v in values:
            fs = [f for f in folders if str(metas[f][key]) == v]
            ds = [d for f in fs for d in em[f]["detections"]]
            fa_v = sum(len(em[f]["false_alarms"]) for f in fs) / sum(em[f]["negative_min"] for f in fs)
            rs = [r for f in fs for r in logs[f]]
            acc = np.mean([r["truth"] == r["alert"] for r in rs]) if rs else float("nan")
            md.append(f"| {v} | {len(fs)} | {np.mean([d['correct'] for d in ds]):.0%} | {fa_v:.2f} | {acc:.1%} |")

    text = "\n".join(md)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print(text)


def sweep(folders, out="results", values=(1.0, 1.5, 2.0, 2.5, 3.0)):
    """Yola bakmama süre eşiğinin etkisi: kısa eşik -> hızlı tespit ama ayna bakışında yanlış alarm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    rows = []
    for v in values:
        name = f"log_distract_{v}.csv"
        for f in folders:
            if not os.path.exists(os.path.join(f, name)):
                process(f, Config(t_distract_on=v), name)
        em = [event_metrics(f, name) for f in folders]
        ds = [d for e in em for d in e["detections"] if d["expect"] == "DISTRACTED"]
        fa = sum(1 for e in em for a in e["false_alarms"] if a["alert"] == "DISTRACTED")
        rows.append((v, np.mean([d["correct"] for d in ds]), fa / sum(e["negative_min"] for e in em)))
        print(f"t_distract_on={v}: dogru tespit {rows[-1][1]:.0%}, yanlis alarm {rows[-1][2]:.2f}/dk")
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot([r[0] for r in rows], [100 * r[1] for r in rows], "o-", color="#2e7d32")
    ax1.set_xlabel("Yola bakmama sure esigi (sn)")
    ax1.set_ylabel("Dogru tespit (%)", color="#2e7d32")
    ax2 = ax1.twinx()
    ax2.plot([r[0] for r in rows], [r[2] for r in rows], "s--", color="#c62828")
    ax2.set_ylabel("Yanlis alarm / dk", color="#c62828")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sweep_distract.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--person", required=True)
    r.add_argument("--light", default="normal")
    r.add_argument("--angle", default="front")
    r.add_argument("--glasses", action="store_true")
    r.add_argument("--no-phone", action="store_true")
    for name in ("process", "report", "sweep"):
        p = sub.add_parser(name)
        p.add_argument("folders", nargs="+")
        p.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.cmd == "record":
        record(a.person, a.light, a.angle, a.glasses, not a.no_phone)
        return
    folders = sorted({f for pat in a.folders for f in glob.glob(pat) if os.path.exists(os.path.join(f, "meta.json"))})
    if a.cmd == "process":
        for f in folders:
            process(f)
    elif a.cmd == "report":
        for f in folders:
            if not os.path.exists(os.path.join(f, "log.csv")):
                process(f)
        report(folders, a.out)
    else:
        sweep(folders, a.out)


if __name__ == "__main__":
    main()
