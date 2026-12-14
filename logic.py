"""Karar mantığı: öznitelik vektöründen sürücü durumuna ve uyarıya.

Her karede logic.DriverState.update(features, t) çağrılır. Akış:

  1) Hazırlık geri sayımı (3 sn): sürücü yola dönsün
  2) Kalibrasyon (3 sn): sürücünün kendi "normal" değerleri ölçülür (baş açısı, EAR, MAR, bakış).
     Baş ölçüm sırasında oynarsa (açıların standart sapması > 4°) ölçüm baştan alınır.
     Ortalama yerine medyan: araya giren göz kırpmaları gibi aykırı değerlerden etkilenmez.
  3) Her öznitelik kalibrasyon değerine göre karşılaştırılır (sabit eşik yerine kişiye özel eşik)
  4) Süre eşikleri ile anlık değişimler elenir (Gate)
  5) Uyarılar öncelik sırasına konur: UYKU > TELEFON > DİKKAT, en altta bilgi düzeyinde YORGUNLUK

Bu modül ders dışı bir kütüphane kullanmaz; yalnızca karar kurallarıdır. Ders bağlantısı:
eşikleme fikri (Hafta 5: bir değeri eşikle karşılaştırıp ikili karar vermek). Burada eşikleme
piksel değerlerine değil özniteliklere uygulanır. Hafta 5'teki tek eşikten farkları:
  - eşik kişiye göre ayarlanır (kalibrasyon),
  - açma ve kapama için ayrı eşik/süre kullanılır (histerezis: değer eşiğin çevresinde
    gidip gelirken karar her karede değişmesin).
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

NORMAL, DISTRACTED, DROWSY, PHONE = 0, 1, 2, 3
LABELS = ["Normal", "Dikkat Dagilmasi", "Uyku", "Telefon"]
PRIORITY = [DROWSY, PHONE, DISTRACTED]           # yüksek öncelik önce


@dataclass
class Config:
    countdown_s: float = 3.0         # kalibrasyon öncesi hazırlık
    calib_s: float = 3.0             # kalibrasyon süresi
    calib_max_std: float = 4.0       # derece; baş bundan fazla oynarsa kalibrasyon tekrarlanır
    pose_smoothing: float = 0.3      # açılar için üstel hareketli ortalama katsayısı
    # --- dikkat ---
    yaw_thr: float = 25.0            # nötr poza göre sağa/sola baş sapması (derece)
    pitch_down_thr: float = 15.0     # aşağı
    pitch_up_thr: float = 20.0       # yukarı
    gaze_thr: float = 0.16           # baş karşıdayken iris oranının sapması
    t_distract_on: float = 2.0       # 2 sn'den uzun yoldan ayrılan bakış uyarı verir
    t_distract_off: float = 0.5
    # --- uyku ve yorgunluk ---
    ear_closed_ratio: float = 0.70   # EAR < 0.70 · EAR_kalibrasyon -> göz kapandı
    ear_open_ratio: float = 0.80     # EAR > 0.80 · EAR_kalibrasyon -> göz açıldı (histerezis)
    t_sleep_on: float = 1.0          # gözler 1 sn'den uzun kapalı -> UYKU
    blink_max_s: float = 0.5         # göz kırpması en fazla ~0.4-0.5 sn: daha kısa kapanma ekranda gösterilmez
    yawn_eye_grace_s: float = 0.5    # esneme bittikten sonra bu süre de gözler kapalı sayılmaz
    perclos_window_s: float = 60.0   # PERCLOS: son 60 sn'de gözlerin kapalı geçen süre oranı
    perclos_min_s: float = 20.0      # bundan az veriyle PERCLOS kararı verilmez
    perclos_thr: float = 0.15
    yawn_mar_delta: float = 0.35     # MAR − MAR_kalibrasyon > 0.35 -> ağız esneme açıklığında
    t_yawn: float = 1.5              # bu süreden uzun açık kalırsa esneme sayılır (konuşma elenir)
    yawn_count: int = 2              # yawn_window_s içinde bu kadar esneme -> YORGUN
    yawn_window_s: float = 60.0      # 1 dakikada 2 esneme -> YORGUN
    fatigue_hold_s: float = 300.0    # belirti bittikten sonra 5 dk daha gösterilir
    # --- telefon ---
    vote_window_s: float = 1.0       # kanıt oylama penceresi
    vote_on: float = 0.5             # penceredeki kanıt oranı bunu geçerse kanıt "var"
    vote_off: float = 0.2            # bunun altına inerse "yok" (histerezis)
    text_pitch: float = 8.0          # telefon görülürken baş bu kadar aşağıdaysa MESAJ
    t_call_on: float = 2.0           # konuşma uyarısı süresi
    t_text_on: float = 1.0           # mesaj uyarısı süresi
    t_phone_off: float = 0.5
    gap_tol: float = 0.25            # süre sayılırken tek tük kare kayıplarına tolerans


@dataclass
class Features:
    """Bir karenin öznitelik vektörü (features.py ve detection.py çıktılarından doldurulur)."""
    face: bool = False
    ear: float = 0.0
    mar: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    gaze: float = 0.5
    hand_at_ear: bool | None = None  # None: yüz bilinmiyor, karar verilemez
    yolo_ran: bool = False           # YOLO bu karede çalıştı mı (her karede çalışmaz)
    phone_seen: bool = False
    phone_location: str = ""         # "EAR", "BELOW", "OTHER"


@dataclass
class Result:
    stage: str = "countdown"         # "countdown", "calibrating", "running"
    remaining: float = 0.0
    alert: int = NORMAL              # en yüksek öncelikli aktif uyarı
    alerts: list = field(default_factory=list)
    fatigue: bool = False
    raw: int = NORMAL                # süre eşiği uygulanmadan, kare bazlı karar (değerlendirme için)
    attention: str = "-"             # ON_ROAD / LOOKING_AWAY / ALERT
    direction: str = ""
    drowsiness: str = "-"            # AWAKE / EYES_CLOSED / SLEEP / FATIGUE
    phone: str = "-"                 # NONE / HOLD / CALL / TEXT
    pending: float = 0.0             # uyarıya dönüşmek üzere olan durumun süresi
    values: dict = field(default_factory=dict)


class Gate:
    """Süre eşiği ve zaman histerezisi.

    Bayrak `on_s` saniye kesintisiz doğru kalırsa açılır, `off_s` saniye yanlış kalırsa kapanır.
    `gap` kadar kısa kesintiler (tek tük kayıp kare) sayacı sıfırlamaz.
    Örnek: göz kırpması ~0.1-0.4 sn sürer; 1 sn'lik eşik kırpmaları eler, gerçek kapanmayı yakalar.
    """

    def __init__(self, on_s: float, off_s: float, gap: float = 0.25):
        self.on_s, self.off_s, self.gap = on_s, off_s, gap
        self.reset()

    def reset(self):
        self.state = False
        self.start = self.last_true = self.last_false = None

    def elapsed(self, t: float) -> float:
        return 0.0 if self.start is None else t - self.start

    def update(self, flag: bool, t: float) -> bool:
        if not self.state:
            if flag:
                if self.start is None:
                    self.start = t
                self.last_true = t
                if t - self.start >= self.on_s:
                    self.state, self.last_false = True, None
            elif self.start is not None and t - self.last_true > self.gap:
                self.start = None
        else:
            if flag:
                self.last_false = None
            else:
                if self.last_false is None:
                    self.last_false = t
                if t - self.last_false >= self.off_s:
                    self.state, self.start, self.last_true = False, None, None
        return self.state


class Vote:
    """Son `window` saniyedeki ikili kanıtların oranına göre histerezisli karar.

    Telefon kanıtları gürültülüdür: YOLO bazı karelerde telefonu kaçırır, bazen yanlış bir şey bulur.
    Tek kareye değil, son 1 saniyedeki kanıtların oranına bakılır.
    """

    def __init__(self, window: float, on: float, off: float):
        self.window, self.on, self.off = window, on, off
        self.votes: deque = deque()
        self.active = False
        self.ratio = 0.0

    def reset(self):
        self.votes.clear()
        self.active, self.ratio = False, 0.0

    def update(self, t: float, value: bool | None) -> bool:
        if value is not None:
            self.votes.append((t, bool(value)))
        while self.votes and t - self.votes[0][0] > self.window:
            self.votes.popleft()
        self.ratio = float(np.mean([v for _, v in self.votes])) if self.votes else 0.0
        if not self.active and self.ratio >= self.on:
            self.active = True
        elif self.active and self.ratio <= self.off:
            self.active = False
        return self.active


class DriverState:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        c = self.cfg
        self.g_distract = Gate(c.t_distract_on, c.t_distract_off, c.gap_tol)
        self.g_sleep = Gate(c.t_sleep_on, 0.3, c.gap_tol)
        self.g_yawn = Gate(c.t_yawn, 0.5, c.gap_tol)
        self.g_call = Gate(c.t_call_on, c.t_phone_off, c.gap_tol)
        self.g_text = Gate(c.t_text_on, c.t_phone_off, c.gap_tol)
        self.v_ear = Vote(c.vote_window_s, c.vote_on, c.vote_off)
        self.v_phone = Vote(c.vote_window_s, c.vote_on, c.vote_off)
        self.recalibrate()

    def recalibrate(self):
        self.t_start = None
        self.calib_start = None
        self.samples: list[tuple] = []
        self.calib_retries = 0
        self.base = None                 # (yaw0, pitch0, ear0, mar0, gaze0)
        self.prev_t = None
        self.yaw_s = self.pitch_s = None
        self.eyes_closed = False
        self.sleep_lock = False
        self.last_yawn_t = -1e9
        self.fatigue_until = -1e9
        self.perclos_win: deque = deque()
        self.yawns: deque = deque()
        self.yawn_was_on = False
        self.locations: deque = deque()
        self.last_location = ""
        for g in (self.g_distract, self.g_sleep, self.g_yawn, self.g_call, self.g_text):
            g.reset()
        self.v_ear.reset()
        self.v_phone.reset()

    # ------------------------------------------------------------------
    def _smooth_pose(self, f: Features):
        a = self.cfg.pose_smoothing
        if self.yaw_s is None:
            self.yaw_s, self.pitch_s = f.yaw, f.pitch
        else:
            self.yaw_s = (1 - a) * self.yaw_s + a * f.yaw
            self.pitch_s = (1 - a) * self.pitch_s + a * f.pitch

    def _calibrate(self, f: Features, t: float) -> Result | None:
        c = self.cfg
        if self.t_start is None:
            self.t_start = t
        if t - self.t_start < c.countdown_s:
            return Result(stage="countdown", remaining=c.countdown_s - (t - self.t_start))
        if not f.face:                                   # yüz yokken kalibrasyon ilerlemez
            return Result(stage="calibrating", remaining=c.calib_s, values={"retries": self.calib_retries})
        if self.calib_start is None:
            self.calib_start = t
        self.samples.append((self.yaw_s, self.pitch_s, f.ear, f.mar, f.gaze))
        if t - self.calib_start < c.calib_s:
            return Result(stage="calibrating", remaining=c.calib_s - (t - self.calib_start),
                          values={"retries": self.calib_retries})
        s = np.array(self.samples)
        if s[:, :2].std(axis=0).max() > c.calib_max_std:  # baş oynadı: sabit bir yöne bakılmıyordu
            self.samples, self.calib_start = [], None
            self.calib_retries += 1
            return Result(stage="calibrating", remaining=c.calib_s, values={"retries": self.calib_retries})
        self.base = tuple(np.median(s, axis=0))
        return None

    def _perclos(self, t: float, dt: float, closed: bool | None) -> tuple[float, bool]:
        """PERCLOS = kapalı geçen süre / ölçülen toplam süre (kare sayısı yerine süre: FPS değişken)."""
        if closed is not None:
            self.perclos_win.append((t, dt, closed))
        while self.perclos_win and t - self.perclos_win[0][0] > self.cfg.perclos_window_s:
            self.perclos_win.popleft()
        total = sum(d for _, d, _ in self.perclos_win)
        closed_time = sum(d for _, d, c in self.perclos_win if c)
        return (closed_time / total if total > 0 else 0.0), total >= self.cfg.perclos_min_s

    # ------------------------------------------------------------------
    def update(self, f: Features, t: float) -> Result:
        c = self.cfg
        dt = 0.0 if self.prev_t is None else min(max(t - self.prev_t, 0.0), 0.2)
        self.prev_t = t
        if f.face:
            self._smooth_pose(f)

        if self.base is None:
            pre = self._calibrate(f, t)
            if pre is not None:
                return pre
        yaw0, pitch0, ear0, mar0, gaze0 = self.base

        # ---- Dikkat: baş pozu ve bakış ----
        dyaw = dpitch = None
        head_off = gaze_off = False
        direction = ""
        if f.face:
            dyaw, dpitch = self.yaw_s - yaw0, self.pitch_s - pitch0
            head_off = abs(dyaw) > c.yaw_thr or dpitch > c.pitch_down_thr or dpitch < -c.pitch_up_thr
            gaze_off = (not head_off and not self.eyes_closed and abs(dyaw) < 12
                        and abs(f.gaze - gaze0) > c.gaze_thr)
            if dpitch > c.pitch_down_thr:
                direction = "ASAGI"
            elif dpitch < -c.pitch_up_thr:
                direction = "YUKARI"
            elif head_off:
                direction = "YANA"
            elif gaze_off:
                direction = "GOZLE YANA"
            off_road = head_off or gaze_off
        else:
            off_road, direction = True, "YUZ YOK"      # baş çok dönük: en tehlikeli durumda susmamalı
        a_distract = self.g_distract.update(off_road, t)

        # ---- Esneme (göz ölçümünden önce: esnerken gözler kısılır) ----
        yawning = f.face and (f.mar - mar0) > c.yawn_mar_delta
        if yawning:
            self.last_yawn_t = t
        recent_yawn = t - self.last_yawn_t < c.yawn_eye_grace_s

        # ---- Uyku: göz yalnızca baş yola dönükken ve esneme yokken ölçülür ----
        # Baş eğikken ya da yana dönükken göz kapakları görüntüde kapalı gibi görünür; esnerken de
        # gözler kısılır. İkisi de uyku değildir, ölçülmez (yanlış alarm önlenir).
        measurable = f.face and not head_off and not recent_yawn
        if measurable:
            if self.eyes_closed and f.ear > c.ear_open_ratio * ear0:
                self.eyes_closed = False
            elif not self.eyes_closed and f.ear < c.ear_closed_ratio * ear0:
                self.eyes_closed = True
        else:
            self.eyes_closed = False
        a_sleep = self.g_sleep.update(self.eyes_closed, t)
        # Uyku kilidi: uyuyan sürücünün başı öne düşünce göz ölçümü durur. Kilit olmasa UYKU uyarısı
        # tam o anda susar ve DİKKAT uyarısı 2 sn sonra başlardı. Uyarı, gözlerin açık olduğu
        # tekrar ÖLÇÜLENE kadar sürer.
        if a_sleep:
            self.sleep_lock = True
        elif self.sleep_lock and measurable and not self.eyes_closed:
            self.sleep_lock = False

        perclos, perclos_ready = self._perclos(t, dt, self.eyes_closed if measurable else None)

        # ---- Yorgunluk: esneme sayımı ve PERCLOS ----
        yawn_on = self.g_yawn.update(yawning, t)
        if yawn_on and not self.yawn_was_on:            # yükselen kenar: yeni bir esneme
            self.yawns.append(t)
        self.yawn_was_on = yawn_on
        while self.yawns and t - self.yawns[0] > c.yawn_window_s:
            self.yawns.popleft()
        if (perclos_ready and perclos >= c.perclos_thr) or len(self.yawns) >= c.yawn_count:
            self.fatigue_until = t + c.fatigue_hold_s      # yorgunluk saniyeler içinde geçmez: belirti sürdükçe + 5 dk
        fatigue = t < self.fatigue_until

        # ---- Telefon ----
        if f.yolo_ran:
            if f.phone_seen:
                self.locations.append((t, f.phone_location))
            self.last_location = f.phone_location if f.phone_seen else ""
        while self.locations and t - self.locations[0][0] > c.vote_window_s:
            self.locations.popleft()
        # YOLO 3 karede bir çalışır; son sonucu bir sonraki çalışmasına kadar geçerli say. Aksi halde
        # her karede üretilen el kanıtıyla birleşince YOLO kanıtı oylamada üçte bire seyrelir.
        yolo_ear = self.last_location == "EAR"
        ear_vote = (bool(f.hand_at_ear) or yolo_ear) if (f.hand_at_ear is not None or yolo_ear) else None
        ear_active = self.v_ear.update(t, ear_vote)
        phone_active = self.v_phone.update(t, f.phone_seen if f.yolo_ran else None)
        mostly_ear = bool(self.locations) and Counter(l for _, l in self.locations).most_common(1)[0][0] == "EAR"
        head_down = (not f.face) or (dpitch is not None and dpitch >= c.text_pitch)

        call = ear_active or (phone_active and mostly_ear)
        text = (not call) and phone_active and head_down
        hold = (not call) and phone_active and not head_down
        a_call = self.g_call.update(call, t)
        a_text = self.g_text.update(text, t)

        # ---- Birleşik karar ve öncelik ----
        active = {DROWSY: self.sleep_lock, PHONE: a_call or a_text, DISTRACTED: a_distract}
        alerts = [k for k in PRIORITY if active[k]]
        alert = alerts[0] if alerts else NORMAL

        frame_flags = {DROWSY: self.eyes_closed, PHONE: call or text, DISTRACTED: off_road}
        raw = next((k for k in PRIORITY if frame_flags[k]), NORMAL)

        res = Result(stage="running", alert=alert, alerts=alerts, fatigue=fatigue, raw=raw,
                     direction=direction)
        res.attention = "ALERT" if a_distract else "LOOKING_AWAY" if off_road else "ON_ROAD"
        # Gözler kapalı ama henüz bir kırpmadan uzun sürmediyse ekranda gösterilmez
        long_closure = self.eyes_closed and self.g_sleep.elapsed(t) >= c.blink_max_s
        res.drowsiness = ("SLEEP" if self.sleep_lock else "EYES_CLOSED" if long_closure
                          else "FATIGUE" if fatigue else "AWAKE")
        res.phone = "CALL" if call else "TEXT" if text else "HOLD" if hold else "NONE"
        if alert == NORMAL:
            res.pending = max(self.g_distract.elapsed(t) if off_road else 0.0,
                              self.g_sleep.elapsed(t) if long_closure else 0.0,
                              self.g_call.elapsed(t) if call else 0.0,
                              self.g_text.elapsed(t) if text else 0.0)
        res.values = dict(dyaw=dyaw, dpitch=dpitch, ear=f.ear if f.face else None, ear0=ear0,
                          mar=f.mar if f.face else None, perclos=perclos if perclos_ready else None,
                          yawns=len(self.yawns), ear_vote=self.v_ear.ratio, phone_vote=self.v_phone.ratio,
                          measurable=measurable)
        return res
