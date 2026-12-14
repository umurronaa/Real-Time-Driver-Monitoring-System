"""Öznitelik çıkarımı: landmark noktalarından sayısal özellikler.

Hafta 7, Slayt 1-4: "Öznitelik çıkarımı, görüntüdeki anlamlı özellikleri sayısal olarak temsil etme
işlemidir." Bu modül her kareyi küçük bir öznitelik vektörüne indirger:
    x = [EAR, MAR, yaw, pitch, bakış oranı, el kulakta mı, telefonun konumu]
Karar mantığı (logic.py) yalnızca bu sayılarla çalışır.

Kullanılan özniteliklerin ders karşılıkları:
  - EAR, MAR, telefon kutusunun en/boy oranı: en-boy oranı W/H (Hafta 2, Slayt 13) ve
    geometrik öznitelikler (Hafta 7, Slayt 3; Hafta 6, Slayt 140-141)
  - Baş pozu: döndürme matrisi (Hafta 4, Slayt 37) ve homojen koordinatlarla perspektif
    izdüşümü (Hafta 4, Slayt 47). cv2.solvePnP ders dışıdır; aşağıda açıklanmıştır.
  - Uzaklıklar: noktalar arası Öklid uzaklığı, hepsi yüz genişliğine bölünerek ölçekten
    bağımsız yapılır (yüz kameraya yaklaşınca sonuç değişmesin diye).

Tüm fonksiyonlar yalnızca NumPy/OpenCV kullanır; kamera olmadan sentetik veriyle test edilebilir.
Girdi: piksel koordinatlarında (N, 2) landmark dizisi.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# MediaPipe yüz modeli nokta numaraları
RIGHT_EYE = [33, 160, 158, 133, 153, 144]      # p1..p6: köşe, üst kapak x2, diğer köşe, alt kapak x2
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_PAIRS = [(13, 14), (82, 87), (312, 317)] # iç dudak üst-alt çiftleri
MOUTH_CORNERS = (78, 308)
POSE_IDX = [1, 152, 33, 263, 61, 291]          # burun ucu, çene, göz dış köşeleri, ağız köşeleri
RIGHT_IRIS, LEFT_IRIS = 468, 473
FACE_SIDES = [[127, 234, 93, 132, 58],         # yüzün sol kenarı (görüntüde): şakak -> kulak -> çene köşesi
              [356, 454, 323, 361, 288]]       # yüzün sağ kenarı

# Genel 3B yüz modeli (mm, yaklaşık). Eksenler kamerayla aynı: x sağa, y aşağı, z kameradan uzağa.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),          # burun ucu
    (0.0, 63.6, 12.5),        # çene
    (-43.3, -32.7, 26.0),     # göz dış köşesi (görüntüde solda)
    (43.3, -32.7, 26.0),      # göz dış köşesi (görüntüde sağda)
    (-28.9, 28.9, 24.1),      # ağız köşesi
    (28.9, 28.9, 24.1),       # ağız köşesi
], dtype=np.float64)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Öklid uzaklığı: sqrt((x1-x2)² + (y1-y2)²)"""
    return float(np.linalg.norm(a - b))


# ---------------------------------------------------------------------------
# Göz ve ağız
# ---------------------------------------------------------------------------
def eye_aspect_ratio(lm: np.ndarray, idx: list[int]) -> tuple[float, float]:
    """Göz en-boy oranı (EAR), Soukupová ve Čech (2016):

        EAR = (|p2 − p6| + |p3 − p5|) / (2 · |p1 − p4|)

    Pay gözün dikey açıklığı, payda yatay genişliğidir; yani gözün en-boy oranıdır (Hafta 2'deki
    W/H oranının göz için hali). Göz kapandıkça EAR sıfıra yaklaşır. Oran olduğu için yüzün
    kameraya uzaklığından etkilenmez. Dönüş: (EAR, göz genişliği).
    """
    p = lm[idx]
    width = distance(p[0], p[3])
    if width < 1e-6:
        return 0.0, 0.0
    return (distance(p[1], p[5]) + distance(p[2], p[4])) / (2.0 * width), width


def mean_ear(lm: np.ndarray) -> float:
    """İki gözün EAR'ı, göz genişliğiyle ağırlıklı ortalanır.

    Baş yana döndüğünde uzaktaki göz görüntüde daralır; küçük bir gözde birkaç piksellik nokta
    hatası EAR'ı çok bozar. Ağırlıklı ortalamada kameraya daha net görünen göz sonuca daha çok katkı verir.
    """
    ear_r, w_r = eye_aspect_ratio(lm, RIGHT_EYE)
    ear_l, w_l = eye_aspect_ratio(lm, LEFT_EYE)
    total = w_r + w_l
    return (ear_r * w_r + ear_l * w_l) / total if total > 0 else 0.0


def mouth_aspect_ratio(lm: np.ndarray) -> float:
    """Ağız en-boy oranı (MAR) = ortalama iç dudak açıklığı / ağız genişliği.

    Üç dudak çiftinin ortalaması tek çifte göre daha kararlıdır. Esnemede belirgin şekilde büyür.
    """
    vertical = np.mean([distance(lm[a], lm[b]) for a, b in MOUTH_PAIRS])
    horizontal = distance(lm[MOUTH_CORNERS[0]], lm[MOUTH_CORNERS[1]])
    return float(vertical / (horizontal + 1e-9))


def gaze_ratio(lm: np.ndarray):
    """İris merkezinin göz köşeleri arasındaki yatay konumu: 0 bir köşe, 1 diğer köşe, ~0.5 karşıya bakış.

    Baş hiç dönmeden yalnızca gözle yana bakmayı yakalamak için. İris noktaları yoksa None.
    """
    if len(lm) < 478:
        return None
    r = (lm[RIGHT_IRIS, 0] - lm[33, 0]) / (lm[133, 0] - lm[33, 0] + 1e-9)
    l = (lm[LEFT_IRIS, 0] - lm[362, 0]) / (lm[263, 0] - lm[362, 0] + 1e-9)
    return float(0.5 * (r + l))


# ---------------------------------------------------------------------------
# Baş pozu
# ---------------------------------------------------------------------------
def camera_matrix(width: int, height: int) -> np.ndarray:
    """Yaklaşık kamera matrisi K: odak uzaklığı f ≈ görüntü genişliği, merkez görüntünün ortası.
    Kamera kalibre edilmediği için yaklaşık değerdir; hata kalibrasyondaki nötr pozla büyük ölçüde sönümlenir.
    """
    f = float(width)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]], dtype=np.float64)


def head_pose(lm: np.ndarray, width: int, height: int):
    """Baş pozu (yaw, pitch, roll) derece cinsinden; pitch > 0: baş aşağıda. Çözüm yoksa None.

    Problem: yüzdeki 6 noktanın görüntüdeki 2B konumları ve genel bir yüzdeki 3B konumları
    biliniyor; yüzün kameraya göre dönme matrisi R aranıyor. İzdüşüm modeli:

        s · [u, v, 1]ᵀ = K · [R | t] · [X, Y, Z, 1]ᵀ

    Bu, Hafta 4'teki homojen koordinatlarla perspektif dönüşümünün (Slayt 47: λ[x', y', 1]ᵀ = H[x, y, 1]ᵀ)
    3B noktalar için halidir. Hafta 4'te dönüşüm verilip görüntü dönüştürülüyordu; burada tersi
    yapılıyor: nokta eşleşmelerinden dönüşüm bulunuyor. Bunu cv2.solvePnP (ders dışı) yapar.

    R'den açılar, Hafta 4'teki döndürme matrisinin (Slayt 37) elemanlarından atan2 ile okunur.
    """
    image_points = lm[POSE_IDX].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_points, camera_matrix(width, height), None,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tvec[2, 0] <= 0:                  # yüz kameranın arkasında: anlamsız çözüm
        return None
    R, _ = cv2.Rodrigues(rvec)                     # döndürme vektörü -> 3x3 döndürme matrisi
    yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
    pitch = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
    roll = math.degrees(math.atan2(lm[263, 1] - lm[33, 1], lm[263, 0] - lm[33, 0]))
    return yaw, pitch, roll


# ---------------------------------------------------------------------------
# El ve telefon
# ---------------------------------------------------------------------------
def hand_at_ear(hand: np.ndarray, face: np.ndarray, max_dist: float = 0.25,
                min_lateral: float = 0.35, vertical_margin: float = 0.3) -> tuple[bool, float, float]:
    """El, telefonla konuşur gibi yüzün yanında mı?

    Üç geometrik şart, hepsi yüz genişliğine bölünerek (ölçekten bağımsız):
      1) El noktalarından biri yüzün yan kenarına (şakaktan çene köşesine) yakın
         (telefon kulaktayken el onu genelde alttan tutar; parmaklar yanak hizasında olur)
      2) El merkezi yüzün önünde değil yanında (çeneye dayama, ağzı kapatma bu şartla elenir)
      3) El merkezi alın ile çenenin biraz altı arasında
    Dönüş: (kulakta mı, kenara uzaklık, yanal konum)
    """
    x, y, w, h = cv2.boundingRect(face.astype(np.float32))    # Hafta 6, Slayt 141
    w = max(w, 1)
    edge = face[FACE_SIDES[0] + FACE_SIDES[1]]
    gap = float(np.linalg.norm(hand[:, None, :] - edge[None, :, :], axis=2).min()) / w
    cx, cy = hand.mean(axis=0)
    lateral = abs(cx - (x + w / 2)) / w
    vertical_ok = (y - vertical_margin * h) <= cy <= (y + h + vertical_margin * h)
    return (gap < max_dist and lateral > min_lateral and vertical_ok), gap, lateral


def box_shape(box, face_width: float) -> tuple[float, float]:
    """Telefon kutusunun şekli: (kutu genişliği / yüz genişliği, kutu en/boy oranı W/H).

    Hafta 2 (en-boy oranı) ve Hafta 7 (geometrik öznitelikler). Kulaktaki telefon kameraya yandan
    görünür: kutu dar ve uzundur. Elde tutulup ekranı ya da arkası gösterilen telefonun kutusu geniştir.
    """
    x1, y1, x2, y2 = box[:4]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    return w / max(face_width, 1.0), w / h


def phone_location(box, face_rect, side_margin: float = 0.35,
                   max_width: float = 0.45, max_aspect: float = 0.60) -> str:
    """Telefon kutusunun yüze göre konumu: 'EAR' (kulakta), 'BELOW' (yüzün altında) ya da 'OTHER'."""
    if face_rect is None:
        return "OTHER"
    x1, y1, x2, y2 = box[:4]
    fx, fy, fw, fh = face_rect
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if cy > fy + fh:
        return "BELOW"
    side_gap = max(fx - x2, x1 - (fx + fw), 0.0)
    beside_face = fy <= cy <= fy + fh and side_gap <= side_margin * fw
    width_ratio, aspect = box_shape(box, fw)
    if beside_face and width_ratio <= max_width and aspect <= max_aspect:
        return "EAR"
    return "OTHER"
