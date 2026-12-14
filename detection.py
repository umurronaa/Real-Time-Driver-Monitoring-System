"""Algılama: yüz landmark'ları, el landmark'ları ve telefon tespiti.

Bu modüldeki üç model DERS DIŞIDIR; projede neden gerekli oldukları:

  - MediaPipe Face Landmarker (478 nokta): Göz açıklığını (EAR) ve baş pozunu hesaplamak için
    göz kapağı, göz köşesi, burun ve çene gibi noktaların konumu gerekir. Derste yüz TESPİTİ
    (Haar Cascade, dlib HOG; Hafta 12-13) görüldü; bunlar yalnızca yüzün çevresine bir kutu verir,
    nokta vermez. Haar Cascade ayrıca yandan bakan yüzü bulamaz; sürücü başını çevirdiğinde
    sistemin çalışmaya devam etmesi gerekir.
  - MediaPipe Hand Landmarker (21 nokta): Telefonla konuşmayı elin kulak hizasında olmasından
    anlamak için. Ten rengi segmentasyonu (Hafta 5-6, HSV) eli yüzden ayıramaz, çünkü kulaktaki
    el yanak ve kulakla temas eder ve hepsi ten rengidir.
  - YOLO (Ultralytics YOLO26n, COCO "cell phone" sınıfı): Telefonun kendisini bulmak için.
    YOLO Hafta 12-13'te nesne tespiti yöntemleri arasında adıyla geçer.

Hiçbir model bu projede eğitilmedi; hazır ağırlıklar olduğu gibi kullanıldı.
Ders içeriği olarak bu modülde: ROI (ilgi bölgesi) ile görüntünün yalnızca sürücü bölgesinin
YOLO'ya verilmesi (Hafta 5-6, Slayt 150-151).
"""
from __future__ import annotations

import os
import shutil
import ssl
import time
import urllib.request

import cv2
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/latest/face_landmarker.task")
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")


def ensure_model(name: str, url: str) -> str:
    """Model dosyası yoksa models/ klasörüne indirir.

    HTTPS sertifikaları certifi paketiyle doğrulanır: macOS'ta python.org'dan kurulan Python,
    sistemin sertifikalarını kendiliğinden kullanmadığı için aksi halde indirme
    CERTIFICATE_VERIFY_FAILED hatası verir. İndirme önce geçici dosyaya yapılır; yarıda kalırsa
    bozuk bir model dosyası bırakılmaz.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, name)
    if not os.path.exists(path):
        print(f"[bilgi] {name} indiriliyor...")
        try:
            import certifi
            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            context = ssl.create_default_context()
        tmp = path + ".part"
        with urllib.request.urlopen(url, context=context) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out)
        os.replace(tmp, path)
    return path


def face_box(landmarks: np.ndarray, margin: float = 0.0) -> tuple[int, int, int, int]:
    """Landmark'ları çevreleyen dikdörtgen (x, y, w, h); Hafta 6'daki boundingRect ile aynı biçim."""
    x1, y1 = landmarks.min(axis=0)
    x2, y2 = landmarks.max(axis=0)
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    return int(x1 - dx), int(y1 - dy), int(x2 - x1 + 2 * dx), int(y2 - y1 + 2 * dy)


class LandmarkDetector:
    """MediaPipe yüz ve el modellerini VIDEO modunda çalıştırır (önceki kareyi kullanarak takip eder)."""

    def __init__(self, hands: bool = True):
        import mediapipe as mp
        vision = mp.tasks.vision
        self.mp = mp
        self.face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=ensure_model("face_landmarker.task", FACE_URL)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5))
        self.hand = None
        if hands:
            self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=ensure_model("hand_landmarker.task", HAND_URL)),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5))
        self._last_ms = -1

    def __call__(self, frame: np.ndarray, t: float):
        """Dönüş: (yüz noktaları (478, 2) ya da None, el noktaları listesi [(21, 2), ...])."""
        h, w = frame.shape[:2]
        ms = max(int(t * 1000), self._last_ms + 1)     # VIDEO modu kesin artan zaman damgası ister
        self._last_ms = ms
        # OpenCV BGR, MediaPipe RGB kullanır (Hafta 3, Slayt 19: renk sırası farkı)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        face_result = self.face.detect_for_video(image, ms)
        face = None
        if face_result.face_landmarks:
            face = np.array([[p.x * w, p.y * h] for p in face_result.face_landmarks[0]], dtype=np.float32)
        hands = []
        if self.hand is not None:
            hand_result = self.hand.detect_for_video(image, ms)
            hands = [np.array([[p.x * w, p.y * h] for p in hl], dtype=np.float32)
                     for hl in hand_result.hand_landmarks]
        return face, hands

    def close(self):
        self.face.close()
        if self.hand is not None:
            self.hand.close()


class PhoneDetector:
    """YOLO ile telefon tespiti, yalnızca sürücü bölgesinde (ROI)."""

    def __init__(self, conf: float = 0.35, imgsz: int = 320,
                 roi_side: float = 1.0, roi_top: float = 0.3, roi_bottom: float = 2.5):
        from ultralytics import YOLO          # PyTorch yüklemesi yavaş: yalnızca gerektiğinde
        self.model = YOLO(os.path.join(MODEL_DIR, "yolo26n.pt"))
        self.phone_class = next(k for k, v in self.model.names.items() if v == "cell phone")
        self.conf, self.imgsz = conf, imgsz
        self.roi_side, self.roi_top, self.roi_bottom = roi_side, roi_top, roi_bottom
        self.last_ms = 0.0

    def roi(self, box, width: int, height: int) -> tuple[int, int, int, int]:
        """Yüz kutusundan sürücü bölgesi: yanlara birer yüz genişliği, aşağı göğüs ve kucak.
        Yüz yoksa tüm kare. Dönüş: (x1, y1, x2, y2)."""
        if box is None:
            return 0, 0, width, height
        x, y, w, h = box
        return (int(max(0, x - self.roi_side * w)), int(max(0, y - self.roi_top * h)),
                int(min(width, x + w + self.roi_side * w)), int(min(height, y + h + self.roi_bottom * h)))

    def __call__(self, frame: np.ndarray, box):
        """Dönüş: ([(x1, y1, x2, y2, güven), ...] tam kare koordinatlarında, roi)."""
        x1, y1, x2, y2 = self.roi(box, frame.shape[1], frame.shape[0])
        roi = frame[y1:y2, x1:x2]                      # Hafta 5-6, Slayt 151: roi = img[y:y+h, x:x+w]
        if roi.size == 0:
            return [], (x1, y1, x2, y2)
        start = time.perf_counter()
        result = self.model.predict(roi, imgsz=self.imgsz, conf=self.conf,
                                    classes=[self.phone_class], verbose=False)[0]
        self.last_ms = 1000 * (time.perf_counter() - start)
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        # ROI içindeki koordinatlar ROI'nin sol üst köşesine göredir; tam kareye taşı
        return [(bx1 + x1, by1 + y1, bx2 + x1, by2 + y1, float(s))
                for (bx1, by1, bx2, by2), s in zip(boxes, scores)], (x1, y1, x2, y2)
