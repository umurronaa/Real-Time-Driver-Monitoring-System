"""Ön işleme: farklı ışık koşullarında görüntüyü dengeler.

Bu modülün tamamı ders içeriğinden gelir:
  - Ortalama ve standart sapma (σ) ile parlaklık/kontrast ölçümü ... Hafta 7, Slayt 7
  - Gamma düzeltmesi, I' = I^γ, LUT ile .............................. Hafta 4, Slayt 64
  - CLAHE (yerel histogram eşitleme) ................................. Hafta 5, Slayt 73-74
  - Lab renk uzayı (parlaklığı renkten ayırmak için) ................. Hafta 2 (renk uzayları)

Projeye özgü olan, bu yöntemlerin NE ZAMAN uygulanacağına otomatik karar verilmesidir:
gamma yalnızca görüntü fazla karanlık/aydınlıkken, CLAHE yalnızca kontrast düşükken uygulanır.
"""
from __future__ import annotations

import cv2
import numpy as np


class PreprocessConfig:
    target_mean = 128.0            # gamma düzeltmesinin hedeflediği ortalama gri değer
    dead_zone = (100.0, 160.0)     # ortalama bu aralıktaysa gamma uygulanmaz (ışık yeterli)
    gamma_limits = (0.4, 2.5)      # aşırı düzeltmeyi engelleyen sınırlar
    clahe_clip = 2.0               # Hafta 5, Slayt 74: clipLimit
    clahe_tile = (8, 8)            # Hafta 5, Slayt 74: tileGridSize
    contrast_on = 35.0             # σ bunun altına inerse CLAHE açılır
    contrast_off = 42.0            # σ bunun üstüne çıkarsa CLAHE kapanır (histerezis)
    smoothing = 0.1                # üstel hareketli ortalama katsayısı (titremeyi önler)


def mean_and_std(gray: np.ndarray) -> tuple[float, float]:
    """Hafta 7, Slayt 7:  μ = (1/N) Σ I_i    σ = sqrt((1/N) Σ (I_i − μ)²)

    μ görüntünün genel parlaklığını, σ ise yoğunluk değerlerinin ne kadar geniş bir aralığa
    yayıldığını (kontrastı) özetler.
    """
    return float(gray.mean()), float(gray.std())


def gamma_table(gamma: float) -> np.ndarray:
    """Hafta 4, Slayt 64: I'(x, y) = I(x, y)^γ   (değerler 0-1 aralığına normalize edilerek)

    Dersteki gibi 0-255 arasındaki her değer için dönüşüm bir kez hesaplanır, cv2.LUT ile uygulanır.
    γ < 1 orta tonları aydınlatır, γ > 1 karartır.
    """
    return np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)


def gamma_for_mean(mean: float, cfg: PreprocessConfig = PreprocessConfig) -> float:
    """Ortalama parlaklığı hedefe taşıyacak γ değeri.

    Ortalaması m olan bir görüntüde (m/255)^γ = 0.5 olması istenirse:  γ = ln(0.5) / ln(m/255)
    Ortalama ölü bölgedeyse 1 döner, yani görüntüye dokunulmaz.
    """
    low, high = cfg.dead_zone
    if low <= mean <= high:
        return 1.0
    m = min(max(mean, 1.0), 254.0) / 255.0
    gamma = np.log(cfg.target_mean / 255.0) / np.log(m)
    return float(np.clip(gamma, *cfg.gamma_limits))


class Preprocessor:
    """Her kareye: (1) gerekirse gamma, (2) gerekirse CLAHE uygular."""

    def __init__(self, cfg: PreprocessConfig = PreprocessConfig):
        self.cfg = cfg
        self.clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=cfg.clahe_tile)
        self.mean_avg = None
        self.std_avg = None
        self.clahe_on = False
        self._tables: dict[float, np.ndarray] = {}

    def _smooth(self, previous, value):
        a = self.cfg.smoothing
        return value if previous is None else (1 - a) * previous + a * value

    def apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        """CLAHE renkli görüntünün yalnızca parlaklık kanalına uygulanır.

        Hafta 5'te CLAHE gri görüntüye uygulanmıştı. Kamera görüntüsü renkli olduğu için görüntüyü
        Lab uzayına çeviriyoruz (Hafta 2): L parlaklığı, a ve b rengi taşır. CLAHE yalnızca L'ye
        uygulanırsa renkler bozulmaz.
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    def __call__(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean, _ = mean_and_std(gray)
        self.mean_avg = self._smooth(self.mean_avg, mean)

        # 1) Gamma: yalnızca parlaklık hedeften uzaksa
        gamma = round(gamma_for_mean(self.mean_avg, self.cfg), 2)
        out = frame
        if gamma != 1.0:
            if gamma not in self._tables:
                self._tables[gamma] = gamma_table(gamma)
            out = cv2.LUT(frame, self._tables[gamma])

        # 2) CLAHE: gamma sonrası kontrast (σ) düşükse. Tek eşik yerine iki eşik (histerezis):
        #    σ eşiğin çevresinde gidip gelirken CLAHE her karede açılıp kapanmasın.
        _, std = mean_and_std(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY))
        self.std_avg = self._smooth(self.std_avg, std)
        if self.clahe_on and self.std_avg > self.cfg.contrast_off:
            self.clahe_on = False
        elif not self.clahe_on and self.std_avg < self.cfg.contrast_on:
            self.clahe_on = True
        if self.clahe_on:
            out = self.apply_clahe(out)

        return out, {"mean": mean, "std": std, "gamma": gamma, "clahe": self.clahe_on}
