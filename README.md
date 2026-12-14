# Görüntü İşleme ile Sürücü Dikkat Durumu Analizi (MTH416)

Araç içi kamera görüntüsünden sürücünün yola bakmamasını, uykuya dalmasını, yorgunluk belirtilerini
ve telefon kullanımını gerçek zamanlı tespit edip uyarı veren sistem.

## Kurulum
Paketler projeye ait bir sanal ortama kurulur (Hafta 3, Slayt 9-10), bilgisayarın geneline kurulmaz.
Python 3.10–3.14 ile çalışır.
```
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```
Model dosyaları (MediaPipe yüz ve el modelleri, YOLO26n) ilk çalıştırmada `models/` klasörüne otomatik iner.
macOS'ta ilk çalıştırmada Terminal'e kamera izni verilmelidir (Sistem Ayarları → Gizlilik ve Güvenlik → Kamera).

## Canlı çalıştırma
```
python main.py
```
Önce 3 sn geri sayım, ardından 3 sn kalibrasyon yapılır: bu sürede yola (kameraya) bakın ve başınızı sabit tutun.
Tuşlar: `q` çıkış · `c` yeniden kalibrasyon · `d` detay görünümü · `p` ön işleme aç/kapa

Diğer seçenekler: `--source video.mp4` (video dosyası), `--record` (ham görüntüyü kaydet), `--no-phone`, `--no-sound`.

## Uyarılar
| Öncelik | Uyarı | Koşul |
|---|---|---|
| 1 | UYKU | Gözler 1 sn'den uzun kapalı (esneme sırasındaki kapanma sayılmaz; baş öne düşse de gözler açılana kadar sürer) |
| 2 | TELEFON | El ya da telefon kulakta 2 sn (konuşma) · telefon görülürken baş aşağıda 1 sn (mesaj) |
| 3 | DİKKAT | Baş ya da bakış 2 sn'den uzun yoldan ayrı · yüz görünmüyor |
| bilgi | YORGUNLUK | PERCLOS (son 60 sn) %15 üstü · 1 dakikada 2 esneme. Tespit edilince 5 dk gösterilir, dakikada bir hatırlatılır; `c` ile sıfırlanır |

## Test ve doğruluk ölçümü
```
python evaluation.py record --person K1 --light normal --angle front
python evaluation.py report "tests_data/*" --out results
python evaluation.py sweep "tests_data/*" --out results
```
`record` ekrandaki talimatlarla yaklaşık 2 dakikalık bir kayıt alır; talimat zamanları kaydedildiği için
etiketler otomatik oluşur. `report` olay bazlı ölçütleri (tespit oranı, gecikme, dakika başına yanlış alarm)
ve kare bazlı karışıklık matrisini (precision, recall, F1) `results/` altına yazar.

Kamera gerektirmeyen birim testleri: `python tests/test_all.py`

## Dosyalar
| Dosya | İçerik |
|---|---|
| `main.py` | Canlı uygulama: kamera/video döngüsü, işlem hattı, çizim, ses, kayıt |
| `preprocessing.py` | Gamma düzeltmesi (LUT), koşullu CLAHE, parlaklık ve kontrast ölçümü |
| `detection.py` | MediaPipe yüz ve el landmark'ları, YOLO ile telefon tespiti (ROI içinde) |
| `features.py` | EAR, MAR, baş pozu, iris bakış oranı, el-kulak ilişkisi, telefon kutusunun konumu ve şekli |
| `logic.py` | Kalibrasyon, süre eşikleri, histerezis, PERCLOS, esneme sayımı, uyarı önceliği |
| `evaluation.py` | Yönlendirmeli test kaydı, çevrimdışı işleme, ölçütler ve raporlar |
| `tests/test_all.py` | Sentetik veriyle birim testleri |

Kayıtlar (`recordings/`, `tests_data/`) yüz görüntüsü içerir, paylaşılmamalıdır.
