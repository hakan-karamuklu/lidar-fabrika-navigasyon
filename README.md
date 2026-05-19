# LiDAR Tabanlı Otonom Navigasyon — Fabrika Üretim Hattı

> **Mobil Robotlar Ödevi** | Hakan KARAMUKLU | 22406601015 | 20 Mayıs 2026

Bir fabrika üretim hattında **hammadde deposundan üretim çıkışına** malzeme taşıyan otonom robot simülasyonu.  
Robot; LiDAR, IMU ve tekerlek enkoderi verilerini **Genişletilmiş Kalman Filtresi (EKF)** ile birleştirerek konum tahmin eder, **Yapay Potansiyel Alan (APF)** yöntemiyle 13 engelden kaçınarak hedefe ulaşır.

---

## Senaryo

| Parametre | Değer |
|-----------|-------|
| Ortam | 22 × 18 metre kapalı fabrika |
| Engel sayısı | 13 (torna, freze, CNC, pres, montaj, kaynak, bant, pano, sütun) |
| Başlangıç | (1.5 m, 1.5 m) — Hammadde Deposu |
| Hedef | (20.0 m, 16.0 m) — Üretim Çıkışı |
| Görev | Otonom malzeme taşıma |
| Sensör gürültüsü | LiDAR σ=0.05 m, IMU sapma+gürültü, enkoder gürültüsü |

---

## Yöntemler

- **LiDAR:** 240 ışınlı (1.5° çözünürlük) dairesel tarama, mesafe eşikleme, engel kümeleme
- **Sensör Füzyonu:** LiDAR + IMU + Tekerlek Enkoderi → EKF (predict + update)
- **Lokalizasyon:** EKF tabanlı konum tahmini, Dead Reckoning karşılaştırması
- **Navigasyon:** Yapay Potansiyel Alan (APF), non-holonomic diferansiyel sürüş modeli

---

## Gereksinimler

```
Python 3.8+
numpy
matplotlib
```

Kurulum:

```bash
pip install numpy matplotlib
```

---

## Çalıştırma

### Jupyter / Kaggle / Google Colab

1. `fabrika_single.py` dosyasının tüm içeriğini kopyalayın
2. Yeni bir hücreye yapıştırın
3. Hücreyi çalıştırın (`Shift + Enter`)

```python
# Alternatif — dosya olarak yüklediyseniz:
exec(open('fabrika_single.py').read())
```

### Yerel Bilgisayar (Terminal)

```bash
git clone https://github.com/kullanici_adi/lidar-fabrika-navigasyon.git
cd lidar-fabrika-navigasyon
python fabrika_single.py
```

Çıktılar otomatik olarak `outputs/` klasörüne kaydedilir.

---

## Çıktılar

Simülasyon tamamlandığında `outputs/` klasöründe 5 grafik oluşur:

| Dosya | İçerik |
|-------|--------|
| `output_1_environment.png` | Ortam haritası — 13 engel, başlangıç/hedef |
| `output_2_paths.png` | Robot yol planı — Gerçek / EKF / Dead Reckoning |
| `output_3_lidar.png` | LiDAR görselleştirmesi — Ham vs filtrelenmiş |
| `output_4_localization.png` | Lokalizasyon — x(t), y(t), θ(t) zaman serileri |
| `output_5_error.png` | Hata analizi — RMSE / MAE karşılaştırması |

---

## Sonuçlar

| Yöntem | RMSE [m] | MAE [m] |
|--------|----------|---------|
| **EKF (Sensör Füzyonu)** | **0.0454** | **0.0406** |
| Dead Reckoning | 0.4549 | 0.3820 |

EKF, dead reckoning'e kıyasla **%90 daha düşük** konum hatası sergilemiştir.

---

## Dosya Yapısı

```
lidar-fabrika-navigasyon/
├── fabrika_single.py     # Tüm kod tek dosyada (Jupyter uyumlu)
├── README.md             # Bu dosya
└── outputs/              # Simülasyon grafikleri (otomatik oluşur)
    ├── output_1_environment.png
    ├── output_2_paths.png
    ├── output_3_lidar.png
    ├── output_4_localization.png
    └── output_5_error.png
```

---

## Yapay Zeka Kullanım Beyanı

**Kullanılan araçlar:** Claude (Anthropic, Sonnet 4.6), ChatGPT (OpenAI, GPT-4o), Gemini (Google, 1.5 Pro)

**Kullanıldığı bölümler:**
- EKF Jacobian türetiminde matematiksel ifadelerin doğrulanması
- Python kod hatalarının ayıklanmasında yardım alınması
- Rapor metninin dil ve akıcılık açısından gözden geçirilmesi

**Öğrencinin katkıları:**
- Fabrika senaryosunun ve sistem mimarisinin tasarlanması
- Kodların çalıştırılması, test edilmesi ve düzeltilmesi
- Simülasyon parametrelerinin ayarlanması ve sonuçların yorumlanması
- Grafiklerin incelenmesi, hata analizinin yazılması
- Raporun yapılandırılması ve nihai içeriğin hazırlanması

---

## Kaynaklar

1. V. Ušinskis et al., "Sensor-fusion based navigation for autonomous mobile robot," *Sensors*, 2025. doi: [10.3390/s25041248](https://doi.org/10.3390/s25041248)
2. Y. Ou et al., "Autonomous navigation by mobile robot with sensor fusion," *Sensors*, 2024. doi: [10.3390/s24123895](https://doi.org/10.3390/s24123895)
3. B. Zhang ve C. Li, "RRT-APF-based path planning algorithm," *Electronics*, 2024. doi: [10.3390/electronics13244963](https://doi.org/10.3390/electronics13244963)
4. S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005.
5. R. Siegwart et al., *Introduction to Autonomous Mobile Robots*, MIT Press, 2011.
