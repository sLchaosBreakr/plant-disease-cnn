# 🌿 Plant Disease Detection with CNN

Yaprak görsellerinden **bitki türünü** ve **hastalığını** tespit eden derin öğrenme projesi.

**Dataset:** [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) — 38 sınıf, ~54.000 görsel  
**Model:** EfficientNetB3 + Transfer Learning  

---

## 📊 Desteklenen Bitkiler ve Hastalıklar

| Bitki | Sınıf Sayısı |
|-------|-------------|
| Tomato (Domates) | 10 |
| Apple (Elma) | 4 |
| Grape (Üzüm) | 4 |
| Corn (Mısır) | 4 |
| Potato (Patates) | 3 |
| Pepper (Biber) | 2 |
| ve diğerleri... | 11 |

---

## 🚀 Hızlı Başlangıç

### 1. Google Colab (Önerilen)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KULLANICI_ADIN/plant-disease-cnn/blob/main/notebooks/plant_disease_cnn.ipynb)

1. Colab'ı aç
2. **Runtime > Change runtime type > GPU (T4)** seç
3. `kaggle.json` dosyanı yükle ([nasıl alırım?](#kaggle-api-tokeni-alma))
4. Tüm hücreleri sırayla çalıştır

### 2. PC'de Kurulum

```bash
git clone https://github.com/KULLANICI_ADIN/plant-disease-cnn.git
cd plant-disease-cnn

# Sanal ortam
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Bağımlılıkları yükle
pip install -r requirements.txt
```

### 3. Tahmin Yap

```bash
python src/predict.py --image yaprak.jpg
```

```
==================================================
  Bitki    : Tomato
  Hastalık : Early blight
  Durum    : ⚠️  HASTA
  Güven    : 94.73%
--------------------------------------------------
  En İyi Tahminler:
  1. Tomato — Early blight          94.7% ██████████████████████████████
  2. Tomato — Late blight            3.1% █
  3. Tomato — healthy                1.2%
==================================================
```

---

## 📂 Proje Yapısı

```
plant-disease-cnn/
├── notebooks/
│   └── plant_disease_cnn.ipynb   # Ana Colab notebook (eğitim + analiz)
├── src/
│   ├── predict.py                # CLI tahmin scripti
│   └── model.py                  # Model mimarileri
├── utils/
│   └── data_utils.py             # Veri hazırlama yardımcıları
├── models/                       # Eğitilmiş modeller (eğitimden sonra)
│   ├── plant_disease_model.keras
│   ├── plant_disease_model.tflite
│   └── class_indices.json
├── docs/
│   └── results/                  # Grafikler, raporlar
├── requirements.txt
└── README.md
```

---

## 🏗️ Model Mimarisi

```
Input (224×224×3)
    ↓
EfficientNetB3 (ImageNet ağırlıkları, dondurulmuş)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization
    ↓
Dense(512, ReLU) + Dropout(0.4)
    ↓
Dense(256, ReLU) + Dropout(0.3)
    ↓
Dense(38, Softmax)  →  Sınıf tahmini
```

### Eğitim Stratejisi

| Aşama | Katmanlar | Epoch | LR |
|-------|-----------|-------|-----|
| **1 — Feature Extraction** | Base dondurulmuş | 15 | 1e-3 |
| **2 — Fine-Tuning** | Son 30 katman açık | 30 | 1e-4 |

---

## 📈 Sonuçlar

| Metrik | Değer |
|--------|-------|
| Test Accuracy | ~%97+ |
| Top-3 Accuracy | ~%99+ |
| Model Boyutu | ~45 MB (.keras) |
| TFLite (quantized) | ~12 MB |

> *Sonuçlar eğitim tamamlandıktan sonra güncellenir.*

---

## 🔧 Özelleştirme

### Farklı model kullanmak

```python
from src.model import MODEL_REGISTRY

# MobileNetV3 (daha hızlı, küçük)
model, base = MODEL_REGISTRY["mobilenet"](num_classes=38)

# EfficientNetB3 (daha doğru, varsayılan)
model, base = MODEL_REGISTRY["efficientnet_b3"](num_classes=38)
```

### Hiperparametreler (`notebooks/plant_disease_cnn.ipynb`)

```python
IMG_SIZE   = 224   # Görsel boyutu
BATCH_SIZE = 32    # GPU belleğine göre ayarla (16-64)
EPOCHS     = 30    # EarlyStopping durduracak
LR         = 1e-3  # Öğrenme hızı
```

---

## 🔑 Kaggle API Tokeni Alma

1. [kaggle.com](https://www.kaggle.com) → Profil → **Account**
2. **API** bölümünde **Create New Token** tıkla
3. `kaggle.json` indirilir
4. Colab'da: ilk hücre çalıştığında dosyayı yükle

---

## 🛠️ Teknolojiler

- **TensorFlow 2.x / Keras**
- **EfficientNetB3** (Google Brain)
- **scikit-learn** — metrikler, split
- **Pillow** — görsel işleme
- **Matplotlib / Seaborn** — görselleştirme

---

## 📄 Lisans

MIT License — dilediğiniz gibi kullanabilirsiniz.

---

## 🤝 Katkı

Pull request'ler memnuniyetle karşılanır. Büyük değişiklikler için önce bir issue açın.
