"""
predict.py — Eğitilmiş model ile yaprak hastalığı tespiti

Kullanım:
    python predict.py --image path/to/leaf.jpg
    python predict.py --image path/to/leaf.jpg --model models/plant_disease_model.keras
    python predict.py --image path/to/leaf.jpg --top_k 5
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf


# ─────────────────────────────────────────────
# Varsayılan yollar
# ─────────────────────────────────────────────
DEFAULT_MODEL = Path("models/plant_disease_model.keras")
DEFAULT_CLASS_IDX = Path("models/class_indices.json")
IMG_SIZE = 224


def load_model_and_classes(model_path: Path, class_idx_path: Path):
    """Model ve sınıf eşleştirmeyi yükle."""
    if not model_path.exists():
        sys.exit(f"❌ Model bulunamadı: {model_path}")
    if not class_idx_path.exists():
        sys.exit(f"❌ class_indices.json bulunamadı: {class_idx_path}")

    print(f"Model yükleniyor: {model_path}")
    model = tf.keras.models.load_model(str(model_path))

    with open(class_idx_path) as f:
        class_indices = json.load(f)
    idx_to_class = {v: k for k, v in class_indices.items()}

    return model, class_indices, idx_to_class


def preprocess_image(image_path: Path, img_size: int = IMG_SIZE) -> np.ndarray:
    """Görsel ön işleme."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((img_size, img_size))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, 0)


def predict(model, image_path: Path, idx_to_class: dict, top_k: int = 3) -> dict:
    """Tahmin yap ve sonuçları döndür."""
    img_array = preprocess_image(image_path)
    probs = model.predict(img_array, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][:top_k]

    best = idx_to_class[top_indices[0]]
    if "___" in best:
        plant, disease = best.split("___")
    else:
        plant, disease = best, "Bilinmiyor"

    return {
        "plant": plant.replace("_", " "),
        "disease": disease.replace("_", " "),
        "confidence": float(probs[top_indices[0]]),
        "is_healthy": "healthy" in disease.lower(),
        "top_predictions": [
            {
                "rank": i + 1,
                "class": idx_to_class[idx].replace("___", " — ").replace("_", " "),
                "confidence": float(probs[idx]),
            }
            for i, idx in enumerate(top_indices)
        ],
    }


def print_result(result: dict):
    """Sonucu terminale yazdır."""
    status = "✅ SAĞLIKLI" if result["is_healthy"] else "⚠️  HASTA"
    print("\n" + "=" * 50)
    print(f"  Bitki    : {result['plant']}")
    print(f"  Hastalık : {result['disease']}")
    print(f"  Durum    : {status}")
    print(f"  Güven    : {result['confidence'] * 100:.2f}%")
    print("-" * 50)
    print("  En İyi Tahminler:")
    for p in result["top_predictions"]:
        bar = "█" * int(p["confidence"] * 30)
        print(f"  {p['rank']}. {p['class'][:35]:<35} {p['confidence']*100:5.1f}% {bar}")
    print("=" * 50 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Plant Disease Predictor")
    parser.add_argument("--image", required=True, help="Yaprak görselinin yolu")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Model dosyası (.keras)")
    parser.add_argument("--class_idx", default=str(DEFAULT_CLASS_IDX), help="class_indices.json yolu")
    parser.add_argument("--top_k", type=int, default=3, help="Kaç tahmin gösterilsin (varsayılan: 3)")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        sys.exit(f"❌ Görsel bulunamadı: {image_path}")

    model, class_indices, idx_to_class = load_model_and_classes(
        Path(args.model), Path(args.class_idx)
    )

    result = predict(model, image_path, idx_to_class, top_k=args.top_k)
    print_result(result)


if __name__ == "__main__":
    main()
