from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
from PIL import Image
import numpy as np

app = FastAPI(
    title="🧠 Brain Tumor Classifier API",
    description="Upload MRI otak untuk deteksi jenis tumor atau tidak ada tumor.",
    version="1.0"
)

# Load model
model = tf.keras.models.load_model("brain_tumor_model_multiclass.h5")

# Label kelas sesuai dataset kamu
class_labels = ["glioma", "meningioma", "notumor", "pituitary"]

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Baca gambar
    img = Image.open(file.file).convert("RGB")
    img = img.resize((150, 150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediksi
    preds = model.predict(img_array)[0]
    class_index = np.argmax(preds)
    predicted_label = class_labels[class_index]
    confidence = float(preds[class_index])

    # Logika tambahan: Tumor / No Tumor
    tumor_status = "No Tumor" if predicted_label == "notumor" else "Tumor Detected"

    return {
        "filename": file.filename,
        "status": tumor_status,
        "type": predicted_label if tumor_status == "Tumor Detected" else None,
        "confidence": round(confidence * 100, 2),
        "all_classes": {
            class_labels[i]: round(float(preds[i]) * 100, 2)
            for i in range(len(class_labels))
        }
    }
