import os
import numpy as np
import tensorflow as tf
from PIL import Image
from django.conf import settings
from django.shortcuts import render

# ===============================
# LOAD MODEL (ONCE)
# ===============================
MODEL_PATH = os.path.join(settings.BASE_DIR, "final_model.h5")
model = tf.keras.models.load_model(MODEL_PATH)

print("✅ Model loaded successfully")
print("✅ Model input shape:", model.input_shape)
print("✅ Model output shape:", model.output_shape)


# ===============================
# VIEW
# ===============================
def predict_view(request):
    result = None
    confidence = 0
    error = None

    # ---------------------------
    # GET → Upload page
    # ---------------------------
    if request.method == "GET":
        return render(request, "index.html")

    # ---------------------------
    # POST → Prediction
    # ---------------------------
    if request.method == "POST" and request.FILES.get("image"):
        try:
            # =========================
            # HANDLE INPUT CHANNELS
            # =========================
            channels = model.input_shape[-1]

            # Process Image
            image = Image.open(request.FILES["image"])
            if channels == 1:
                image = image.convert("L")
            else:
                image = image.convert("RGB")
            
            image = image.resize((100, 100))
            image = np.array(image) / 255.0

            if channels == 1:
                image = np.expand_dims(image, axis=-1)  # (100,100,1)

            image = np.expand_dims(image, axis=0)      # (1,100,100,C)

            # Predict
            prediction = model.predict(image)

            # =========================
            # BINARY MODEL (sigmoid)
            # =========================
            if model.output_shape[-1] == 1:
                score = float(prediction[0][0])

                if score > 0.5:
                    result = "Diamond"
                    confidence = round(score * 100, 2)
                else:
                    result = "Fake Diamond"
                    confidence = round((1 - score) * 100, 2)

            # =========================
            # SOFTMAX MODEL (2 classes)
            # =========================
            else:
                class_index = int(np.argmax(prediction[0]))
                confidence = round(prediction[0][class_index] * 100, 2)

                if class_index == 1:
                    result = "Diamond"
                else:
                    result = "Fake Diamond"

        except Exception as e:
            error = str(e)

    # ---------------------------
    # RESULT PAGE
    # ---------------------------
    return render(request, "result.html", {
        "result": result,
        "confidence": confidence,
        "error": error
    })
