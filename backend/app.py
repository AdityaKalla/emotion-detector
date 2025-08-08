from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import base64
import io
from PIL import Image

app = Flask(__name__)
CORS(app)  # Allow frontend requests

model = load_model("emotion_model.h5")
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

def preprocess_image(image_data):
    image = Image.open(io.BytesIO(image_data)).convert('RGB')
    image = np.array(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    face = cv2.resize(gray, (48, 48))
    face = face.astype("float") / 255.0
    face = img_to_array(face)
    face = np.expand_dims(face, axis=0)
    return face

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["file"]
    image_data = file.read()
    processed = preprocess_image(image_data)

    preds = model.predict(processed)[0]
    top_index = preds.argmax()
    confidence = float(preds[top_index])
    label = emotion_labels[top_index]

    return jsonify({"emotion": label, "confidence": round(confidence * 100, 2)})

if __name__ == "__main__":
    app.run(debug=True)
