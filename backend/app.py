
# import tensorflow as tf
# import json
# import os

# # Get the backend folder path
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# # Model and class names paths
# MODEL_PATH = os.path.join(BASE_DIR, "SteelSight.keras")
# CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

# # Load class names
# with open(CLASS_PATH, "r") as file:
#     class_names = json.load(file)

# # Load trained CNN model
# print("Loading SteelSight model...")

# model = tf.keras.models.load_model(MODEL_PATH)

# print("Model loaded successfully!")

# # Display model information
# print("\nModel Summary:")
# model.summary()

# # Display all layers
# print("\nLayer Names:")

# for layer in model.layers:
#     print(layer.name, layer.output.shape if hasattr(layer.output, "shape") else "")

# print("\nClasses:")
# print(class_names)

import tensorflow as tf
import numpy as np
import json
import os

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from io import BytesIO

# Flask setup
app = Flask(__name__)
CORS(app)

# File paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "SteelSight.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

# Load model and classes once
print("Loading SteelSight...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

print("SteelSight is ready!")


# Prediction endpoint
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        file = request.files["image"]

        # Read and resize image
        image = Image.open(file).convert("RGB")
        image = image.resize((200, 200))

        # Convert image to NumPy array
        image_array = np.array(image)

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

        # Model prediction
        predictions = model.predict(image_array, verbose=0)[0]

        # Find highest probability
        predicted_index = int(np.argmax(predictions))

        result = {
            "defect": class_names[predicted_index],
            "confidence": float(predictions[predicted_index] * 100)
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Start server
if __name__ == "__main__":
    app.run(debug=False, port=5000)
