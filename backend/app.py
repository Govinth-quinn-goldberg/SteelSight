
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

# import tensorflow as tf
# import numpy as np
# import json
# import os

# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from PIL import Image
# from io import BytesIO

# # Flask setup
# app = Flask(__name__)
# CORS(app)

# # File paths
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# MODEL_PATH = os.path.join(BASE_DIR, "SteelSight.keras")
# CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

# # Load model and classes once
# print("Loading SteelSight...")

# model = tf.keras.models.load_model(MODEL_PATH)

# with open(CLASS_PATH, "r") as file:
#     class_names = json.load(file)

# print("SteelSight is ready!")


# # Prediction endpoint
# @app.route("/predict", methods=["POST"])
# def predict():

#     if "image" not in request.files:
#         return jsonify({"error": "No image uploaded"}), 400

#     try:
#         file = request.files["image"]

#         # Read and resize image
#         image = Image.open(file).convert("RGB")
#         image = image.resize((200, 200))

#         # Convert image to NumPy array
#         image_array = np.array(image)

#         # Add batch dimension
#         image_array = np.expand_dims(image_array, axis=0)

#         # Model prediction
#         predictions = model.predict(image_array, verbose=0)[0]

#         # Find highest probability
#         predicted_index = int(np.argmax(predictions))

#         result = {
#             "defect": class_names[predicted_index],
#             "confidence": float(predictions[predicted_index] * 100)
#         }

#         return jsonify(result)

#     except Exception as e:
#         return jsonify({"error": str(e)}), 500


# # Start server
# if __name__ == "__main__":
#     app.run(debug=False, port=5000)

import tensorflow as tf
import numpy as np
import json
import os
import cv2
import base64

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

# Load model and classes
print("Loading SteelSight...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

# Build the model's input/output graph
dummy_input = tf.zeros((1, 200, 200, 3))
model(dummy_input)


# Build Grad-CAM model manually
grad_input = tf.keras.Input(shape=(200, 200, 3))

x = grad_input
conv_outputs = None

for layer in model.layers:
    x = layer(x)

    if layer.name == "conv2d_8":
        conv_outputs = x

predictions = x
if conv_outputs is None:
    raise ValueError("Could not find conv2d_8 layer!")

grad_model = tf.keras.Model(
    inputs=grad_input,
    outputs=[conv_outputs, predictions]
)

print("Grad-CAM model ready!")

print("SteelSight is ready!")


# Convert image to Base64
def encode_image(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")

    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# Prediction endpoint
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        file = request.files["image"]

        # Read image
        image = Image.open(file).convert("RGB")
        image = image.resize((200, 200))

        image_array = np.array(image)
        input_array = np.expand_dims(image_array, axis=0)

        # Grad-CAM calculations
        with tf.GradientTape() as tape:

            conv_outputs, predictions = grad_model(input_array)

            predicted_index = tf.argmax(predictions[0])

            class_score = predictions[:, predicted_index]

        # Calculate gradients
        gradients = tape.gradient(class_score, conv_outputs)

        # Average gradients
        pooled_gradients = tf.reduce_mean(
            gradients, axis=(0, 1, 2)
        )

        # Weight feature maps
        conv_outputs = conv_outputs[0]

        heatmap = tf.reduce_sum(
            conv_outputs * pooled_gradients,
            axis=-1
        )

        # Keep positive values
        heatmap = tf.maximum(heatmap, 0)

        # Normalize heatmap
        heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

        heatmap = heatmap.numpy()

        # Resize heatmap
        heatmap = cv2.resize(heatmap, (200, 200))

        # Convert to colored heatmap
        heatmap = np.uint8(255 * heatmap)

        heatmap = cv2.applyColorMap(
            heatmap, cv2.COLORMAP_JET
        )

        heatmap = cv2.cvtColor(
            heatmap, cv2.COLOR_BGR2RGB
        )

        # Overlay heatmap on original image
        original = np.array(image)

        overlay = cv2.addWeighted(
            original, 0.6,
            heatmap, 0.4,
            0
        )

        # Prediction result
        predictions = predictions.numpy()[0]

        result = {
            "defect": class_names[int(predicted_index)],
            "confidence": float(predictions[int(predicted_index)] * 100),
            "gradcam": encode_image(overlay)
        }

        return jsonify(result)

    except Exception as e:
        print("Prediction error:", e)
        return jsonify({"error": str(e)}), 500


# Start server
if __name__ == "__main__":
    app.run(debug=False, port=5000)