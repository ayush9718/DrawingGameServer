from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import base64
import io
from PIL import Image
import os
from categories import categories

app = Flask(__name__)
CORS(app)

try:
    model = tf.keras.models.load_model("model/quickdraw_model_drive.h5")
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route("/")
def home():
    return "Flask server is running!"

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model is not loaded"}), 500
        
    try:
        data = request.get_json()
        image_b64 = data.get("imageData")
        target_category = data.get("targetCategory")

        # Decode Base64 and get NumPy array
        image_bytes = base64.b64decode(image_b64.split(",")[1])
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
        canvas = Image.new("RGBA", pil_image.size, (255, 255, 255, 255))
        combined_image = Image.alpha_composite(canvas, pil_image).convert("L")
        image = np.array(combined_image)

        # Now 'image' is a 2D NumPy array //  black drawing (0) on white background (255)

        # Thresholding
        _ , thresh_image = cv2.threshold(image, 254, 255, cv2.THRESH_BINARY)
        
        # Invert Colors 
        inverted_image = 255 - thresh_image

        # Thickens the lines
        kernel = np.ones((2,2), np.uint8)
        dilated_image = cv2.dilate(inverted_image, kernel, iterations=1)

        # Find Bounding Box and Crop
        coords = cv2.findNonZero(dilated_image)
        if coords is None:
            # Handle empty canvas
            return jsonify({"error": "No drawing found"}), 400
        x, y, w, h = cv2.boundingRect(coords)        
        cropped_image = dilated_image[y:y+h, x:x+w]

        # Pad to a Square 
        max_dim = max(w, h)
        square_canvas = np.zeros((max_dim, max_dim), dtype=np.uint8)
        x_offset = (max_dim - w) // 2
        y_offset = (max_dim - h) // 2
        square_canvas[y_offset:y_offset+h, x_offset:x_offset+w] = cropped_image

        # Resize
        final_image = cv2.resize(square_canvas, (28, 28), interpolation=cv2.INTER_AREA)

        # Normalize and Reshape
        normalized_image = final_image.astype(np.float32) / 255.0        
        img_array = np.expand_dims(normalized_image, axis=(0, -1)) 

       # Predict
        pred = model.predict(img_array)[0]
        
        results = []
        target_index = -1 
        if target_category:
            try:
                target_index = categories.index(target_category)
                target_prob = float(pred[target_index])
                results.append({
                    "label": target_category,
                    "prob": target_prob
                })
            except ValueError:
                print(f"Warning: Target category '{target_category}' not found in categories list.")
        top_indices = pred.argsort()[-10:][::-1]
        for i in top_indices:
            if len(results) >= 10:
                break
            if i != target_index:
                results.append({
                    "label": categories[i], 
                    "prob": float(pred[i])
                })
        
        return jsonify({"predictions": results})

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 4000))
    app.run(host="0.0.0.0", port=port)