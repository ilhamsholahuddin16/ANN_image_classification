import tkinter as tk
from tkinter import filedialog
from tkinter import Label
from PIL import Image, ImageTk
import numpy as np
import cv2
import joblib
from tensorflow.keras.models import load_model
from skimage.feature import hog, graycomatrix, graycoprops

# LOAD MODEL & PREPROCESSOR
model = load_model("saved_model.h5")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# FEATURE EXTRACTION FUNCTIONS
def extract_color_features(img):
    mean = np.mean(img, axis=(0, 1))
    std = np.std(img, axis=(0, 1))
    return np.concatenate([mean, std])

def extract_glcm_features(gray):
    glcm = graycomatrix(gray, [1], [0], symmetric=True, normed=True, levels=256)
    return [
        graycoprops(glcm, 'contrast')[0, 0],
        graycoprops(glcm, 'correlation')[0, 0],
        graycoprops(glcm, 'energy')[0, 0],
        graycoprops(glcm, 'homogeneity')[0, 0],
    ]

def extract_edge_features(gray):
    edges = cv2.Canny(gray, 100, 200)
    return [np.sum(edges > 0) / edges.size]

def extract_hog_features(gray):
    features, _ = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),     
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=True
    )
    return features

# PREDICT FUNCTION
def predict_image(path):
    img = cv2.imread(path)
    img_resized = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    color = extract_color_features(img_resized)
    glcm = extract_glcm_features(gray)
    edge = extract_edge_features(gray)
    hog_f = extract_hog_features(gray)

    raw = np.concatenate([color, glcm, edge, hog_f]).reshape(1, -1)

    scaled = scaler.transform(raw)
    reduced = pca.transform(scaled)

    pred = model.predict(reduced)
    idx = np.argmax(pred)
    class_name = label_encoder.inverse_transform([idx])[0]
    conf = float(np.max(pred))

    return class_name, conf, img_resized

# GUI TKINTER=
window = tk.Tk()
window.title("ANN Image Classifier")
window.geometry("600x500")

label_text = Label(window, text="Upload gambar klasifikasi", font=("Arial", 16))
label_text.pack(pady=20)

image_label = Label(window)
image_label.pack()

result_label = Label(window, text="", font=("Arial", 14))
result_label.pack(pady=10)

def upload_image():
    file_path = filedialog.askopenfilename()
    if not file_path:
        return

    pred, conf, img = predict_image(file_path)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img_rgb)
    img_tk = ImageTk.PhotoImage(img_pil)

    image_label.configure(image=img_tk)
    image_label.image = img_tk

    result_label.config(text=f"Prediksi: {pred} (Confidence: {conf:.3f})")

button = tk.Button(window, text="Upload Gambar", command=upload_image, font=("Arial", 14))
button.pack(pady=20)

window.mainloop()