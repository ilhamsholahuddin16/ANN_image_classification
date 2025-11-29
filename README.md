# Klasifikasi Gambar dengan Artificial Neural Network (ANN)

**Nama:** Ilham Sholahuddin
**NIM:** 231011403034
**Tugas:** Implementasi Artificial Neural Network (ANN)

## Deskripsi Project

Project ini mengimplementasikan Artificial Neural Network (ANN) untuk klasifikasi gambar biner antara dua kategori: **mobil** dan **trains**. Model dibangun menggunakan TensorFlow/Keras dengan arsitektur Deep Neural Network yang memanfaatkan teknik regularisasi untuk mencegah overfitting.

## Dataset

- **File Dataset:** `fitur_dataset.csv`
- **Jumlah Sampel:** 1,538 gambar
- **Jumlah Fitur:** 300 fitur (sudah diekstrak dari gambar)
- **Kelas:**
  - mobil
  - trains
- **Format:** CSV dengan kolom `filename`, `label`, dan 300 kolom fitur (f1-f300)

## Arsitektur Model

Model ANN yang digunakan memiliki arsitektur sebagai berikut:

```
┌─────────────────────────────┬────────────────┬─────────────┐
│ Layer (type)                │ Output Shape   │ Param #     │
├─────────────────────────────┼────────────────┼─────────────┤
│ Dense (256 neurons, ReLU)   │ (None, 256)    │ 77,056      │
│ Dropout (0.3)               │ (None, 256)    │ 0           │
│ Dense (128 neurons, ReLU)   │ (None, 128)    │ 32,896      │
│ Dropout (0.3)               │ (None, 128)    │ 0           │
│ Dense (64 neurons, ReLU)    │ (None, 64)     │ 8,256       │
│ Dense (2 neurons, Softmax)  │ (None, 2)      │ 130         │
└─────────────────────────────┴────────────────┴─────────────┘
```

**Total Parameters:** 118,338 (462.26 KB)

### Komponen Utama:
- **Input Layer:** 300 fitur dari dataset
- **Hidden Layer 1:** 256 neurons dengan aktivasi ReLU + Dropout 30%
- **Hidden Layer 2:** 128 neurons dengan aktivasi ReLU + Dropout 30%
- **Hidden Layer 3:** 64 neurons dengan aktivasi ReLU
- **Output Layer:** 2 neurons dengan aktivasi Softmax untuk klasifikasi biner

## Konfigurasi Training

### Hyperparameters
- **Optimizer:** Adam
- **Loss Function:** Categorical Crossentropy
- **Metrics:** Accuracy
- **Batch Size:** 32
- **Max Epochs:** 100
- **Validation Split:** 20% dari training data
- **Test Split:** 20% dari total data

### Callbacks
1. **EarlyStopping**
   - Monitor: `val_loss`
   - Patience: 10 epochs
   - Restore best weights: True

2. **ModelCheckpoint**
   - Monitor: `val_loss`
   - Save best only: True
   - Filename: `ann_model_best.h5`

3. **ReduceLROnPlateau**
   - Monitor: `val_loss`
   - Factor: 0.5
   - Patience: 5 epochs
   - Min LR: 1e-6

## Hasil Training

- **Validation Accuracy:** ~95%
- **Total Epochs:** 20 (Early stopping pada epoch 20)
- **Best Model:** Disimpan pada epoch 10 dengan val_loss: 0.18457

## Struktur File

```
Ilham_Sholahuddin_231011403034/
│
├── fitur_dataset.csv                    # Dataset dengan fitur gambar
├── Model_Klasifikasi__Gambar_ANN.ipynb  # Jupyter Notebook
├── model_klasifikasi__gambar_ann.py     # Script Python
├── model/
│   ├── saved_model.h5                   # Model terlatih (final)
│   ├── ann_model_best.h5                # Model terbaik dari checkpoint
│   ├── label_encoder.pkl                # LabelEncoder untuk mapping label
│   ├── scaler.pkl                       # Scaler untuk normalisasi
│   ├── pca.pkl                          # PCA transformer
│   └── model.py                         # Script model untuk uji coba klasifikasi
└── README.md                            # Dokumentasi project
```

## Dependencies

```python
numpy
pandas
matplotlib
seaborn
tensorflow
scikit-learn
joblib
```

### Instalasi
```bash
pip install numpy pandas matplotlib seaborn tensorflow scikit-learn joblib
```

## Cara Menggunakan

### 1. Training Model (Jupyter Notebook)
```bash
jupyter notebook Model_Klasifikasi__Gambar_ANN.ipynb
```

### 2. Training Model (Python Script)
```bash
python model_klasifikasi__gambar_ann.py
```

### 3. Load Model untuk Prediksi
```python
import tensorflow as tf
import joblib
import numpy as np

# Load model dan label encoder
model = tf.keras.models.load_model('model/saved_model.h5')
label_encoder = joblib.load('model/label_encoder.pkl')

# Prediksi untuk sampel baru
# X_new harus memiliki shape (n_samples, 300)
predictions = model.predict(X_new)
predicted_classes = np.argmax(predictions, axis=1)
predicted_labels = label_encoder.inverse_transform(predicted_classes)

print(f"Prediksi: {predicted_labels}")
print(f"Probabilitas: {predictions}")
```

## Evaluasi Model

Model dievaluasi menggunakan:
- **Accuracy Score**
- **Classification Report** (Precision, Recall, F1-Score)
- **Confusion Matrix**

### Visualisasi
Project ini menyediakan visualisasi untuk:
1. Training & Validation Accuracy per epoch
2. Training & Validation Loss per epoch
3. Confusion Matrix untuk hasil prediksi

## Fitur Utama

1. **Regularisasi dengan Dropout:** Mencegah overfitting dengan dropout rate 30%
2. **Early Stopping:** Otomatis berhenti training jika tidak ada peningkatan
3. **Learning Rate Scheduling:** Mengurangi learning rate secara adaptif
4. **Model Checkpointing:** Menyimpan model terbaik selama training
5. **Stratified Split:** Mempertahankan proporsi kelas saat split data

## Catatan

- Model disimpan dalam format HDF5 (`.h5`)
- Dataset sudah dalam bentuk fitur terekstrak, tidak perlu preprocessing gambar
- Model dapat langsung digunakan untuk prediksi setelah training
- Label encoder disimpan terpisah untuk mapping kembali hasil prediksi

## Lisensi

Project ini dibuat untuk keperluan akademik.

## Kontak

**Ilham Sholahuddin**
NIM: 231011403034
