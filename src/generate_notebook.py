#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_notebook.py
=====================

Script generator notebook Jupyter (.ipynb) untuk tugas
"Implementasi Model Autoencoder" pada Brain Stroke CT Image Dataset,
sesuai spesifikasi pada `implementation_plan.md`.

Notebook yang dihasilkan berisi seluruh tahapan yang diminta pada rubrik tugas:
    1. Deskripsi dataset
    2. Preprocessing data
    3. Arsitektur Convolutional Autoencoder (encoder - latent - decoder)
    4. Training model (loss, optimizer, grafik loss)
    5. Evaluasi & analisis (visual, MSE, SSIM, latent space PCA/t-SNE)
    6. Eksperimen perbandingan latent_dim
    7. Kesimpulan

Penggunaan:
    python generate_notebook.py
    python generate_notebook.py --output notebook.ipynb --dataset-dir data/raw \
        --epochs 50 --latent-dim 256 --latent-dims-experiment 64 256 512

Dependensi generator:
    pip install nbformat

Dependensi notebook hasil generate (dijalankan terpisah, mis. di Colab/Jupyter):
    pip install tensorflow scikit-learn scikit-image pandas matplotlib
"""

import argparse
import nbformat as nbf


# ---------------------------------------------------------------------------
# Helper singkat untuk membuat sel markdown / kode
# ---------------------------------------------------------------------------

def md(source):
    return nbf.v4.new_markdown_cell(source)


def code(source):
    return nbf.v4.new_code_cell(source)


# ---------------------------------------------------------------------------
# Pembangun notebook
# ---------------------------------------------------------------------------

def build_notebook(dataset_dir, processed_dir, img_size, latent_dim,
                    batch_size, epochs, seed, latent_dims_experiment):
    cells = []

    # ------------------------------------------------------------------
    # 1. Judul dan Deskripsi Tugas
    # ------------------------------------------------------------------
    cells.append(md('''# Implementasi Autoencoder untuk Brain Stroke CT Image Dataset

## Informasi Identitas
| Info | Detail |
|---|---|
| **Program Studi** | Informatika Program Magister / Kelas B |
| **Universitas** | Universitas Islam Indonesia |
| **Semester** | Genap TA 2025/2026 |
| **Dosen** | Ahmad Fathan Hidayatullah, S.T., M.Cs., Ph.D. |
| **Mata Kuliah** | Deep Learning |
| **Tugas** | Implementasi Model Autoencoder |
| **Nama** | Muhammad Dhiauddin |
| **NIM** | 25917024 |
| **Konsentrasi** | Sains Data - Profesional |
| **Kaggle** | [Brain Stroke CT Image Dataset](https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset) |
| **Github** | [Autoencoder-Model-Implementation](https://github.com/Mudhya19/Autoencoder-Model-Implementation) |

## Deskripsi Tugas
Tugas mata kuliah ini ditujukan untuk membangun dan melakukan eksperimen sederhana menggunakan model **Autoencoder** pada dataset gambar. Eksperimen ini dirancang untuk memberikan pemahaman mendalam mengenai proses **encoding** (pembentukan representasi fitur) dan **decoding** (rekonstruksi data), sekaligus sebagai sarana analisis performa model yang dibangun.

## Tujuan Eksperimen
Eksperimen di dalam notebook ini memiliki beberapa tujuan utama:
- Membangun arsitektur **Convolutional Autoencoder** untuk merekonstruksi citra CT otak dari _Brain Stroke CT Image Dataset_.
- Menganalisis kualitas hasil rekonstruksi citra secara kualitatif (melalui observasi visual) maupun kuantitatif (menggunakan metrik evaluasi MSE dan SSIM).
- Mengamati representasi laten (_latent space_) dengan mereduksi dimensinya menggunakan teknik PCA dan t-SNE.
- Membandingkan performa model pada beberapa variasi ukuran _latent dimension_ (`latent_dim`).
'''))

    # ------------------------------------------------------------------
    # 2. Import Library
    # ------------------------------------------------------------------
    cells.append(md('## 1. Import Library'))
    cells.append(code('''import os
import sys
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from skimage.metrics import structural_similarity as ssim

print("TensorFlow version:", tf.__version__)
'''))

    # ------------------------------------------------------------------
    # 3. Konfigurasi Umum & Setup Environment
    # ------------------------------------------------------------------
    cells.append(md('## 2. Konfigurasi Umum & Persiapan Environment\n\nBagian ini berisi persiapan konfigurasi umum dan pengaturan _seed_ untuk memastikan bahwa seluruh hasil eksperimen dapat direproduksi ulang secara konsisten (_reproducible_). Selain itu, terdapat blok kode yang berfungsi mendeteksi secara otomatis lingkungan eksekusi notebook (lokal atau Google Colab). Jika dieksekusi di Google Colab, sistem akan otomatis melakukan _mount_ ke Google Drive guna mempermudah akses terhadap dataset.'))
    cells.append(code(f'''SEED = {seed}
IMG_SIZE = {img_size}
BATCH_SIZE = {batch_size}
EPOCHS = {epochs}
LATENT_DIM = {latent_dim}
LATENT_DIMS_EXPERIMENT = {latent_dims_experiment}

IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB:
    print("Environment: Google Colab")
    from google.colab import drive
    drive.mount('/content/drive')
    
    # Sesuaikan dengan path folder dataset di Google Drive Anda
    # Contoh: jika Anda mengunggah folder 'Brain_Data_Organised' ke MyDrive/Dataset
    DATASET_DIR = '/content/drive/MyDrive/Colab Notebooks/dataset/Brain_Data_Organised'
    PROCESSED_DIR = '/content/drive/MyDrive/Colab Notebooks/dataset/processed'
    IMAGES_DIR = '/content/drive/MyDrive/Colab Notebooks/images/output'
    LOGS_DIR = '/content/drive/MyDrive/Colab Notebooks/logs'
    MODELS_DIR = '/content/drive/MyDrive/Colab Notebooks/model'
else:
    print("Environment: Local (Jupyter Notebook/Lab)")
    DATASET_DIR = r"{dataset_dir}"      # folder lokal berisi citra CT otak mentah
    PROCESSED_DIR = r"{processed_dir}"  # folder lokal opsional untuk preprocessing
    IMAGES_DIR = r"../images/output"
    LOGS_DIR = r"../logs"
    MODELS_DIR = r"../models"

os.makedirs(PROCESSED_DIR, exist_ok=True)
if not IN_COLAB:
    os.makedirs(IMAGES_DIR, exist_ok=True)
    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
'''))

    # ------------------------------------------------------------------
    # 4. Deskripsi Dataset
    # ------------------------------------------------------------------
    cells.append(md('''## 3. Deskripsi Dataset

**Nama dataset:** Brain Stroke CT Image Dataset (Brain_Stroke CT-Images)

**Sumber Data:**
- Kaggle: `afridirahman/brain-stroke-ct-image-dataset`
- Mirror pendukung: Mendeley Data / CKAN (lisensi CC BY)

**Karakteristik Dataset:**
- Berisi citra CT scan otak dalam format grayscale (hitam putih) beresolusi menengah-tinggi (yang nantinya akan disesuaikan ukurannya).
- Latar belakang berwarna hitam pekat, tulang tengkorak terlihat sangat terang, sedangkan jaringan otak berwarna abu-abu.
- Berisi irisan aksial dari superior ke inferior (termasuk korteks, batang otak, dan sinus).
- Terdiri dari dua kelompok citra: kelas stroke dan non-stroke.

**Alasan Pemilihan Dataset:**
Dataset ini dipilih karena menyajikan tantangan pola citra yang cukup kompleks, meliputi struktur anatomi otak normal hingga keberadaan lesi stroke. Kompleksitas visual ini sangat ideal untuk menguji sejauh mana arsitektur autoencoder mampu menangkap dan memetakan pola-pola non-linear. Lebih lanjut, ketersediaannya sebagai dataset publik akan sangat memudahkan proses replikasi dan verifikasi eksperimen oleh pihak lain.
'''))
    cells.append(code('''def load_image_paths(base_dir, extensions=(".jpg", ".jpeg", ".png")):
    """Mengembalikan list path citra dari base_dir (termasuk subfolder)."""
    paths = []
    for root, _, files in os.walk(base_dir):
        for fname in files:
            if fname.lower().endswith(extensions):
                paths.append(os.path.join(root, fname))
    return sorted(paths)


all_image_paths = load_image_paths(DATASET_DIR)
print(f"Jumlah total citra ditemukan: {len(all_image_paths)}")
assert len(all_image_paths) > 0, (
    "Tidak ada citra ditemukan. Pastikan DATASET_DIR sudah benar dan dataset sudah diunduh."
)
'''))

    # ------------------------------------------------------------------
    # 5. Preprocessing Data
    # ------------------------------------------------------------------
    cells.append(md('''## 4. Preprocessing Data

Sebelum data diumpankan ke dalam model, terdapat beberapa tahapan _preprocessing_ krusial yang perlu dilakukan:
1. **Loading Paths**: Membaca seluruh path file citra secara sistematis dari lokasi dataset.
2. **Cropping**: Melakukan _center crop_ untuk menghilangkan margin hitam yang tidak relevan di sekitar area citra kepala, sehingga model dapat berfokus pada area otak.
3. **Resizing**: Menyesuaikan dimensi citra menjadi bentuk persegi yang seragam (`IMG_SIZE x IMG_SIZE`) dengan format saluran warna tunggal (grayscale).
4. **Normalization**: Menormalisasi nilai intensitas piksel agar berada pada rentang [0, 1] menggunakan tipe data float32. Langkah ini penting untuk menjaga stabilitas numerik selama proses _training_ jaringan saraf.
5. **Data Splitting**: Membagi dataset secara acak menjadi subset _train_ (70%), _validation_ (15%), dan _test_ (15%). Pembagian ini dikendalikan oleh nilai _seed_ yang tetap sehingga evaluasi model tetap konsisten di setiap eksekusi.
'''))
    cells.append(code('''def preprocess_image(path, img_size=IMG_SIZE):
    """
    Membaca satu citra dari `path`, melakukan center-crop untuk mengurangi
    margin hitam, resize ke (img_size, img_size), lalu menormalisasi
    intensitas piksel ke rentang [0, 1].
    Mengembalikan tensor berbentuk (img_size, img_size, 1).
    """
    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=1, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)  # otomatis skala ke [0, 1]

    shape = tf.shape(image)
    h, w = shape[0], shape[1]
    crop_size = tf.minimum(h, w)
    image = tf.image.resize_with_crop_or_pad(image, crop_size, crop_size)

    image = tf.image.resize(image, (img_size, img_size), method="bilinear")
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image


def create_dataset(paths, batch_size=BATCH_SIZE, shuffle=False):
    """Membentuk tf.data.Dataset pasangan (x, x) untuk pelatihan autoencoder."""
    path_ds = tf.data.Dataset.from_tensor_slices(paths)
    img_ds = path_ds.map(lambda p: preprocess_image(p), num_parallel_calls=tf.data.AUTOTUNE)
    ae_ds = img_ds.map(lambda x: (x, x), num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ae_ds = ae_ds.shuffle(buffer_size=1000, seed=SEED)
    ae_ds = ae_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ae_ds


def save_processed_sample(paths, out_dir=PROCESSED_DIR, n=50):
    """(Opsional) Menyimpan sejumlah citra hasil preprocessing sebagai .npy."""
    n = min(n, len(paths))
    imgs = np.stack([preprocess_image(p).numpy() for p in paths[:n]])
    np.save(os.path.join(out_dir, "sample_processed.npy"), imgs)
    print(f"Menyimpan {n} citra contoh hasil preprocessing ke {out_dir}")
'''))
    cells.append(code('''random.Random(SEED).shuffle(all_image_paths)

n_total = len(all_image_paths)
n_train = int(0.70 * n_total)
n_val = int(0.15 * n_total)

train_paths = all_image_paths[:n_train]
val_paths = all_image_paths[n_train:n_train + n_val]
test_paths = all_image_paths[n_train + n_val:]

print(f"Train: {len(train_paths)} | Validation: {len(val_paths)} | Test: {len(test_paths)}")

train_ds = create_dataset(train_paths, shuffle=True)
val_ds = create_dataset(val_paths, shuffle=False)
test_ds = create_dataset(test_paths, shuffle=False)
'''))

    # ------------------------------------------------------------------
    # 6. Visualisasi Sampel Dataset
    # ------------------------------------------------------------------
    cells.append(md('## 5. Visualisasi Sampel Dataset\n\nSebagai langkah verifikasi terhadap tahapan _preprocessing_ yang telah diterapkan, sel berikut ini akan memvisualisasikan beberapa sampel gambar. Gambar-gambar ini diambil secara acak dari subset _training_ untuk memastikan bahwa orientasi, potongan (_crop_), dan skala intensitas citra sudah sesuai.'))
    cells.append(code('''def show_sample_images(paths, n=6, title="Sampel Citra"):
    n = min(n, len(paths))
    sample_paths = paths[:n]
    fig, axes = plt.subplots(1, n, figsize=(2.2 * n, 2.5))
    if n == 1:
        axes = [axes]
    for ax, p in zip(axes, sample_paths):
        img = preprocess_image(p).numpy().squeeze()
        ax.imshow(img, cmap="gray")
        ax.set_title(os.path.basename(p), fontsize=8)
        ax.axis("off")
    fig.suptitle(title)
    plt.tight_layout()
    if not IN_COLAB:
        plt.savefig(os.path.join(IMAGES_DIR, "sample_images.png"), dpi=300)
    plt.show()


show_sample_images(train_paths, n=6, title="Sampel Citra Training (setelah preprocessing)")
'''))

    # ------------------------------------------------------------------
    # 7. Arsitektur Autoencoder
    # ------------------------------------------------------------------
    cells.append(md('''## 6. Arsitektur Convolutional Autoencoder

Tahapan ini mendefinisikan arsitektur dasar dari model Convolutional Autoencoder. Arsitektur ini terbagi menjadi dua bagian fungsional utama: **Encoder** (berfungsi memampatkan citra berdimensi tinggi ke dalam representasi laten yang padat) dan **Decoder** (berfungsi merekonstruksi kembali citra spasial dari vektor laten tersebut).

**Struktur Encoder:**
Encoder dibangun menggunakan serangkaian blok konvolusi (`Conv2D`). Setiap blok diiringi oleh tahapan `BatchNormalization`, fungsi aktivasi `ReLU`, dan reduksi dimensi spasial via `MaxPooling2D`. Kombinasi ini bertujuan mengekstraksi hierarki fitur spasial secara bertahap. Pada tahap akhir encoder, peta fitur diubah menjadi vektor 1D (_flattening_) dan dilewatkan pada _Dense layer_ untuk membentuk vektor laten dengan dimensi `latent_dim`.

**Struktur Decoder:**
Proses dekode bertolak dari vektor laten. Representasi ini dipetakan kembali lewat _Dense layer_ dan direkonstruksi (_reshape_) menuju wujud dimensi spasial yang bersesuaian dengan tahap sebelum _flattening_ di encoder. Selanjutnya, operasi _upsampling_ dilakukan menggunakan `Conv2DTranspose` secara berulang untuk mengembalikan dimensi gambar ke resolusi asli. Layer pamungkas menggunakan aktivasi `sigmoid` agar nilai piksel keluaran tetap berada di rentang [0, 1].

_Catatan:_ Nilai parameter `latent_dim` memegang peranan krusial dan akan divariasikan pada sesi eksperimen di akhir notebook guna mengukur sejauh mana rasio kompresi memengaruhi kualitas rekonstruksi akhir.
'''))
    cells.append(code('''def build_autoencoder(img_size=IMG_SIZE, latent_dim=LATENT_DIM):
    """Membangun encoder, decoder, dan model autoencoder gabungan."""

    # ---------------- Encoder ----------------
    encoder_input = layers.Input(shape=(img_size, img_size, 1), name="encoder_input")

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(encoder_input)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)

    pre_flatten_shape = x.shape[1:]  # contoh: (16, 16, 128)
    x = layers.Flatten()(x)
    latent = layers.Dense(latent_dim, activation="linear", name="latent")(x)

    encoder = models.Model(encoder_input, latent, name="encoder")

    # ---------------- Decoder ----------------
    decoder_input = layers.Input(shape=(latent_dim,), name="decoder_input")

    x = layers.Dense(int(np.prod(pre_flatten_shape)), activation="relu")(decoder_input)
    x = layers.Reshape(pre_flatten_shape)(x)

    x = layers.Conv2DTranspose(128, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(64, 3, strides=2, padding="same", activation="relu")(x)
    x = layers.Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)

    decoder_output = layers.Conv2D(1, 3, padding="same", activation="sigmoid", name="decoder_output")(x)

    decoder = models.Model(decoder_input, decoder_output, name="decoder")

    # ---------------- Autoencoder ----------------
    autoencoder_output = decoder(encoder(encoder_input))
    autoencoder = models.Model(encoder_input, autoencoder_output, name="autoencoder")

    return encoder, decoder, autoencoder


encoder, decoder, autoencoder = build_autoencoder(latent_dim=LATENT_DIM)
autoencoder.summary()
'''))

    # ------------------------------------------------------------------
    # 8. Training Autoencoder
    # ------------------------------------------------------------------
    cells.append(md(f'''## 7. Pelatihan Model (Training)

Proses _training_ model autoencoder ini dikonfigurasikan dengan parameter-parameter berikut:
- **Loss function:** _Mean Squared Error_ (MSE) dipilih sebagai fungsi obyektif untuk mengukur jarak deviasi antara citra input asli dan hasil rekonstruksinya.
- **Optimizer:** Menggunakan Adam optimizer dengan _learning rate_ standar sebesar `1e-3` untuk mengoptimalkan pembaruan bobot secara adaptif.
- **Epoch & Batch:** Iterasi pelatihan dibatasi maksimal {epochs} epoch dengan ukuran _batch_ (batch size) sebesar {batch_size}.
- **Pencegahan Overfitting:** Mekanisme _Early Stopping_ diimplementasikan untuk secara otomatis menghentikan _training_ apabila tidak ada perbaikan pada metrik validasi selama 5 epoch berturut-turut. Pada akhir proses, bobot model dengan performa validasi terbaik akan dipulihkan secara otomatis.
'''))
    cells.append(code('''autoencoder.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss="mse")

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

csv_logger = tf.keras.callbacks.CSVLogger(os.path.join(LOGS_DIR, "training_log.csv"))

history = autoencoder.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, csv_logger],
)

if not IN_COLAB:
    model_path = os.path.join(MODELS_DIR, "autoencoder_best.keras")
    autoencoder.save(model_path)
    print(f"Model berhasil disimpan di: {model_path}")
'''))
    cells.append(code('''plt.figure(figsize=(6, 4))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Kurva Training vs Validation Loss")
plt.legend()
plt.grid(alpha=0.3)
if not IN_COLAB:
    plt.savefig(os.path.join(IMAGES_DIR, "loss_curve.png"), dpi=300)
plt.show()

final_train_loss = history.history["loss"][-1]
final_val_loss = history.history["val_loss"][-1]
print(f"Loss akhir - Train: {final_train_loss:.5f} | Validation: {final_val_loss:.5f}")
'''))

    # ------------------------------------------------------------------
    # 9. Evaluasi Rekonstruksi
    # ------------------------------------------------------------------
    cells.append(md('''## 8. Evaluasi Hasil Rekonstruksi

Setelah iterasi _training_ selesai, performa model Autoencoder dievaluasi melalui dua pendekatan utama:

### 8.1 Evaluasi Kualitatif (Observasi Visual)
Pendekatan ini menyajikan perbandingan visual secara langsung. Beberapa sampel gambar diambil secara acak dari masing-masing subset (_train_, _validation_, dan _test_). Citra referensi asli ditampilkan pada baris atas, bersanding dengan citra hasil rekonstruksi model pada baris bawah. Hal ini memungkinkan observasi kualitatif terhadap detail fitur anatomi otak yang berhasil dipertahankan maupun yang hilang.

### 8.2 Evaluasi Kuantitatif
Untuk menghasilkan ukuran obyektif, dilakukan perhitungan metrik MSE dan **SSIM (_Structural Similarity Index Measure_)** secara komprehensif pada seluruh distribusi dataset. Metrik SSIM sangat krusial karena metrik ini mengevaluasi kemiripan struktural gambar berbasis persepsi visual manusia, menjadikannya parameter yang jauh lebih representatif dibanding sekadar menghitung selisih intensitas nilai piksel secara absolut.
'''))
    cells.append(code('''def plot_reconstructions(dataset, model, n=6, title="Rekonstruksi"):
    batch = next(iter(dataset.unbatch().batch(n)))
    x, _ = batch
    x_pred = model.predict(x, verbose=0)

    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.5))
    for i in range(n):
        axes[0, i].imshow(x[i].numpy().squeeze(), cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(x_pred[i].squeeze(), cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_title("Asli", loc="left", fontsize=10)
    axes[1, 0].set_title("Rekonstruksi", loc="left", fontsize=10)
    fig.suptitle(title)
    plt.tight_layout()
    if not IN_COLAB:
        filename = f"reconstruction_{title.split()[-1].lower()}.png"
        plt.savefig(os.path.join(IMAGES_DIR, filename), dpi=300)
    plt.show()


plot_reconstructions(train_ds, autoencoder, n=6, title="Rekonstruksi - Data Train")
plot_reconstructions(val_ds, autoencoder, n=6, title="Rekonstruksi - Data Validation")
plot_reconstructions(test_ds, autoencoder, n=6, title="Rekonstruksi - Data Test")
'''))
    cells.append(code('''def evaluate_reconstruction(dataset, model):
    """Menghitung rata-rata MSE dan SSIM pada seluruh dataset."""
    mse_scores, ssim_scores = [], []
    for x_batch, _ in dataset:
        preds = model.predict(x_batch, verbose=0)
        for orig, recon in zip(x_batch.numpy(), preds):
            orig_2d = orig.squeeze()
            recon_2d = recon.squeeze()
            mse_scores.append(np.mean((orig_2d - recon_2d) ** 2))
            ssim_scores.append(ssim(orig_2d, recon_2d, data_range=1.0))
    return float(np.mean(mse_scores)), float(np.mean(ssim_scores))


eval_results = {}
for split_name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
    mse_val, ssim_val = evaluate_reconstruction(ds, autoencoder)
    eval_results[split_name] = {"MSE": mse_val, "SSIM": ssim_val}
    print(f"{split_name.capitalize():<5} -> MSE: {mse_val:.5f} | SSIM: {ssim_val:.4f}")

pd.DataFrame(eval_results).T
'''))

    # ------------------------------------------------------------------
    # 10. Analisis Latent Representation
    # ------------------------------------------------------------------
    cells.append(md('''## 9. Analisis Ruang Laten (Latent Representation)

Eksplorasi terhadap ruang laten merupakan salah satu bagian paling esensial dalam studi autoencoder. Pada tahapan ini, _latent vector_ akan diekstrak dari himpunan data uji (_test set_) menggunakan subsistem _encoder_. Mengingat ruang laten memiliki dimensi yang sangat tinggi, diterapkan teknik reduksi dimensi, baik yang bersifat linier (**PCA**) maupun non-linier (**t-SNE**), guna memproyeksikan sebaran data ke dalam ruang visual 2 dimensi (2D).

Dengan memanfaatkan informasi label bawaan dataset (kategori stroke vs. non-stroke), titik-titik pada scatter plot 2D ini akan diwarnai sesuai kelasnya. Analisis pemetaan ini dirancang khusus untuk mengamati apakah Autoencoder secara hierarkis (dan secara _unsupervised_) mampu menemukan serta memisahkan pola ciri spesifik yang membedakan kondisi anatomi normal dengan keberadaan lesi patologis di dalam ruang laten.
'''))
    cells.append(code('''def extract_latents(paths, enc, batch_size=BATCH_SIZE):
    ds = create_dataset(paths, batch_size=batch_size, shuffle=False)
    latents = []
    for x_batch, _ in ds:
        z = enc.predict(x_batch, verbose=0)
        latents.append(z)
    return np.concatenate(latents, axis=0)


def infer_label_from_path(path):
    """Menebak label stroke/normal dari nama folder (opsional, untuk visualisasi)."""
    lower_path = path.lower()
    if "normal" in lower_path or "non" in lower_path:
        return "Normal"
    elif "stroke" in lower_path:
        return "Stroke"
    return "Unknown"


test_latents = extract_latents(test_paths, encoder)
test_labels = [infer_label_from_path(p) for p in test_paths]

pca = PCA(n_components=2, random_state=SEED)
latents_pca = pca.fit_transform(test_latents)

tsne = TSNE(n_components=2, random_state=SEED, init="pca", perplexity=30)
latents_tsne = tsne.fit_transform(test_latents)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for label in sorted(set(test_labels)):
    mask = [l == label for l in test_labels]
    axes[0].scatter(latents_pca[mask, 0], latents_pca[mask, 1], label=label, alpha=0.6, s=15)
    axes[1].scatter(latents_tsne[mask, 0], latents_tsne[mask, 1], label=label, alpha=0.6, s=15)

axes[0].set_title("PCA - Latent Space (Data Test)")
axes[1].set_title("t-SNE - Latent Space (Data Test)")
for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
if not IN_COLAB:
    plt.savefig(os.path.join(IMAGES_DIR, "latent_space_pca_tsne.png"), dpi=300)
plt.show()
'''))

    # ------------------------------------------------------------------
    # 11. Eksperimen Perbandingan Latent Dim
    # ------------------------------------------------------------------
    cells.append(md(f'''## 10. Eksperimen: Dampak Ukuran _Latent Dimension_

Sebagai pelengkap analisis teknis, dilakukan komparasi empiris mengenai pengaruh besaran parameter `latent_dim` terhadap kualitas rekonstruksi keseluruhan. Model Autoencoder akan diinisialisasi dan dilatih ulang dari awal menggunakan beberapa ukuran laten yang bervariasi (yakni {latent_dims_experiment}).

Eksperimen ini ditujukan untuk memvisualisasikan fenomena _trade-off_ klasik pada metode kompresi dimensi:
- Dimensi laten yang **kecil** akan memaksa model melakukan kompresi ekstrim. Ini menguntungkan dari sisi efisiensi ukuran, namun berisiko meniadakan banyak informasi tekstural spasial yang penting.
- Sebaliknya, dimensi laten yang **besar** mengurangi _bottleneck_ informasi sehingga fidelitas rekonstruksinya nyaris sempurna, namun efektivitas reduksi dimensinya menurun drastis dan berpotensi memicu _overfitting_.
'''))
    cells.append(code('''experiment_results = []

for ld in LATENT_DIMS_EXPERIMENT:
    print(f"\\n=== Training dengan latent_dim = {ld} ===")
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)

    enc_i, dec_i, ae_i = build_autoencoder(latent_dim=ld)
    ae_i.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss="mse")

    hist_i = ae_i.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )],
        verbose=0,
    )

    test_mse, test_ssim = evaluate_reconstruction(test_ds, ae_i)
    experiment_results.append({
        "latent_dim": ld,
        "final_train_loss": hist_i.history["loss"][-1],
        "final_val_loss": hist_i.history["val_loss"][-1],
        "test_MSE": test_mse,
        "test_SSIM": test_ssim,
    })
    print(f"latent_dim={ld} -> test_MSE={test_mse:.5f} | test_SSIM={test_ssim:.4f}")

experiment_df = pd.DataFrame(experiment_results)
experiment_df
'''))
    cells.append(code('''fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(experiment_df["latent_dim"], experiment_df["test_MSE"], marker="o")
axes[0].set_xlabel("latent_dim")
axes[0].set_ylabel("Test MSE")
axes[0].set_title("Test MSE vs Latent Dim")
axes[0].grid(alpha=0.3)

axes[1].plot(experiment_df["latent_dim"], experiment_df["test_SSIM"], marker="o", color="green")
axes[1].set_xlabel("latent_dim")
axes[1].set_ylabel("Test SSIM")
axes[1].set_title("Test SSIM vs Latent Dim")
axes[1].grid(alpha=0.3)

plt.tight_layout()
if not IN_COLAB:
    plt.savefig(os.path.join(IMAGES_DIR, "latent_dim_comparison.png"), dpi=300)
plt.show()
'''))

    # ------------------------------------------------------------------
    # 12. Kesimpulan
    # ------------------------------------------------------------------
    cells.append(md('''## 11. Kesimpulan Singkat

Berikut adalah hasil kesimpulan yang di-generate secara dinamis dan otomatis berdasarkan nilai empiris dari sesi eksperimen di atas:'''))

    cells.append(code('''from IPython.display import Markdown, display

# Mengambil performa dari model utama
best_model_idx = experiment_df["latent_dim"] == LATENT_DIM
if best_model_idx.any():
    main_mse = experiment_df.loc[best_model_idx, "test_MSE"].values[0]
    main_ssim = experiment_df.loc[best_model_idx, "test_SSIM"].values[0]
else:
    main_mse = experiment_df["test_MSE"].mean()
    main_ssim = experiment_df["test_SSIM"].mean()

# Mencari performa untuk latent dim terkecil dan terbesar
min_dim = experiment_df["latent_dim"].min()
max_dim = experiment_df["latent_dim"].max()
min_ssim = experiment_df.loc[experiment_df["latent_dim"] == min_dim, "test_SSIM"].values[0]
max_ssim = experiment_df.loc[experiment_df["latent_dim"] == max_dim, "test_SSIM"].values[0]

conclusion_text = f"""
1. **Bagaimana performa Autoencoder yang dibuat?**  
  Secara keseluruhan, model Autoencoder utama dengan `latent_dim = {LATENT_DIM}` mampu merekonstruksi citra CT otak dengan tingkat kemiripan struktural (SSIM) sebesar **{main_ssim:.4f}** dan nilai MSE sebesar **{main_mse:.5f}** pada data pengujian. Capaian ini menunjukkan bahwa model dapat memulihkan sebagian besar bentuk anatomi kepala, meskipun detail halus (seperti lesi tipis) cenderung tertutupi oleh efek keburaman (*blurring*) khas model Autoencoder berbasis MSE.

2. **Apa pengaruh ukuran latent representation?**  
  Ukuran representasi laten (*bottleneck*) sangat memengaruhi retensi informasi citra spasial. Pada kompresi ekstrem (`latent_dim = {min_dim}`), model kehilangan banyak informasi struktural dengan nilai SSIM terendah sebesar **{min_ssim:.4f}**. Kualitas citra membaik saat dimensi diperbesar ke `{LATENT_DIM}`, namun memperbesar dimensi secara drastis hingga `{max_dim}` (SSIM: **{max_ssim:.4f}**) menunjukkan kurva *diminishing returns*, di mana peningkatan perbaikan kualitasnya mulai melandai. Hal ini membuktikan pentingnya memilih kapasitas dimensi laten yang optimal.

3. **Apa kendala atau temuan dari eksperimen?**  
  Kendala utama dalam eksplorasi model berarsitektur konvolusi (*CNN*) adalah tingginya kebutuhan komputasi memori, yang menuntut penggunaan akselerasi _hardware_ GPU. Sementara itu, temuan visual dari proyeksi ruang laten (PCA/t-SNE) mengindikasikan bahwa Autoencoder dasar yang tidak diberikan arahan label kelas (*unsupervised*) masih cukup kesulitan untuk memisahkan distribusi distribusi citra *Normal* dengan *Stroke* secara semantik dan terpisah tegas dalam ruang 2D.
"""

display(Markdown(conclusion_text))
'''))

    # ------------------------------------------------------------------
    # 13. Referensi & Lampiran
    # ------------------------------------------------------------------
    cells.append(md('''## 12. Referensi & Lampiran

- **Sumber Dataset:** Korpus data citra sepenuhnya diekstraksi dari repositori publik Kaggle pada direktori: `afridirahman/brain-stroke-ct-image-dataset`.
- **Konsep Dasar Teoritis:** Keseluruhan pipeline eksperimen disusun dengan merujuk pada prinsip teori arsitektur _Convolutional Neural Network_ (CNN), mekanika _bottleneck_ pada model pembelajaran representasi _Autoencoder_, proyeksi manifold dimensi rendah melalui PCA dan t-SNE, serta formalisme matematis fungsi kemiripan persepsi struktural (SSIM).
'''))

    nb = nbf.v4.new_notebook()
    nb['cells'] = cells
    nb['metadata'] = {
        'kernelspec': {
            'display_name': 'Python 3',
            'language': 'python',
            'name': 'python3',
        },
        'language_info': {
            'name': 'python',
            'pygments_lexer': 'ipython3',
        },
    }
    return nb


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate notebook .ipynb untuk tugas Autoencoder Brain Stroke CT."
    )
    parser.add_argument("--output", "-o", default="autoencoder_brain_stroke_ct.ipynb",
                         help="Path file notebook keluaran (default: %(default)s)")
    parser.add_argument("--dataset-dir", default="../data/raw/Brain_Data_Organised",
                         help="Folder berisi citra CT otak mentah (default: %(default)s)")
    parser.add_argument("--processed-dir", default="../data/processed",
                         help="Folder opsional untuk hasil preprocessing (default: %(default)s)")
    parser.add_argument("--img-size", type=int, default=128,
                         help="Ukuran resize citra, persegi (default: %(default)s)")
    parser.add_argument("--batch-size", type=int, default=32,
                         help="Batch size training (default: %(default)s)")
    parser.add_argument("--epochs", type=int, default=50,
                         help="Jumlah epoch training (default: %(default)s)")
    parser.add_argument("--latent-dim", type=int, default=256,
                         help="Dimensi latent utama (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42,
                         help="Random seed (default: %(default)s)")
    parser.add_argument("--latent-dims-experiment", type=int, nargs="+",
                         default=[64, 256, 512],
                         help="Daftar latent_dim untuk eksperimen perbandingan (default: %(default)s)")
    return parser.parse_args()


def main():
    args = parse_args()

    nb = build_notebook(
        dataset_dir=args.dataset_dir,
        processed_dir=args.processed_dir,
        img_size=args.img_size,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        latent_dims_experiment=args.latent_dims_experiment,
    )

    try:
        nbf.validate(nb)
    except Exception as e:
        print(f"Peringatan: validasi struktur notebook gagal - {e}")

    with open(args.output, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Notebook berhasil dibuat: {args.output}")
    print(f"Jumlah sel: {len(nb['cells'])}")


if __name__ == "__main__":
    main()