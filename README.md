# Convolutional Autoencoder for Brain Stroke CT Image Dataset

Repositori ini memuat implementasi model **Convolutional Autoencoder** untuk melakukan kompresi dan rekonstruksi fitur citra CT Scan Otak (Brain Stroke). Proyek ini ditujukan untuk memenuhi penugasan mata kuliah **Deep Learning** pada Program Magister Informatika, Universitas Islam Indonesia.

## 📝 Deskripsi Proyek
Eksperimen di dalam repositori ini bertujuan untuk memberikan pemahaman mendalam mengenai proses **encoding** (pembentukan representasi fitur berdimensi rendah) dan **decoding** (rekonstruksi data ke resolusi asli), sekaligus membuktikan konsep *information bottleneck* secara matematis. 

Model Autoencoder yang dibangun dioptimasi menggunakan fungsi _Mean Squared Error (MSE)_, dan performanya dievaluasi tidak hanya secara visual kualitatif, melainkan diuji menggunakan metrik saintifik **SSIM (Structural Similarity Index Measure)** untuk memastikan retensi arsitektur anatomi citra.

### Fitur Utama:
- **Auto-Detection Environment**: Eksekusi *notebook* mulus baik di Google Colab maupun instalasi lokal (Jupyter).
- **Latent Space Experiments**: Pembuktian teori *trade-off* ukuran dimensi laten (`latent_dim = 64, 256, 512`).
- **Dimensi Laten Visualizer**: Menggunakan PCA dan t-SNE untuk proyeksi fitur ke dalam ruang 2 Dimensi.

## 🗂️ Struktur Direktori

```text
├── data/
│   ├── processed/          # Hasil ekspor/sample preprocessing
│   └── raw/
│       └── Brain_Data_Organised/ # Raw dataset
├── images/output/          # Output plot evaluasi hasil generator
├── logs/                   # Log metrik training (CSVLogger)
├── models/                 # Model keras (.keras) dengan bobot terbaik
├── notebooks/
│   └── autoencoder_brain_stroke_ct.ipynb # Main file eksplorasi (Dikumpulkan)
├── src/
│   └── generate_notebook.py # Script generator source-code
├── requirements.txt
└── README.md
```

## 🚀 Persiapan & Instalasi

Jika Anda ingin menjalankan repositori ini secara lokal, pastikan Anda menggunakan **Python 3.11/3.12/3.13** dan ikuti panduan instalasi berikut:

1. **Buat Virtual Environment:**
   ```bash
   python -m venv .venv
   ```
2. **Aktifkan Virtual Environment:**
   - Windows (Command Prompt): `.venv\Scripts\activate.bat`
   - Windows (Git Bash): `source .venv/Scripts/activate`
3. **Instal Dependensi:**
   ```bash
   pip install -r requirements.txt
   ```

## 📊 Hasil Eksperimen

Berdasarkan pengujian, _bottleneck_ ideal untuk dataset beresolusi 128x128 ini berada di angka **`latent_dim = 256`**, mencatatkan:
- **Test MSE:** `0.0135`
- **Test SSIM:** `0.7053`

Memperkecil dimensi (`64`) menyebabkan model kehilangan struktur spasial esensial. Sementara itu, memperbesar dimensi (`512`) membuktikan adanya fenomena _diminishing returns_, di mana kualitas gambar rekonstruksi menjadi stagnan dan efisiensi kompresi memburuk.

## 👤 Identitas
- **Nama:** Muhammad Dhiauddin
- **NIM:** 25917024
- **Program Studi:** Informatika Program Magister / Kelas B (Sains Data - Profesional)
- **Universitas:** Universitas Islam Indonesia

## 📄 Dataset
Dataset sepenuhnya bersifat publik dan diperoleh dari Kaggle: [Brain Stroke CT Image Dataset](https://www.kaggle.com/datasets/afridirahman/brain-stroke-ct-image-dataset).
