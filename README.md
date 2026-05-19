# Praktikum Kecerdasan Buatan – Pertemuan 8

**Nama:** Nafisah Sekar Ayu
**NIM:** H1D024087
**Mata Kuliah:** Praktikum Kecerdasan Buatan

## CNN Klasifikasi Gambar Rock Paper Scissors

Repository ini berisi implementasi *Convolutional Neural Network* (CNN) menggunakan TensorFlow untuk mengklasifikasikan gambar rock, paper, dan scissors.

---

## Dataset

Dataset yang digunakan adalah dataset Rock Paper Scissors dari Kaggle:

[Rock Paper Scissors Dataset](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors?utm_source=chatgpt.com)

---

## Struktur Folder

```text id="gg4d2x"
H1D024087-PraktikumKB-Pertemuan8/
│
├── rockpaperscissors.py
├── README.md
└── rockpaperscissors/
    ├── paper/
    ├── rock/
    └── scissors/
```

---

## Library yang Digunakan

Install library dengan perintah berikut:

```bash id="wq2n5v"
pip install tensorflow pandas numpy matplotlib scikit-learn pillow seaborn
```

---

## Penjelasan Program

Program ini digunakan untuk melatih model CNN agar bisa mengenali gambar tangan berbentuk:

* rock
* paper
* scissors

CNN bekerja dengan membaca pola pada gambar, lalu menentukan gambar tersebut termasuk kelas apa.

---

## Alur Program

### 1. Import Library

Program mengimpor library yang dibutuhkan seperti TensorFlow dan NumPy.

```python id="g1x3pl"
import tensorflow as tf
import numpy as np
```

---

### 2. Membaca Dataset

Dataset diambil dari folder `rockpaperscissors`.

```python id="ok4vl8"
dataset_path = "./rockpaperscissors"
```

---

### 3. Preprocessing Data

Data gambar dinormalisasi dan dibagi menjadi data training dan validation menggunakan `ImageDataGenerator`.

---

### 4. Membuat Model CNN

Model dibuat menggunakan beberapa layer:

* Conv2D
* MaxPooling2D
* Flatten
* Dense

Layer convolution digunakan untuk membaca pola gambar, sedangkan pooling digunakan untuk mengurangi ukuran data.

---

### 5. Compile Model

Model dikompilasi menggunakan:

* optimizer Adam
* loss categorical crossentropy
* metrics accuracy

```python id="y9bm5r"
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)
```

---

### 6. Training Model

Model dilatih menggunakan dataset training selama beberapa epoch.

```python id="d4w8yn"
model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)
```

---

## Hasil Program

Program berhasil dijalankan dan menampilkan proses training CNN beserta nilai accuracy pada setiap epoch.

Contoh output:

```text id="q8r2cx"
Epoch 1/10
accuracy: 0.85
```

---

## Kesimpulan

Pada praktikum ini dilakukan implementasi CNN untuk klasifikasi gambar rock, paper, dan scissors menggunakan TensorFlow. Model CNN dapat mengenali pola pada gambar dan melakukan klasifikasi dengan cukup baik.

---

