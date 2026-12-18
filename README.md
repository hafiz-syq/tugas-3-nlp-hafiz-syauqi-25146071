# Tugas 3: Klasifikasi Sentimen Ulasan Produk E-Commerce Berbahasa Indonesia

Repositori ini berisi implementasi dan laporan **Tugas 3** mata kuliah Pemrosesan Bahasa Alami / Text Mining mengenai klasifikasi sentimen pada ulasan produk *e-commerce* berbahasa Indonesia menggunakan ekstraksi fitur **TF-IDF** dan perbandingan tiga algoritma *supervised learning*.

## Identitas Mahasiswa
* **Nama:** Hafiz Syauqi
* **NIM:** 25146071
* **Program Studi:** Sistem Informasi
* **Fakultas:** Teknik
* **Universitas:** Universitas Abulyatama Aceh

---

## Deskripsi Dataset
* **Sumber:** [`dipawidia/ecommerce-product-reviews-sentiment`](https://huggingface.co/datasets/dipawidia/ecommerce-product-reviews-sentiment) (Hugging Face)
* **Ukuran Awal:** 11.606 baris × 3 kolom (`review`, `translate`, `sentimen`)
* **Setelah Pembersihan (`dropna` & `drop_duplicates`):** 11.599 baris × 2 kolom (`review`, `sentimen`)
* **Distribusi Kelas:**
  * Kelas `0` (Negatif): **5.801** ulasan (50,01%)
  * Kelas `1` (Positif): **5.798** ulasan (49,99%)

---

## Alur Metodologi
1. **Akuisisi & Pembersihan Data:** Memuat dataset dari Hugging Face, memilih kolom `review` dan `sentimen`, serta menghapus nilai kosong dan data duplikat.
2. **Prapemrosesan Teks:** Meliputi *case folding*, penghapusan URL, angka, tanda baca, tokenisasi berbasis spasi, dan *stopword removal* menggunakan pustaka **Sastrawi** (tanpa *stemming*).
3. **Pembagian Data:** Menggunakan `train_test_split` terstratifikasi dengan rasio:
   * Data Latih (*Training*): **9.263** ulasan (80%)
   * Data Uji (*Testing*): **2.316** ulasan (20%)
4. **Ekstraksi Fitur:** Menggunakan `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` sehingga menghasilkan matriks `(9263, 5000)` untuk data latih dan `(2316, 5000)` untuk data uji.
5. **Pemodelan & Evaluasi:** Membandingkan tiga algoritma:
   * `MultinomialNB` (Naive Bayes)
   * `LogisticRegression`
   * `LinearSVC` (Linear SVM)

---

## Hasil Evaluasi

### Perbandingan Performa Model (Weighted Average)
| Peringkat | Algoritma | Accuracy | Precision | Recall | F1-Score | Prediksi Benar |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Logistic Regression** | **0.8618** | **0.8620** | **0.8618** | **0.8618** | **1.996 / 2.316** |
| 2 | Linear SVM (`LinearSVC`) | 0.8601 | 0.8602 | 0.8601 | 0.8601 | 1.992 / 2.316 |
| 3 | Naive Bayes (`MultinomialNB`) | 0.8549 | 0.8549 | 0.8549 | 0.8549 | 1.980 / 2.316 |

### Ringkasan Confusion Matrix (2.316 Data Uji)
| Model | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 1.009 | 149 | 171 | 987 |
| Linear SVM (`LinearSVC`) | 1.005 | 153 | 171 | 987 |
| Naive Bayes (`MultinomialNB`) | 993 | 165 | 171 | 987 |

### Kesimpulan
Kombinasi **TF-IDF (5.000 fitur, unigram–bigram)** dengan algoritma **Logistic Regression** memberikan performa terbaik dengan **Accuracy 0.8618** dan **F1-Score 0.8618**, mengungguli Linear SVM (selisih +0.0017) dan Multinomial Naive Bayes (selisih +0.0069).

---

## Cara Menjalankan Proyek
1. Clone repositori ini:
   ```bash
   git clone https://github.com/hafiz-syq/tugas-3-nlp-hafiz-syauqi-25146071.git
   cd tugas-3-nlp-hafiz-syauqi-25146071
   ```
2. Install dependensi yang dibutuhkan:
   ```bash
   pip install datasets Sastrawi scikit-learn pandas matplotlib seaborn
   ```
3. Buka dan jalankan seluruh sel pada file notebook `Tugas_3_Klasifikasi_Sentimen_Hafiz_Syauqi.ipynb` menggunakan Jupyter Notebook, VS Code, atau Google Colab.