# WorkInsight

WorkInsight adalah aplikasi Streamlit untuk analisis dan segmentasi produktivitas karyawan menggunakan K-Means Clustering. Aplikasi dibuat untuk proyek akademik Sabrina Nur Umaya, Program Studi Teknik Informatika.

## Tujuan Proyek

Proyek ini menerapkan tahapan machine learning dari pengumpulan data, EDA, preprocessing, pemodelan, evaluasi, hingga interpretasi hasil. WorkInsight juga dirancang sebagai portofolio yang menunjukkan praktik pengembangan aplikasi Python modular, visualisasi interaktif, pengujian otomatis, dan penyampaian batasan model secara bertanggung jawab.

## Fitur

- Dashboard ringkasan produktivitas dan departemen.
- Dataset sintetis 300 karyawan yang dapat direproduksi dengan seed 42.
- Upload dan validasi CSV dengan reset model otomatis ketika data berubah.
- EDA interaktif: histogram, box plot, heatmap, dan ringkasan departemen.
- Preprocessing transparan: imputasi median, deduplikasi, winsorization IQR, dan StandardScaler.
- K-Means interaktif dengan `random_state=42` dan `n_init=10`.
- Evaluasi Silhouette, Davies-Bouldin, Calinski-Harabasz, dan inertia.
- Label cluster dinamis berdasarkan ranking centroid.
- Prediksi profil baru menggunakan scaler dan model aktif tanpa refit.
- Tampilan responsif dan dokumentasi metodologi dalam Bahasa Indonesia.

## Struktur Proyek

```text
WorkInsight/
├── .streamlit/config.toml
├── app.py
├── assets/
│   ├── logo.svg
│   └── style.css
├── data/employee_productivity.csv
├── docs/laporan_proyek.md
├── models/
├── modules/
│   ├── clustering.py
│   ├── dataset.py
│   ├── eda.py
│   ├── evaluation.py
│   ├── preprocessing.py
│   └── visualization.py
├── scripts/generate_dataset.py
├── tests/test_clustering.py
└── requirements.txt
```

## Menjalankan di Windows PowerShell

### 1. Instal Python dan buka proyek di VS Code

Instal Python versi 3.11 atau lebih baru dari situs resmi Python. Saat instalasi di Windows, aktifkan opsi **Add Python to PATH**. Buka folder `WorkInsight` melalui menu **File > Open Folder** di Visual Studio Code, lalu buka terminal PowerShell dari menu **Terminal > New Terminal**.

### 2. Buat environment dan jalankan aplikasi

```powershell
cd D:\Workspace\PayChek\WorkInsight
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts\generate_dataset.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka `http://localhost:8501` jika browser tidak terbuka otomatis.

Perintah pembuatan dataset tidak perlu diulang setiap kali aplikasi dijalankan karena file CSV sudah tersedia. Jalankan kembali hanya jika ingin meregenerasi data sintetis yang sama.

## Format Dataset Upload

CSV perlu memiliki seluruh kolom berikut:

```text
employee_id, employee_name, department, working_days, attendance_days,
attendance_rate, working_hours, task_assigned, task_completed,
task_completion_rate, target_achievement, quality_score,
overtime_hours, late_days
```

Nilai kosong numerik diperbolehkan dan akan diimputasi dengan median. Nilai nonnumerik pada kolom angka, jumlah hadir yang melebihi hari kerja, atau tugas selesai yang melebihi tugas diberikan akan ditolak.

## Catatan Metodologi

Fitur clustering hanya `attendance_rate`, `task_completion_rate`, `target_achievement`, dan `quality_score`. Jam kerja serta lembur tidak digunakan sebagai ukuran langsung produktivitas. PCA hanya digunakan untuk visualisasi.

K-Means bekerja dengan menempatkan observasi ke centroid terdekat, menghitung ulang centroid, dan mengulang proses sampai stabil. Model memakai `random_state=42` serta `n_init=10`. Nomor cluster bersifat arbitrer, sehingga WorkInsight mengurutkan rerata centroid untuk menghasilkan nama kategori. Kandidat jumlah cluster dibandingkan dengan Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score, serta inertia.

## Upload ke GitHub

1. Buat repository baru dan kosong di GitHub, misalnya `workinsight`.
2. Dari terminal folder proyek, jalankan:

```powershell
git init
git add .
git commit -m "Initial WorkInsight project"
git branch -M main
git remote add origin https://github.com/USERNAME/workinsight.git
git push -u origin main
```

3. Ganti `USERNAME` dengan username GitHub. Pastikan `.venv`, cache, dan artefak lokal tidak ikut terunggah; semuanya sudah dicantumkan dalam `.gitignore`.

## Streamlit Community Cloud

Proyek sudah memiliki `app.py`, `requirements.txt`, dataset CSV, modul pendukung, dan konfigurasi Streamlit. Langkah deployment:

1. Push proyek ke repository GitHub.
2. Masuk ke [Streamlit Community Cloud](https://share.streamlit.io/) menggunakan akun GitHub.
3. Pilih **Create app**, repository WorkInsight, branch `main`, dan main file `app.py`.
4. Buka **Advanced settings** dan pilih Python **3.12** (versi stabil yang didukung seluruh dependensi). `requirements.txt` hanya berisi paket runtime; `pytest` ada di `requirements-dev.txt` agar build cloud lebih ringan.
5. Klik **Deploy**, tunggu proses build, lalu periksa semua halaman serta log aplikasi.
6. Jika dependency build gagal, periksa versi pada `requirements.txt` dan log Community Cloud sebelum mengubah kode.

Deployment belum dilakukan dari lingkungan lokal ini, sehingga README tidak mengklaim URL online aktif.

## Keterbatasan

- Dataset bawaan bersifat sintetis dan bukan hasil penelitian perusahaan nyata.
- K-Means mengasumsikan cluster yang relatif kompak dan sensitif terhadap skala fitur.
- Kategori bersifat relatif terhadap dataset serta nilai k yang sedang aktif.
- Data kualitatif, konteks jabatan, dan faktor organisasi belum tercakup.
- Hasil tidak boleh menjadi satu-satunya dasar keputusan ketenagakerjaan.

## Troubleshooting

- Jika `python` tidak dikenali, instal Python dan pastikan PATH sudah aktif.
- Jika port 8501 dipakai aplikasi lain, jalankan `python -m streamlit run app.py --server.port 8502`.
- Jika drive C hampir penuh pada Windows, arahkan `TEMP`, `TMP`, dan cache pip ke drive proyek sebelum instalasi.
- Jika upload ditolak, bandingkan nama kolom CSV dengan bagian **Format Dataset Upload**.

## Etika Penggunaan

Hasil cluster merupakan segmentasi relatif untuk pembelajaran dan eksplorasi. Jangan gunakan aplikasi ini sebagai satu-satunya dasar keputusan ketenagakerjaan atau keputusan SDM berisiko tinggi.
