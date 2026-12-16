# Laporan Proyek WorkInsight

## 1. Judul Proyek

**WorkInsight — Employee Productivity Analysis Using K-Means Clustering**

### Identitas

- Nama: Sabrina Nur Umaya
- Program Studi: Teknik Informatika
- Judul: WorkInsight — Employee Productivity Analysis & Clustering System
- Metode utama: K-Means Clustering

## 2. Latar Belakang

Evaluasi produktivitas karyawan sering disederhanakan menjadi jam kerja atau lembur. Pendekatan tersebut berisiko mengabaikan hasil, pencapaian, dan kualitas pekerjaan. WorkInsight dibangun sebagai aplikasi analisis eksploratif untuk mempelajari segmentasi produktivitas melalui empat indikator yang lebih seimbang: tingkat kehadiran, tingkat penyelesaian tugas, pencapaian target, dan skor kualitas.

## 3. Tujuan

1. Menyediakan dashboard interaktif untuk memahami data produktivitas karyawan.
2. Menerapkan preprocessing yang transparan dan dapat direproduksi.
3. Mengelompokkan karyawan menggunakan K-Means tanpa label kelas awal.
4. Mengevaluasi kualitas cluster dengan metrik yang sesuai untuk unsupervised learning.
5. Menyampaikan batasan dan interpretasi hasil secara bertanggung jawab.

## 4. Dataset

Dataset bawaan berisi 300 profil karyawan sintetis yang dibuat dengan seed 42. Data tidak mewakili orang nyata. Atribut mencakup identitas fiktif, departemen, kehadiran, jam kerja, tugas, target, kualitas, lembur, dan keterlambatan. Kolom turunan seperti `attendance_rate` dan `task_completion_rate` dihitung secara konsisten dari kolom sumbernya.

Jika dataset nyata belum tersedia, penggunaan data sintetis memungkinkan alur aplikasi, pengujian, dan demonstrasi tetap berjalan secara konsisten. Pengguna juga dapat mengunggah CSV sendiri selama memenuhi struktur wajib dan aturan validasi.

## 5. Exploratory Data Analysis

EDA dilakukan untuk memahami kondisi data sebelum pemodelan. Aplikasi menampilkan statistik deskriptif, histogram seluruh fitur numerik, boxplot per departemen, distribusi jumlah karyawan, hubungan kehadiran dengan penyelesaian tugas, hubungan target dengan kualitas, dan heatmap korelasi. Setiap visual memakai data aktif, sehingga hasil akan berubah ketika pengguna mengunggah dataset yang berbeda.

Analisis tidak menganggap korelasi sebagai sebab-akibat. Working hours, overtime hours, dan late days dapat dipakai untuk konteks deskriptif, tetapi tidak dimasukkan sebagai fitur clustering. Hal ini mencegah asumsi sederhana bahwa seseorang yang bekerja lebih lama atau sering lembur otomatis lebih produktif.

## 6. Data Preprocessing

Tahapan preprocessing meliputi:

1. Validasi kolom wajib, tipe data, rentang nilai, serta konsistensi jumlah hadir dan tugas selesai.
2. Penghapusan baris duplikat.
3. Imputasi nilai numerik kosong menggunakan median.
4. Perhitungan ulang rasio kehadiran dan penyelesaian tugas dari kolom sumber.
5. Penanganan outlier menggunakan winsorization berdasarkan batas IQR.
6. Standardisasi empat fitur clustering menggunakan `StandardScaler`.

Working hours dan overtime hours tidak digunakan sebagai fitur clustering. Keduanya hanya menjadi konteks deskriptif agar aplikasi tidak mengasumsikan bahwa durasi kerja yang panjang identik dengan produktivitas tinggi.

## 7. Implementasi K-Means

Model menggunakan `KMeans(random_state=42, n_init=10)`. Nilai k dapat dipilih secara interaktif dari 2 sampai 10. Aplikasi merekomendasikan kandidat k dengan silhouette score tertinggi, tetapi pengguna tetap dapat mempertimbangkan kemudahan interpretasi dan tujuan analisis.

Nomor cluster bersifat arbitrer. Karena itu, aplikasi tidak menganggap cluster 0 sebagai produktivitas rendah. Label kategori ditentukan secara dinamis dengan mengurutkan rerata centroid pada skala asli. Untuk k=3, hasil urutan diberi nama Produktivitas Rendah, Sedang, dan Tinggi. Untuk k lain, aplikasi menggunakan level berurutan yang eksplisit.

## 8. Evaluasi Model

Karena tidak tersedia label kebenaran, aplikasi tidak menggunakan accuracy, precision, recall, atau confusion matrix. Evaluasi memakai:

- Silhouette Score: semakin tinggi dan mendekati 1, semakin baik keterpisahan cluster.
- Davies-Bouldin Index: semakin rendah, semakin baik.
- Calinski-Harabasz Score: nilai lebih tinggi umumnya menunjukkan cluster yang lebih padat dan terpisah.
- Inertia: digunakan untuk mengamati penurunan within-cluster sum of squares dan pola elbow.

PCA digunakan hanya untuk memvisualisasikan hasil clustering dalam dua dimensi, bukan sebagai dasar utama pembentukan cluster.

## 9. Implementasi Aplikasi

Aplikasi terdiri atas sembilan halaman: Overview, Dataset, Exploratory Data Analysis, Preprocessing, K-Means Modeling, Model Evaluation, Employee Clustering, Productivity Analysis, dan About. Pipeline model tersimpan dalam `st.session_state`. Ketika dataset berubah, hasil preprocessing, evaluasi, scaler, dan model direset untuk mencegah penggunaan artefak lama.

Form Productivity Analysis memakai scaler dan model aktif yang sama tanpa melakukan refit. Hal ini menjaga konsistensi inferensi dengan proses training.

Antarmuka menggunakan tema corporate HR analytics dengan navy, biru, putih, hijau, amber, dan merah. Layout diuji pada viewport desktop 1440×1100 dan mobile 390×844. Pada layar kecil, sidebar memulai dalam keadaan tertutup agar tidak menutupi isi dashboard.

## 10. Analisis Masalah dan Solusi

Kendala yang dicatat pada bagian ini benar-benar terjadi selama pengembangan:

1. **Unduhan dependency terputus.** Instalasi `pyarrow` melalui pip beberapa kali berhenti ketika koneksi terputus. Penyelesaiannya adalah mengunduh wheel resmi dengan dukungan resume, memasangnya dari file lokal, kemudian melanjutkan instalasi requirements.
2. **Ruang drive sistem hampir habis.** Drive C hanya memiliki ruang kosong sekitar 60 MB, sedangkan pip memakai folder temporary sistem. Tidak ada data pengguna yang dihapus. Folder `TEMP`, `TMP`, dan cache pip untuk proses instalasi diarahkan ke drive D yang masih memiliki ruang cukup.
3. **Screenshot mobile tertutup sidebar.** Konfigurasi sidebar awal menggunakan mode `expanded`, sehingga pada viewport 390 piksel isi tertutup navigasi. Pengaturan diubah menjadi `auto`, lalu tampilan desktop dan mobile diperiksa kembali.
4. **Peringatan API Streamlit baru.** Streamlit 1.68 menandai `use_container_width` sebagai parameter lama. Seluruh penggunaan diganti dengan `width="stretch"` agar kompatibel dengan versi baru.
5. **Screenshot awal hanya menangkap shell Streamlit.** Browser headless mengambil gambar sebelum koneksi WebSocket selesai. QA diulang menggunakan Chrome DevTools setelah menunggu proses render aktual.

Setelah perbaikan, syntax compile berhasil, seluruh halaman dapat dirender melalui smoke test, dan lima pengujian otomatis lulus.

## 11. Kesimpulan

WorkInsight berhasil mengimplementasikan alur machine learning end-to-end dari CSV sampai interpretasi cluster. Pemetaan label berbasis centroid mencegah kesalahan menganggap cluster 0 selalu rendah, sedangkan evaluasi internal membantu pengguna membandingkan nilai k tanpa memalsukan label target. Struktur modular, dokumentasi, serta pengujian menjadikan proyek mudah dipelajari dan dikembangkan kembali.

## 12. Panduan Dokumentasi Screenshot

Untuk laporan UAS, jalankan aplikasi dan ambil screenshot berikut:

1. Overview yang menampilkan enam KPI, filter, donut chart, grafik departemen, PCA, dan tabel karakteristik cluster.
2. Dataset yang menampilkan preview, statistik, dan kamus data.
3. EDA yang menampilkan histogram, boxplot, hubungan antarindikator, serta heatmap.
4. Preprocessing yang menampilkan tahapan, tabel sebelum-sesudah, outlier, dan hasil scaling.
5. K-Means Modeling yang menampilkan kurva silhouette, Elbow Method, centroid, dan PCA.
6. Model Evaluation yang menampilkan empat metric dan tabel perbandingan k.
7. Employee Clustering yang menampilkan filter, tabel anggota, scatter plot, radar chart, dan rata-rata cluster.
8. Productivity Analysis setelah form dikirim dan hasil kategori muncul.
9. About Project yang menampilkan identitas, metodologi, kelebihan, keterbatasan, serta sumber dataset.

Gunakan resolusi desktop minimal 1366×768, pastikan nama halaman terlihat, dan hindari memasukkan informasi pribadi. Simpan gambar dengan nama berurutan seperti `01-overview.png` sampai `09-about.png` agar mudah dimasukkan ke laporan.

## Batasan dan Etika

WorkInsight merupakan alat pendidikan dan eksplorasi. Cluster bersifat relatif terhadap dataset aktif, bukan penilaian absolut terhadap seseorang. Hasil tidak boleh menjadi satu-satunya dasar promosi, pemutusan hubungan kerja, kompensasi, sanksi, atau keputusan SDM berisiko tinggi. Analisis nyata perlu melibatkan konteks pekerjaan, validasi data, audit bias, kebijakan organisasi, dan penilaian manusia yang bertanggung jawab.

