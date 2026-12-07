# Sistem Prediksi Profil Capaian Akademik Siswa

Implementasi penelitian Putri Qurratu Aini — SDIT Ulil Albab. Python 3.11 direkomendasikan. Aplikasi memprediksi nilai rapor dengan Random Forest Long History, bukan klasifikasi langsung.

## Isi folder
- `app.py`: dashboard Streamlit (Beranda, Prediksi Akademik).
- `engine.py`: pemrosesan Excel, 62 fitur, pembentukan target, prediksi dan label.
- `export_model.py`: salin seluruh isinya sebagai cell baru terakhir notebook asli yang telah selesai dijalankan.
- `train_model.py`: alternatif melatih 10 RF Long saja menggunakan cell asli dan parameter mode cepat yang terlihat pada notebook (100 trees, max_depth=None, min_samples_leaf=1, min_samples_split=2, max_features=1.0, random_state=42). Tidak mengulang perbandingan 6 model. Hasil dapat berbeda jika versi library/data berubah.
- `requirements.txt`: dependensi aplikasi. Samakan versi scikit-learn dengan lingkungan ekspor model.

## 1. Siapkan model dan data

**Opsi utama (disarankan):** buka notebook asli, jalankan sampai pelatihan dan pembentukan kategori selesai. Salin isi `export_model.py` ke cell terakhir dan jalankan. Unduh `model_rf_long.joblib`, kemudian letakkan di folder yang sama dengan `app.py`. Artefak ini memuat 10 model yang sudah dilatih, urutan fitur, median data training dan nilai acuan kategori per kelas/semester. Jangan gunakan model dari sumber tak tepercaya (joblib dapat menjalankan kode saat dibuka).

Salin Excel asli dengan nama `data skripsi (2).xlsx` ke folder aplikasi atau unggah melalui halaman Prediksi. Gunakan file asli untuk reproduksi model dan file riwayat yang memiliki format sama untuk inferensi. Kolom: `id_siswa`, `nama_siswa`, `kelas`, `semester`, `tahun_ajaran`, `pai`, `matematika`, `pancasila`, `b.indonesia`, `pjok`, `senbud`, `b.inggris`, `b.madura`, `b.arab`, `ipas`. Kolom angkatan boleh ada. Tidak perlu mengisi IPAS kosong dengan nol.

**Opsi alternatif:** jika notebook tidak memiliki model yang masih tersimpan, siapkan Excel asli di folder aplikasi, instal dependensi, lalu `python train_model.py`. Script memakai split siswa 80/10/10 seed 42 dan periode target 2021/2022–2025/2026 sesuai notebook. Script hanya melatih model Long yang dipilih; tidak melakukan ulang eksperimen lengkap. Untuk mempertahankan model penelitian secara persis, gunakan opsi utama dan lingkungan library asli.

## 2. Instal dan jalankan

Buka terminal VS Code pada folder ini. Windows:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
# Jika model diekspor menggunakan versi sklearn lain, sesuaikan X.Y.Z dengan versi yang dicetak saat ekspor:
# .venv\Scripts\python -m pip install scikit-learn==X.Y.Z
.venv\Scripts\python -m streamlit run app.py
```

Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Jika memakai alternatif pelatihan, jalankan `.venv\Scripts\python train_model.py` (Windows) atau `.venv/bin/python train_model.py` (Linux/macOS) sebelum membuka halaman prediksi.

## 3. Cara pakai
1. Beranda menampilkan metrik yang dilaporkan penelitian, bukan evaluasi ulang terhadap data unggahan.
2. Prediksi Akademik: pilih nama siswa (dibedakan dengan ID), kelas target, semester dan tahun ajaran. Hanya target yang mempunyai dua semester riwayat aktual berurutan tersedia. Target historis menggunakan kelas aktual dari metadata; target setelah riwayat terakhir mengasumsikan kenaikan kelas normal setelah semester 2. Maksimum kelas 6 semester 2. Tidak ada prediksi rekursif.
3. Tekan Prediksi; nilai numerik ditampilkan dalam tabel/grafik, diikuti enam kategori dan label. Bila IPAS tidak diajarkan, tampilkan tidak tersedia, bukan 0. Bila acuan tidak tersedia, label tidak ditetapkan. Label dihitung dari angka penuh; pembulatan hanya untuk tampilan.
4. Target historis dapat dibandingkan dengan nilai aktual secara opsional. Nilai target tidak masuk fitur. Siswa historis bisa berasal dari kelompok training sehingga prediksi tersebut tidak membuktikan kinerja model pada data independen.

## Privasi dan keterbatasan
File Excel dan model terlatih tidak disertakan karena tidak ada pada lampiran (PDF dan notebook hanya menyediakan metodologi/kode/hasil). Jalankan secara lokal atau di lingkungan privat dengan kontrol akses sekolah; aplikasi ini belum memiliki autentikasi. Jangan unggah nama, nilai anak, atau model penelitian ke repositori/Streamlit publik. `.gitignore` mencegah file tersebut ikut terunggah secara tidak sengaja, tetapi bukan mekanisme autentikasi. Hasil prediksi merupakan informasi pendukung, bukan keputusan akademik otomatis. Tidak ada jaminan nilai aktual akan sama dengan prediksi.
