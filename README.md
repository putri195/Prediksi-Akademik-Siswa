# Streamlit – Revisi nilai acuan aktual dan urutan pemilihan target

Sumber hasil: Notebook 1 (15).ipynb. Model Random Forest LONG tetap terbaik. MAE validasi 2,9047; MAE pengujian 2,8983; RMSE 3,8314; R² 0,6317. Label mata pelajaran 1.011/1.376 (73,47%); label kategori 616/808 (76,24%).

## Penggunaan
1. Ganti app.py dan engine.py pada folder repository dengan file dalam paket ini.
2. Unduh `model_6_skenario.joblib` **dari hasil eksekusi Notebook 1 (15)** di Deepnote. Output menunjukkan ekspor sukses, 60 model, 39,05 MB. Ganti file lama dengan file tersebut. Tidak perlu ekspor ulang jika hasil ini tersedia.
3. Gunakan `requirements.txt` hasil ekspor notebook terbaru (scikit-learn 1.7.2; XGBoost 3.2.0). Paket ini tidak menyertakan model, requirements dari lingkungan Deepnote, atau Excel rapor.
4. Jalankan `python -m streamlit run app.py` untuk tes lokal.
5. Push file yang berubah ke branch deployment; jangan unggah Excel pribadi ke repository publik.

```bash
git status
git add app.py engine.py model_6_skenario.joblib requirements.txt README.md
git commit -m "Revisi acuan aktual dan filter target prediksi"
git push origin main
```

Gunakan README.md paket ini jika ingin mengganti README lama; jika tidak, hilangkan README.md dari git add. Jika branch deployment bukan main, sesuaikan nama branch. Akses aplikasi dari URL deployment yang sama.

## Alur prediksi
Kelas target → semester target → tahun ajaran target → ID siswa terfilter → pilihan model yang memenuhi syarat → histori → prediksi → profil → unduhan.
- SHORT perlu catatan t−1; LONG perlu t−2 dan t−1 dan menggunakan seluruh catatan sebelum target. Model LONG tidak ditawarkan jika tidak memenuhi syarat. Model terbaik menjadi default jika tersedia.
- Target mencakup periode aktual yang memenuhi syarat atau tepat satu semester setelah catatan terakhir dengan asumsi kenaikan kelas normal; tidak mengisi celah historis. Kelanjutan kelas berikutnya bukan verifikasi status siswa aktif.
- Nilai historis hanya periode sebelum target dan dibuka satu per satu, tidak dapat diedit. Nilai aktual target hanya pembanding.
- Acuan disimpan dalam model hasil ekspor terbaru, berasal dari seluruh 2.199 catatan rapor aktual (337 siswa), digabung lintas tahun ajaran menurut kelas dan semester. Tidak dihitung ulang dari unggahan. Validasi memeriksa 116 baris acuan mapel dan 68 acuan kategori beserta kolom Jumlah_Aktual dan contoh keluaran notebook. Tidak menggunakan acuan training lama. Median fitur tetap berasal dari training.
- IPAS kelas 1–2 tidak tersedia. Aturan label tetap: di bawah acuan = Perlu Pendampingan; acuan hingga acuan+5 inklusif = Baik; di atas acuan+5 = Unggul.
- ID asli dataset dipertahankan; nama siswa dibuang dari data aplikasi. Tabel baca-saja dan angka rata tengah. Grafik garis kategori berskala 0, 50, 100. CSV dan PDF mencantumkan sumber acuan baru.
- Evaluasi label menggunakan acuan empiris seluruh data, termasuk data pengujian; bukan evaluasi label dengan acuan independen. Metrik regresi tidak berubah.

## Pemeriksaan
Sintaks kedua file valid. Pengujian dengan data dan model buatan mencakup filter kelas/semester/tahun, kasus kelas 1 semester 2 dan kelas 6 semester 2, syarat LONG, enam jalur prediksi, penolakan acuan lama, pengecualian nilai target, nama siswa tidak terbawa dan pembuatan enam PDF. Model asli dan Excel asli belum tersedia di lingkungan pengujian; antarmuka Streamlit belum dijalankan langsung. Gunakan deployment privat atau akses terbatas untuk data rapor siswa.
