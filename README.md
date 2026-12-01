# Room Occupancy Detection

Aplikasi web berbasis Streamlit untuk memprediksi apakah sebuah ruangan sedang terisi atau kosong berdasarkan waktu dan data sensor lingkungan. Prediksi menggunakan model klasifikasi Random Forest.

## Demo

Buka aplikasi: [occupancyai.streamlit.app](https://occupancyai.streamlit.app/)

## Tampilan Aplikasi

### Form input sensor

![Form input Room Occupancy Detection](image/initial.png)

### Contoh prediksi ruangan kosong

![Hasil prediksi ruangan kosong](image/demo-0.png)

### Contoh prediksi ruangan terisi

![Hasil prediksi ruangan terisi](image/demo-1.png)

## Fitur

- Input tanggal dan waktu pengamatan.
- Input suhu, kelembapan, intensitas cahaya, kadar CO2, dan humidity ratio.
- Feature engineering waktu menjadi `hour_of_the_day` dan `part_of_the_day`.
- Pemilihan lima fitur model berdasarkan seleksi ANOVA: `Light`, `CO2`, `Temperature`, `part_of_the_day`, dan `HumidityRatio`.
- Prediksi status okupansi beserta probabilitasnya menggunakan model Random Forest.
- Rincian data input dan probabilitas untuk setiap kelas.

## Menjalankan Secara Lokal

Pastikan Python telah terpasang, lalu jalankan perintah berikut dari folder project:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka di alamat lokal yang ditampilkan Streamlit, biasanya `http://localhost:8501`.

## Struktur Project

```text
app.py
requirements.txt
models/OccupationDetectionModel.joblib
image/initial.png
image/demo-0.png
image/demo-1.png
```
