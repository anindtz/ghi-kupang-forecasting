# Peramalan Global Horizontal Irradiance Harian pada Lima Tingkat Kuantil di Kabupaten Kupang Menggunakan QAR-X dan QAR-X-LSTM

*Syntax* Tugas Akhir Raden Ajeng Aninditha Tazkia Ariniputri (5003231010), Departemen Statistika, Institut Teknologi Sepuluh Nopember.

## Notebook

| File | Isi |
|---|---|
| `setup_ta.py` | Konstanta, pembagian musim, pembacaan dan pembagian data, residual musiman, kalender siklik, nama kolom lag, dan WIS |
| `notebook/0-agregasi-data.ipynb` | Pengambilan data harian NASA POWER per sel (GHI SYN1deg, suhu udara dan kelembapan relatif MERRA-2) dan rata-rata berbobot luas |
| `notebook/1-eda.ipynb` | Pemeriksaan data, pembagian data, statistik deskriptif dan pola musiman, ACF/PACF dan CCF |
| `notebook/2a-orde-lag.ipynb` | Penentuan orde lag GHI pada QAR-X: gabungan hasil 10 bagian |
| `notebook/2a-bagian/` | Bagian 1 sampai 10 dari 2.814 konfigurasi tahap pertama |
| `notebook/2b-orde-lag.ipynb` | Penentuan orde lag suhu udara dan kelembapan relatif pada QAR-X: gabungan hasil 42 bagian |
| `notebook/2b-bagian/` | Bagian 1 sampai 42 dari 7.840 konfigurasi tahap kedua, serta lanjutan bagian 10 dan 25 |
| `notebook/3-estimasi-qarx.ipynb` | Estimasi QAR-X, koefisien, *quantile crossing*, WIS pelatihan dan validasi |
| `notebook/4-uji-linearitas.ipynb` | Uji Breusch–Godfrey *robust*, DQ, RESET kuantil, dan RESET OLS |
| `notebook/5-tuning-lstm.ipynb` | *Tuning* QAR-X-LSTM: 168 kombinasi × 10 *seed*, tahap kedua *d* = 128 dan 256, aturan 1-SE |
| `notebook/6-estimasi-lstm.ipynb` | Estimasi QAR-X-LSTM terpilih: kurva *loss*, WIS ansambel, ramalan validasi |
| `notebook/7-evaluasi-uji.ipynb` | Evaluasi pada data pengujian: WIS per horizon, *quantile crossing*, uji Diebold–Mariano, kinerja menurut kelompok bulan dan kondisi GHI, kalibrasi, *fan chart* |
| `notebook/8-ablasi.ipynb` | Ablasi suhu udara dan kelembapan relatif pada data pengujian |

## Data

| File | Isi |
|---|---|
| `data/ghi_kupang.csv` | GHI (kWh/m²/hari), suhu udara (°C), dan kelembapan relatif (%) harian Kabupaten Kupang, rata-rata berbobot luas |
| `data/nasa_power_kupang_ghi_grid_daily.csv` | GHI harian per sel |
| `data/nasa_power_kupang_meteorology_grid_daily.csv` | Suhu udara dan kelembapan relatif harian per sel |
| `data/nasa_power_kupang_ghi_grid_catalog.csv` | Daftar sel dan koordinatnya |
| `data/grid-lag/` | WIS validasi setiap konfigurasi orde lag, per bagian dan gabungannya |

Sumber data: NASA POWER (https://power.larc.nasa.gov).
