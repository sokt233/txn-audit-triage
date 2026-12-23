# Txn Audit Triage

Penyaring transaksi kartu kredit bertingkat untuk auditor. Dari 555.719 transaksi periode uji, sistem memilih daftar pendek (top-k) yang layak diperiksa manual, lengkap dengan alasan tiap transaksi dipilih. Model utama tidak memakai label fraud saat dilatih.

> README ini disusun sebagai **laporan temuan audit**: tujuan, ruang lingkup, metode, temuan, keterbatasan, dan rekomendasi. Detail perhitungan ada di folder `notebooks/`, catatan kerja di `reports/audit_findings.md`.

## Ringkasan

Auditor tidak bisa memeriksa ratusan ribu transaksi satu per satu. Proyek ini menjawab satu pertanyaan praktis: **kalau auditor hanya sanggup memeriksa 500 transaksi, berapa yang benar-benar bermasalah, dan kenapa transaksi itu yang dipilih?**

| Cara memilih 500 transaksi | Precision@500 | Fraud ditemukan | Dibanding acak |
| --- | --- | --- | --- |
| Sampel acak (harapan) | 0,0039 | ±2 | 1× |
| **Model tanpa label, tanpa aturan** | **0,270** | **135** | **±70×** |
| Model + aturan jam malam 22–05 | 0,410 | 205 | ±106× |
| XGBoost dengan label (batas atas, bukan sistem) | 1,000 | 500 | — |

Angka utama adalah baris tebal. Baris "model + aturan" lebih tinggi, tetapi bergantung pada definisi jam malam yang ditetapkan setelah melihat data (lihat T3).

## 1. Tujuan

1. Mengukur proporsi transaksi fraud di daftar top-k pada beberapa kapasitas review.
2. Menguji apakah uji Benford's Law layak dipakai sebagai sinyal pada data ini.
3. Memberi alasan yang bisa dibaca auditor untuk setiap transaksi di daftar.

## 2. Ruang lingkup

| Aspek | Keterangan |
| --- | --- |
| Data | [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection), data simulasi (generator Sparkov) |
| Periode fit (train) | 1 Jan 2019 – 21 Jun 2020 · 1.296.675 transaksi · 983 kartu · 7.506 fraud (0,58%) |
| Periode uji (test) | 21 Jun – 31 Des 2020 · 555.719 transaksi · 924 kartu · 2.145 fraud (0,39%) |
| Merchant | 693 |
| Kapasitas review (k) | 100, 500, 1.000, 5.000 transaksi |

## 3. Metode

Sistem bekerja seperti tiga saringan bertingkat.

1. **Lapis 1, gerbang Benford + aturan audit.** Uji kesesuaian Benford's Law (MAD dengan batas Nigrini) pada transaksi normal periode train. Sinyal Benford hanya dipakai kalau data lolos uji ini; pada data ini **tidak lolos** (T1), sehingga lapis 1 hanya berisi aturan audit: nominal bulat, transaksi jam malam, nominal tepat di bawah batas, transaksi beruntun, dan lokasi jauh dari alamat pemilik kartu.
2. **Lapis 2, skor keanehan per kartu.** Fitur dibangun dari riwayat tiap kartu dan hanya memakai transaksi sebelumnya, sehingga tidak ada bocoran dari masa depan. Perbandingan dengan kebiasaan kartu baru dihitung setelah kartu punya minimal 5 transaksi. Isolation Forest dan ECOD menilai seberapa aneh tiap transaksi, lalu skornya digabung dengan rata-rata peringkat.
3. **Lapis 3, kartu alasan.** SHAP menunjukkan 3 fitur yang paling mendorong tiap transaksi masuk daftar.

**Definisi aturan:** jam malam = 22.00–05.59; nominal bulat = kelipatan $10; batas nominal = $100, $500, dan $1.000 (tepat di bawah = dalam 5% di bawah batas); beruntun = 3 transaksi lain atau lebih dalam 1 jam; jauh = 100 km atau lebih. Definisi jam malam awalnya 00.00–05.59 dan diperluas ke 22.00 setelah analisis data awal; pengaruh keputusan ini diuji di T3.

**Pemakaian label.** Kolom `is_fraud` hanya dipakai untuk (a) evaluasi dan (b) model pembanding XGBoost sebagai batas atas. Ambang tidak disetel dengan label: daftar diambil langsung dari urutan skor sebanyak k. Sistem dan aturan tidak dipilih ulang berdasarkan hasil di periode uji.

**Pembanding:** sampel acak, aturan audit saja, Isolation Forest saja, gabungan dua detektor tanpa aturan, gabungan lengkap, dan XGBoost berlabel.

## 4. Temuan

### T0. Karakteristik data

- Fraud bergerombol di tiga rentang nominal (sekitar $20, sekitar $300, dan $700–1.000) dan hampir tidak ada di atas ~$1.300. Transaksi normal menumpuk di sekitar $10 dan $50–100.
- Kategori paling rawan adalah belanja online dan grocery: `shopping_net` 1,6%, `misc_net` 1,3%, `grocery_pos` 1,3%. Kategori lain di bawah 0,7%.
- Jam paling rawan: 22.00–23.59 (sekitar 2,5%) dan 00.00–03.59 (sekitar 1,3%). Jam 04.00–21.59 hanya sekitar 0,1%.

### T1–T5. Hasil utama

| Temuan | Hasil |
| --- | --- |
| T1. Kesesuaian Benford pada transaksi normal | **Tidak sesuai.** MAD digit pertama 0,0330 (batas Nigrini 0,015) dan dua digit pertama 0,00334 (batas 0,0022), dari 1.289.169 transaksi normal. 13 dari 14 kategori juga gagal. Nominal di data ini berada dalam rentang terbatas, sehingga Benford tidak layak dipakai dan lapis 1 hanya berisi aturan audit. |
| T2. Hasil model tanpa label | Dua detektor (Isolation Forest + ECOD) menemukan **135 fraud dari 500** transaksi yang diperiksa (Precision@500 = 0,270), sekitar 70 kali sampel acak. Isolation Forest sendirian lebih tinggi (0,322): detektor kedua tidak menambah hasil. |
| T3. Pengaruh lapis aturan audit | Menambah aturan menaikkan Precision@500 dari 0,270 ke 0,410, tetapi hampir seluruhnya dari aturan jam malam. Dengan definisi awal (00.00–05.59), lapis aturan justru menurunkan hasil ke 0,190. Pada daftar panjang (k = 5.000), aturan juga menurunkan hasil (0,099 vs 0,168). |
| T4. Jarak ke model berlabel | Model tanpa label mencapai 27% dari Precision@500 XGBoost berlabel (41% bila dengan aturan). XGBoost sempurna sampai k = 1.000, tanda bahwa fraud di data simulasi sangat mudah dikenali bila label tersedia. |
| T5. Kecocokan alasan SHAP dengan data | **Relevan di dalam daftar, tidak di seluruh data.** Pada 500 transaksi teratas, alasan dominan adalah fitur yang memang membedakan fraud: nominal dibanding kebiasaan kartu dan transaksi beruntun. Di seluruh data, peringkat fitur menurut SHAP tidak cocok dengan perbedaan nyata fraud vs normal (Spearman rho = −0,04 dari 14 fitur): model juga banyak memakai fitur yang tidak membedakan fraud (akhir pekan, populasi kota, jarak), karena Isolation Forest menandai yang aneh, bukan yang fraud. |

![Precision@k per metode](reports/figures/05_precision_at_k.png)

#### Precision@k semua metode

| Metode | k = 100 | k = 500 | k = 1.000 | k = 5.000 | Average precision | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Sampel acak | 0,000 | 0,000 | 0,001 | 0,003 | 0,004 | 0,505 |
| Aturan saja | 0,080 | 0,080 | 0,068 | 0,022 | 0,011 | 0,745 |
| Isolation Forest saja | 0,400 | 0,322 | 0,298 | 0,187 | 0,153 | 0,900 |
| **Dua detektor (IF + ECOD)** | **0,260** | **0,270** | **0,265** | **0,168** | **0,129** | **0,897** |
| Dua detektor + aturan | 0,470 | 0,410 | 0,325 | 0,099 | 0,125 | 0,905 |
| XGBoost berlabel | 1,000 | 1,000 | 1,000 | 0,409 | 0,919 | 0,998 |

Precision sampel acak di k = 500 tercatat 0,000 karena kebetulan undian; harapannya 0,0039 (proporsi fraud periode uji).

#### Uji sensitivitas aturan (Precision@500, perkiraan)

| Varian lapis aturan | Precision@500 |
| --- | --- |
| Tanpa aturan | 0,270 |
| Semua aturan | 0,400 |
| Hanya jam malam 22–05 | 0,522 |
| Semua aturan, jam malam definisi awal 00–05 | 0,190 |
| Semua aturan kecuali jam malam | 0,132 |
| Hanya tepat di bawah batas | 0,268 |
| Hanya jauh dari rumah | 0,232 |
| Hanya nominal bulat | 0,218 |
| Hanya beruntun | 0,164 |

Keunggulan lapis aturan hampir seluruhnya berasal dari jam malam, dan bergantung pada jam 22–23. Tabel ini dihitung pada periode uji, sehingga **tidak** dipakai untuk memilih ulang aturan.

#### Cakupan per kategori (top-500, dua detektor + aturan)

Dari 205 fraud yang tertangkap, 185 (90%) berasal dari tiga kategori: `shopping_net` 116 dari 506, `misc_net` 38 dari 267, dan `shopping_pos` 31 dari 213. `grocery_pos` hanya 8 dari 485. Empat kategori tidak tertangkap sama sekali: `grocery_net`, `kids_pets`, `travel`, `personal_care`.

### Contoh kartu alasan

### Contoh kartu alasan

Dari 10 transaksi teratas, 9 terverifikasi fraud.

> **Contoh 1 · Peringkat #1 · shopping_net · $956,23 · 20 Agu 2020, 23.19**
> Masuk daftar karena (1) nominalnya 14 kali rata-rata belanja kartu ini, (2) ada 3 transaksi lain dari kartu yang sama dalam 1 jam terakhir, dan (3) nominalnya jauh di luar rentang belanja biasa kartu ini. Hasil verifikasi: **fraud**.

> **Contoh 2 · Peringkat #4 · misc_net · $989,83 · 3 Agu 2020, 00.42**
> Masuk daftar karena (1) nominalnya 21 kali rata-rata belanja kartu ini, (2) nominalnya jauh di luar rentang belanja biasa kartu ini, dan (3) ada 2 transaksi lain dalam 1 jam terakhir. Hasil verifikasi: **fraud**.

> **Contoh 3 · Peringkat #6 · shopping_pos · $1.051,31 · 8 Agu 2020, 02.13**
> Masuk daftar karena (1) nominalnya 19 kali rata-rata belanja kartu ini, (2) ada 3 transaksi lain dalam 1 jam terakhir, dan (3) nominalnya jauh di luar rentang belanja biasa kartu ini. Hasil verifikasi: **fraud**.

> **Contoh salah tandai · Peringkat #5 · shopping_net · $965,76 · 7 Sep 2020, 18.41**
> Alasannya sama dengan transaksi fraud di sekitarnya: nominal 20,5 kali rata-rata kartu dan 3 transaksi lain dalam 1 jam. Hasil verifikasi: **bukan fraud**. Ini satu-satunya transaksi di 10 teratas yang terjadi sore hari. Daftar ini adalah prioritas pemeriksaan, bukan vonis.

Pola yang sama muncul di 10 teratas: nominal $877–$1.160, 12–21 kali rata-rata kartu, dan hampir selalu didahului 2–4 transaksi lain dalam satu jam.

![Alasan dominan di 500 transaksi teratas](reports/figures/06_shap_summary.png)

## 5. Keterbatasan

- **Data simulasi.** Pola fraud berasal dari generator, jadi hasil ini tidak membuktikan kinerja di bank sungguhan.
- **Pola fraud sangat seragam.** Fraud terkumpul di beberapa rentang nominal dan jam tertentu. XGBoost berlabel mencapai ROC-AUC 0,998, tanda bahwa pola ini jauh lebih mudah dari dunia nyata, sehingga angka precision kemungkinan terlalu optimistis.
- **Titik buta kategori.** 90% temuan di top-500 berasal dari tiga kategori belanja. `grocery_pos` punya 485 fraud (23% dari seluruh fraud periode uji), tetapi hanya 8 yang tertangkap. Empat kategori tidak tertangkap sama sekali.
- **Definisi aturan jam malam ditetapkan setelah analisis data awal.** Jam 22–23 dimasukkan setelah melihat grafik fraud per jam. Keunggulan lapis aturan bergantung pada keputusan ini, sehingga hasil "model + aturan" tidak diklaim sebagai hasil tanpa label yang bersih.
- **Uji sensitivitas aturan bersifat perkiraan.** Skor gabungan dihitung ulang dengan bobot sederhana, bukan dengan menjalankan ulang seluruh pipeline.
- **Proporsi fraud berbeda antar periode.** Fraud di periode uji (0,39%) lebih rendah dari periode train (0,58%), sehingga perbandingan dengan sampel acak memakai proporsi periode uji.
- **Penjelasan SHAP pada Isolation Forest** menjelaskan model, belum tentu sebab sebenarnya. Kecocokannya diuji di T5.

## 6. Rekomendasi

1. **Gunakan peringkat model untuk memilih sampel audit** bila kapasitas review sampai sekitar 1.000 transaksi. Daftar 500 teratas memberi sekitar 135 temuan, dibanding sekitar 2 dari sampel acak.
2. **Jangan memakai aturan audit sebagai saringan tunggal.** Aturan saja hanya mencapai Precision@500 = 0,080.
3. **Tambahkan prosedur khusus untuk `grocery_pos` dan kategori bernominal kecil**, misalnya sampel per kategori, karena model hampir tidak menangkap fraud di sana.
4. **Uji definisi aturan pada periode terpisah sebelum dipakai.** Contohnya, pilih aturan di 3 bulan terakhir periode train, lalu ujikan sekali ke periode uji.
5. **Untuk daftar lebih dari 1.000 transaksi, pakai model tanpa aturan**, karena aturan jam malam mulai memenuhi daftar dengan transaksi normal.

## Cara menjalankan

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Mac / Linux:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

Lalu:

1. Taruh `fraudTrain.csv` dan `fraudTest.csv` di `data/raw/` (lihat [data/README.md](data/README.md)).
2. Jalankan `notebooks/01` sampai `06` berurutan.
3. `pytest` untuk mengetes fungsi Benford dan metrik.
4. `streamlit run app/streamlit_app.py` untuk membuka dashboard.

## Struktur

```
notebooks/   01_eda → 02_benford_gate → 03_rules_features → 04_anomaly_models → 05_evaluation_topk → 06_explain_report
src/triage/  benford, rules, features, models, scoring, evaluate, explain
app/         dashboard Streamlit
reports/     tabel hasil, gambar, catatan temuan
tests/       tes unit
```

## Penelitian terkait

- Heriyani (2025), [Benford's Law dan machine learning untuk deteksi kecurangan](https://etd.repository.ugm.ac.id/home/detail_pencarian_downloadfiles/1574768), UGM
- [Leveraging Benford's Law and Machine Learning for Financial Fraud Detection](https://digitalcommons.odu.edu/covacci-undergraduateresearch/2025spring/projects/7), ODU (2025)
- [Integrasi Benford's Law dan data mining untuk audit perusahaan konstruksi](https://ijtech.eng.ui.ac.id/article/view/6830), IJTech
- Lodhi (2026), [Explainable AI for Anomaly Detection in Banking Transactions](https://arxiv.org/abs/2607.13469), arXiv
- [Machine learning for journal entry testing under a review budget](https://arxiv.org/abs/2610.06133), arXiv
