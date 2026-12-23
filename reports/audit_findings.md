# Catatan temuan (kertas kerja)

Isi selama menjalankan notebook. Ringkasannya dipindah ke README bagian 4.

## Keputusan desain

- **Aturan jam malam:** 22.00–05.59 (`night_hours: [22, 23, 0, 1, 2, 3, 4, 5]`). Definisi diambil dari kebiasaan umum, bukan dari label. Konfigurasi awal hanya 00.00–05.59.
- **Aturan lain:** nominal bulat = kelipatan $10; batas nominal $100 / $500 / $1.000 (tepat di bawah = dalam 5%); beruntun = ≥ 3 transaksi lain dalam 1 jam; jauh = ≥ 100 km.

## Notebook 01, EDA

- Jumlah baris train / test: 1.296.675 / 555.719 (total 1.852.394)
- Periode: train 1 Jan 2019 – 21 Jun 2020; test 21 Jun – 31 Des 2020
- Kartu / merchant: 983 kartu di train, 924 di test; 693 merchant (deskripsi Kaggle menyebut 800)
- Proporsi fraud train / test: 0,58% (7.506) / 0,39% (2.145)
- Pola nominal: fraud bergerombol di tiga pita (~$20, ~$300, $700–1.000) dan hampir tidak ada di atas ~$1.300; normal menumpuk di ~$10 dan $50–100. Pola serapi ini menandakan data hasil generator.
- Kategori paling rawan: shopping_net 1,6%, misc_net 1,3%, grocery_pos 1,3%; kategori lain di bawah 0,7%.
- Jam paling rawan: 22–23 (~2,5%) dan 00–03 (~1,3%); jam 04–21 sekitar 0,1%.

## Notebook 02, gerbang Benford

- MAD digit pertama, transaksi normal: 0,0330 (n = 1.289.169) → nonconformity, sekitar 2,2 kali batas Nigrini (0,015)
- MAD dua digit pertama, transaksi normal: 0,00334 → nonconformity, sekitar 1,5 kali batas Nigrini (0,0022)
- Tidak ada transaksi normal di bawah $1, jadi seluruh transaksi normal train ikut diuji.
- Pola: awalan 1 dan 2 lebih sedikit dari harapan (±24% dan ±12% vs 30% dan 18%); awalan 4–9 hampir rata ±10%. Dua digit pertama datar di ±1% pada rentang 25–75, tanda nominal diundi dalam batas tertentu.
- Per kategori: 13 dari 14 kategori nonconformity, hanya personal_care marginal (MAD 0,0145). Terparah gas_transport (MAD 0,121), karena nominal isi bensin berada di rentang sempit.
- Fraud (deskriptif, memakai label): MAD 0,057, nonconformity, sekitar 1,7 kali penyimpangan transaksi normal. Sejalan dengan fraud yang bergerombol di tiga pita nominal.
- **Keputusan: sinyal Benford TIDAK dipakai. Lapis 1 hanya berisi aturan audit.** T3 diartikan ulang sebagai pengaruh lapis aturan audit.

## Notebook 03, aturan dan fitur

- Bug diperbaiki: jendela waktu 1 jam dan 24 jam sempat terbaca sekitar 42 hari karena beda satuan waktu (pandas 3 memakai mikrodetik). Setelah perbaikan, n_txn_1h median 0 (maks 8) dan n_txn_24h median 3 (maks 35).
- Perbandingan dengan kebiasaan kartu baru dihitung setelah kartu punya ≥ 5 transaksi; amt_z_card dibatasi ±20.
- Proporsi transaksi yang ditandai tiap aturan: jam malam 30,0%; jauh dari rumah 23,4%; tepat di bawah batas 1,9%; beruntun 0,34%; nominal bulat 0,09%.
- dist_km tersebar 0–152 km (median 78 km), tampaknya merchant ditempatkan acak di sekitar alamat pemilik kartu, jadi aturan jarak kemungkinan lemah.

## Notebook 04–05, model dan evaluasi

## Notebook 04–05, model dan evaluasi

## Notebook 04–05, model dan evaluasi

- Catatan: hasil di bawah dari run setelah perbaikan bug n_txn. Tabel notebook 05 sebelumnya memakai skor lama dan tidak dipakai.
- Detektor kedua yang dipakai: ecod
- Precision@500 tiap pembanding:
    - random: 0,000 (harapan acak 0,0039, sekitar 2 dari 500)
    - rules_only: 0,080 (40 fraud)
    - iforest_only: 0,322 (161 fraud)
    - models_only: 0,270 (135 fraud), sekitar 70 kali acak
    - full: 0,410 (205 fraud), sekitar 106 kali acak
    - xgb_labeled: 1,000 (500 fraud)
- Precision@k full: 0,470 / 0,410 / 0,325 / 0,099 (k = 100 / 500 / 1.000 / 5.000)
- Precision@k models_only: 0,260 / 0,270 / 0,265 / 0,168
- ECOD tidak menambah: Isolation Forest saja lebih tinggi dari gabungan IF + ECOD di semua k dan di average precision (0,153 vs 0,129). Sistem utama tidak diganti, karena keputusan itu akan memakai hasil test.
- Di k=5.000, full (0,099) kalah dari models_only (0,168).
- RQ3, full vs models_only di k=500: +0,140 (0,410 vs 0,270)
- RQ4 di k=500: full / xgb = 0,41; models_only / xgb = 0,27
- Average precision / ROC-AUC: iforest 0,153 / 0,900; models_only 0,129 / 0,897; full 0,125 / 0,905; xgb 0,919 / 0,998
- Kategori di top-500 full: shopping_net 116/506 (23%), shopping_pos 31/213 (15%), misc_net 38/267 (14%), misc_pos 4/72, entertainment 3/59, home 2/67, grocery_pos 8/485 (2%), gas_transport 1/154, food_dining 1/54, health_fitness 1/52. Tiga kategori teratas = 185 dari 205 temuan (90%).
- Tidak tertangkap sama sekali: grocery_net, kids_pets, travel, personal_care
- XGBoost sempurna sampai k=1.000 (ROC-AUC 0,998): fraud di data simulasi sangat mudah dikenali bila label tersedia.
- Uji sensitivitas aturan (perkiraan, P@500; models_only = 0,270):
    - Hanya jam malam 22–05: 0,522. Semua aturan: 0,400. Semua kecuali jam malam: 0,132.
    - Jam malam definisi awal 00–05: 0,190, lebih rendah dari tanpa aturan.
    - Aturan lain sendirian tidak membantu di k=500: bawah batas 0,268; jauh 0,232; bulat 0,218; beruntun 0,164.
    - Kesimpulan: keunggulan lapis aturan hampir seluruhnya dari jam malam, dan bergantung pada jam 22–23 yang dimasukkan setelah melihat EDA. Hasil utama yang bersih adalah models_only.
    - Aturan tidak dipilih ulang berdasarkan tabel ini, karena dihitung pada data test.

## Notebook 06, penjelasan

- Tanda SHAP sudah dicek: korelasi total SHAP vs skor anomali −0,998 (negatif, benar)
- Spearman rho RQ5: −0,04 (p = 0,899, dari 14 fitur), tidak ada kecocokan di seluruh data
    - Cocok (penting dan membedakan): n_txn_1h (SHAP 0,32 / SMD 0,80), amt_vs_card_mean (0,23 / 1,89), log_amt (0,23 / 1,41)
    - Penting bagi model tapi tidak membedakan: is_weekend (0,27 / 0,05), log_city_pop (0,21 / 0,01), dist_km (0,20 / 0,01), category_freq (0,22 / 0,06)
    - Membedakan tapi kurang dipakai: amt_z_card (0,18 / 1,98), is_new_category (0,04 / 0,63)
- Fitur yang paling sering muncul di kartu alasan (top-500, beeswarm): amt_vs_card_mean, n_txn_1h, amt_z_card, log_amt, semuanya fitur yang membedakan fraud
- Pola 10 teratas: nominal $877–$1.160, 12–21 kali rata-rata kartu, 2–4 transaksi lain dalam 1 jam, kebanyakan sekitar pukul 23.00
- Cek silang: proporsi fraud di topk_reasons.csv = 0,41, sama dengan Precision@500 full
- 10 teratas: 9 fraud, 1 bukan (peringkat #5, shopping_net, $965,76, pukul 18.41, satu-satunya yang terjadi sore hari)
- Contoh kartu alasan di README: peringkat #1 (shopping_net), #4 (misc_net), #6 (shopping_pos), semuanya fraud; plus #5 sebagai contoh salah tandai