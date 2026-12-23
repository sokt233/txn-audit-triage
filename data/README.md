# Data

File CSV tidak disimpan di repo. Cara mengambilnya:

1. Buka [Credit Card Transactions Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection) di Kaggle (perlu login).
2. Unduh dan ekstrak `fraudTrain.csv` dan `fraudTest.csv`.
3. Taruh keduanya di `data/raw/`.

Atau lewat Kaggle CLI:

```bash
kaggle datasets download -d kartik2112/fraud-detection -p data/raw --unzip
```

Data ini simulasi (generator Sparkov), periode 1 Jan 2019 sampai 31 Des 2020, 1.000 nasabah dan 800 merchant. Cek lisensinya di halaman Kaggle sebelum dipakai ulang.

`data/processed/` diisi otomatis oleh notebook (file parquet).
