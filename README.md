# Yelp Dataset - EDA & Preprocessing (ABSA)
Repositori ini berisi kode untuk analisis (EDA) dan preprocessing dataset Yelp. Bagian EDA dan preprocessing dibuat di file yang terpisah.

## Daftar File Utama

- `eda_yelp_absa.py` — script Python untuk memproses (merge) dan menjalankan EDA pada dataset Yelp.
- `eda_yelp_absa.ipynb` — notebook khusus untuk **EDA** (dipisah dari preprocessing).
- `eda_yelp_absa_preprocessing.ipynb` — notebook khusus untuk **preprocessing** data.

## Syarat Sebelum Menjalankan Kode
Dataset mentah tidak ikut di-upload ke GitHub karena ukurannya besar. Sebelum menjalankan kode, unduh dulu **Yelp Open Dataset** dan taruh kelima file `.json` berikut di dalam folder utama repo ini (sejajar dengan file `.py` dan `.ipynb`):
- `yelp_academic_dataset_business.json`
- `yelp_academic_dataset_checkin.json`
- `yelp_academic_dataset_review.json`
- `yelp_academic_dataset_tip.json`
- `yelp_academic_dataset_user.json`

Folder output (seperti `eda_outputs/`) juga tidak di-upload dan akan terbentuk sendiri saat kode dijalankan.
