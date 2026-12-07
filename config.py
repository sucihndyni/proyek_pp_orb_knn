"""Pengaturan proyek. Ubah di sini saja; semua skrip lain membaca file ini."""

# ---------- Lokasi folder ----------
SUMBER_DIR = "dataset"        # semua foto asli (sebelum dibagi)
DATASET_DIR = "data_latih"    # data latih (dibuat oleh 0_bagi_dataset.py)
DATA_UJI_DIR = "data_uji"     # data uji (dibuat oleh 0_bagi_dataset.py)
HASIL_DIR = "hasil"           # semua hasil disimpan di sini (dibuat otomatis)

# ---------- Pembagian data ----------
PORSI_UJI = 0.2               # 0.2 = sekitar 80% latih, 20% uji
SEED = 42                     # agar hasil acakan selalu sama

# ---------- Praproses & ORB ----------
UKURAN = (600, 800)           # (lebar, tinggi) seragam untuk semua gambar
N_FEATURES = 500              # jumlah keypoint maksimum per gambar

# ---------- Bag of Visual Words (BoVW) ----------
UKURAN_KAMUS = 200            # jumlah 'kata visual' (cluster) = panjang vektor fitur per gambar
SAMPEL_PER_GAMBAR = 200       # descriptor yang diambil acak per gambar untuk membangun kamus

# ---------- KNN ----------
K_TETANGGA = 3                # nilai k pada KNN
KNN_METRIC = "cosine"         # metrik jarak KNN ('cosine' atau 'euclidean')
KNN_WEIGHTS = "distance"      # bobot suara tetangga ('distance' atau 'uniform')
AMBANG_YAKIN = 0.0            # 0 = selalu jawab. Isi mis. 0.6 agar bila suara tetangga kurang yakin,
                              # sistem menjawab 'tidak dapat dipastikan'.
AMBANG_MIRIP = 0.70           # batas kemiripan minimum (0.70 = 70% untuk cosine) agar kemasan yang tidak
                              # ada di data latih tidak dipaksa masuk kelas aman/susu.

# ---------- Pesan keluaran ----------
PESAN_SUSU = "Produk mengandung allergen susu. Periksa komposisi pada kemasan."
PESAN_TIDAK = "Produk tidak mengandung bahan allergen susu."
PESAN_RAGU = "Tidak dapat dipastikan. Periksa komposisi pada kemasan."