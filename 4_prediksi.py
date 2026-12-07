"""TAHAP 4: Prediksi foto baru lewat terminal.

Cara pakai:
  python 4_prediksi.py foto1.jpg foto2.jpg      -> prediksi file tertentu
  python 4_prediksi.py folder_foto              -> prediksi semua foto dalam folder
"""
import csv
import os
import sys

import joblib
import numpy as np

import config
import fitur


def kumpulkan(argumen):
    files = []
    for a in argumen:
        if os.path.isdir(a):
            for nm in sorted(os.listdir(a), key=fitur.urut_alami):
                if nm.lower().endswith(fitur.EXT):
                    files.append(os.path.join(a, nm))
        else:
            files.append(a)
    return files


def muat_daftar_latih():
    bovw_csv = os.path.join(config.HASIL_DIR, "daftar_latih_bovw.csv")
    csv_path = bovw_csv if os.path.exists(bovw_csv) else os.path.join(config.HASIL_DIR, "daftar_train.csv")
    if not os.path.exists(csv_path):
        return []
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    kmeans = joblib.load(os.path.join(config.HASIL_DIR, "kamus_bovw.joblib"))
    knn = joblib.load(os.path.join(config.HASIL_DIR, "knn.joblib"))
    daftar_latih = muat_daftar_latih()

    for path in kumpulkan(sys.argv[1:]):
        _, desc = fitur.ekstrak_orb(fitur.praproses(path))
        x = fitur.histogram_bovw(desc, kmeans).reshape(1, -1)
        proba = knn.predict_proba(x)[0]
        p_susu = float(proba[list(knn.classes_).index(1)])
        yakin = max(p_susu, 1 - p_susu)
        jarak, indeks = knn.kneighbors(x, return_distance=True)
        metrik = getattr(knn, "metric", "euclidean")
        kemiripan_teratas = max(0.0, 1.0 - float(jarak[0][0])) if metrik == "cosine" else None

        if len(desc) < 50 or yakin < config.AMBANG_YAKIN or (
            kemiripan_teratas is not None and kemiripan_teratas < getattr(config, "AMBANG_MIRIP", 0.0)
        ):
            pesan = config.PESAN_RAGU
        else:
            pesan = config.PESAN_SUSU if p_susu >= 0.5 else config.PESAN_TIDAK

        print(f"\nFoto        : {path}")
        print(f"Keypoint ORB: {len(desc)} | suara tetangga 'susu': {p_susu * 100:.1f}%")
        if len(desc) < 50:
            print("Peringatan  : keypoint sangat sedikit, hasil kurang dapat diandalkan.")
        if kemiripan_teratas is not None and kemiripan_teratas < getattr(config, "AMBANG_MIRIP", 0.0):
            print(f"Peringatan  : kemiripan tertinggi hanya {kemiripan_teratas * 100:.1f}% (< {config.AMBANG_MIRIP * 100:.0f}%), kemasan kemungkinan belum ada di data latih.")
        if daftar_latih:
            print("Tetangga KNN:")
            for rank, (jrk, idx) in enumerate(zip(jarak[0], indeks[0]), start=1):
                if idx < len(daftar_latih):
                    row = daftar_latih[idx]
                    lbl = "Mengandung Susu" if int(row["label_susu"]) == 1 else "Tidak Mengandung Susu"
                    if metrik == "cosine":
                        kemiripan = max(0.0, 1.0 - float(jrk)) * 100
                        print(f"  #{rank} {row['jajanan']} ({lbl}) - kemiripan {kemiripan:.1f}%")
                    else:
                        print(f"  #{rank} {row['jajanan']} ({lbl}) - jarak {float(jrk):.4f}")
        print("Hasil       :", pesan)


if __name__ == "__main__":
    main()