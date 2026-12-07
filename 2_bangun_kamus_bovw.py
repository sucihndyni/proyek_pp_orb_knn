"""TAHAP 2: Ubah descriptor ORB data latih menjadi vektor fitur BoVW (Bag of Visual Words).

Menggunakan hasil ekstraksi fitur ORB yang sudah ada (hasil/orb_train.npz &
hasil/daftar_train.csv) tanpa mengubah tahapan maupun hasil ekstraksi fitur.
Jika folder data_latih/ sudah dibuat oleh 0_bagi_dataset.py, kamus BoVW dan
hist_train hanya dibangun dari foto-foto pada data_latih/ (tanpa kebocoran data uji).
"""
import csv
import os

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans

import config
import fitur


def _path_relatif_kelas(path):
    """Ambil path relatif di bawah folder root (mis. dataset/ atau data_latih/)."""
    norm = os.path.normpath(path)
    bagian = norm.split(os.sep)
    if len(bagian) > 1:
        return os.path.join(*bagian[1:])
    return norm


def _muat_descriptor_latih():
    npz = np.load(os.path.join(config.HASIL_DIR, "orb_train.npz"))
    daftar_csv_path = os.path.join(config.HASIL_DIR, "daftar_train.csv")
    with open(daftar_csv_path, encoding="utf-8") as f:
        baris_csv = list(csv.DictReader(f))

    indeks_orb = {}
    for r in baris_csv:
        indeks_orb[_path_relatif_kelas(r["path"])] = (int(r["no"]), int(r["jumlah_keypoint"]))

    if os.path.isdir(config.DATASET_DIR):
        daftar_latih = fitur.daftar_gambar(config.DATASET_DIR)
        desc_list = []
        baris_latih = []
        pakai_cache = 0
        for i, d in enumerate(daftar_latih):
            rel = os.path.relpath(d["path"], config.DATASET_DIR)
            if rel in indeks_orb:
                idx_lama, _ = indeks_orb[rel]
                desc = npz[f"d{idx_lama}"]
                pakai_cache += 1
            else:
                _, desc = fitur.ekstrak_orb(fitur.praproses(d["path"]))
            desc_list.append(desc)
            baris_latih.append([i, d["path"], d["label"], d["jajanan"], len(desc)])
        print(f"Data latih: {len(daftar_latih)} foto "
              f"({pakai_cache} memakai descriptor hasil ekstraksi ORB yang sudah ada).")
        return desc_list, baris_latih

    desc_list = [npz[f"d{int(r['no'])}"] for r in baris_csv]
    baris_latih = [
        [int(r["no"]), r["path"], int(r["label_susu"]), r["jajanan"], int(r["jumlah_keypoint"])]
        for r in baris_csv
    ]
    print(f"Folder '{config.DATASET_DIR}' belum ada; memakai seluruh {len(desc_list)} data dari daftar_train.csv.")
    return desc_list, baris_latih


def main():
    desc_list, baris_latih = _muat_descriptor_latih()

    rng = np.random.RandomState(0)
    sampel = []
    for desc in desc_list:
        if len(desc) == 0:
            continue
        ambil = rng.choice(len(desc), size=min(config.SAMPEL_PER_GAMBAR, len(desc)), replace=False)
        sampel.append(desc[ambil])
    sampel = fitur.ke_bit(np.vstack(sampel))
    print(f"Membangun kamus BoVW dari {len(sampel)} descriptor latih (256 bit), {config.UKURAN_KAMUS} kata visual ...")

    kmeans = MiniBatchKMeans(n_clusters=config.UKURAN_KAMUS, random_state=0, n_init=3, batch_size=2048)
    kmeans.fit(sampel)
    joblib.dump(kmeans, os.path.join(config.HASIL_DIR, "kamus_bovw.joblib"))

    hist = np.vstack([fitur.histogram_bovw(d, kmeans) for d in desc_list])
    np.save(os.path.join(config.HASIL_DIR, "hist_train.npy"), hist)
    with open(os.path.join(config.HASIL_DIR, "hist_train.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([f"kata_{j}" for j in range(hist.shape[1])])
        w.writerows(np.round(hist, 5).tolist())

    with open(os.path.join(config.HASIL_DIR, "daftar_latih_bovw.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no", "path", "label_susu", "jajanan", "jumlah_keypoint"])
        w.writerows(baris_latih)

    print("Vektor fitur data latih:", hist.shape, "(jumlah foto latih x ukuran kamus)")
    print("Tersimpan: kamus_bovw.joblib, hist_train.npy, hist_train.csv, daftar_latih_bovw.csv")


if __name__ == "__main__":
    main()