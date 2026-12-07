"""TAHAP 3: Latih KNN (2 kelas: mengandung susu / tidak) pada data latih dan evaluasi pada data uji.

Cara pakai:
  python 3_latih_knn.py          -> latih KNN dari data latih; evaluasi pada data uji
  python 3_latih_knn.py --cv     -> tambahan: perkiraan akurasi lewat cross-validation (dari data latih saja)
"""
import csv
import json
import os
import sys

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier

import config
import fitur

NAMA = {0: "tidak mengandung susu", 1: "mengandung susu"}


def _path_relatif_kelas(path):
    norm = os.path.normpath(path)
    bagian = norm.split(os.sep)
    if len(bagian) > 1:
        return os.path.join(*bagian[1:])
    return norm


def _buat_knn():
    return KNeighborsClassifier(
        n_neighbors=config.K_TETANGGA,
        metric=config.KNN_METRIC,
        weights=config.KNN_WEIGHTS,
    )


def muat_latih():
    hist = np.load(os.path.join(config.HASIL_DIR, "hist_train.npy"))
    bovw_csv = os.path.join(config.HASIL_DIR, "daftar_latih_bovw.csv")
    sumber_csv = bovw_csv if os.path.exists(bovw_csv) else os.path.join(config.HASIL_DIR, "daftar_train.csv")
    with open(sumber_csv, encoding="utf-8") as f:
        baris = list(csv.DictReader(f))
    if len(baris) != len(hist):
        raise ValueError(
            f"Jumlah baris {sumber_csv} ({len(baris)}) tidak sama dengan hist_train.npy ({len(hist)}). "
            "Jalankan ulang 2_bangun_kamus_bovw.py."
        )
    y = np.array([int(b["label_susu"]) for b in baris])
    grup = np.array([b["jajanan"] for b in baris])
    return hist, y, grup


def laporan(y_benar, y_tebak, judul):
    cm = confusion_matrix(y_benar, y_tebak, labels=[0, 1])
    akurasi = float((y_benar == y_tebak).mean())
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    recall_susu = tp / (tp + fn) if (tp + fn) else float("nan")
    presisi_susu = tp / (tp + fp) if (tp + fp) else float("nan")
    f1_susu = (2 * presisi_susu * recall_susu / (presisi_susu + recall_susu)) if (presisi_susu + recall_susu) else 0.0

    print(f"\n=== {judul} ===")
    print(f"Akurasi            : {akurasi * 100:.1f}%  ({int((y_benar == y_tebak).sum())}/{len(y_benar)})")
    print(f"Presisi kelas susu : {presisi_susu * 100:.1f}%")
    print(f"Recall kelas susu  : {recall_susu * 100:.1f}%  (produk bersusu yang terdeteksi benar)")
    print(f"F1-Score kelas susu: {f1_susu * 100:.1f}%")
    print("Confusion matrix (baris = sebenarnya, kolom = tebakan; urutan: tidak, susu)")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_benar, y_tebak, target_names=[NAMA[0], NAMA[1]], digits=3, zero_division=0))

    return {
        "akurasi": akurasi,
        "benar": int((y_benar == y_tebak).sum()),
        "total": int(len(y_benar)),
        "presisi_susu": float(presisi_susu),
        "recall_susu": float(recall_susu),
        "f1_susu": float(f1_susu),
        "confusion_matrix": cm.tolist(),
    }


def _muat_indeks_orb():
    npz_path = os.path.join(config.HASIL_DIR, "orb_train.npz")
    csv_path = os.path.join(config.HASIL_DIR, "daftar_train.csv")
    if not (os.path.exists(npz_path) and os.path.exists(csv_path)):
        return None, {}
    npz = np.load(npz_path)
    with open(csv_path, encoding="utf-8") as f:
        indeks = {_path_relatif_kelas(r["path"]): int(r["no"]) for r in csv.DictReader(f)}
    return npz, indeks


def evaluasi_data_uji(knn, kmeans, n_latih):
    if not os.path.isdir(config.DATA_UJI_DIR):
        print(f"\n(Folder {config.DATA_UJI_DIR} belum ada, evaluasi data uji dilewati.)")
        return None
    daftar = fitur.daftar_gambar(config.DATA_UJI_DIR)
    if not daftar:
        print(f"\n(Folder {config.DATA_UJI_DIR} kosong, evaluasi data uji dilewati.)")
        return None

    npz, indeks_orb = _muat_indeks_orb()
    X, y = [], []
    pakai_cache = 0
    for d in daftar:
        rel = os.path.relpath(d["path"], config.DATA_UJI_DIR)
        if npz is not None and rel in indeks_orb:
            desc = npz[f"d{indeks_orb[rel]}"]
            pakai_cache += 1
        else:
            _, desc = fitur.ekstrak_orb(fitur.praproses(d["path"]))
        X.append(fitur.histogram_bovw(desc, kmeans))
        y.append(d["label"])

    X, y = np.vstack(X), np.array(y)
    tebak = knn.predict(X)
    proba = knn.predict_proba(X)
    idx_susu = list(knn.classes_).index(1)

    print(f"\nEvaluasi data uji ({pakai_cache}/{len(daftar)} memakai descriptor hasil ekstraksi ORB yang sudah ada).")
    ringkasan = laporan(y, tebak, f"EVALUASI DATA UJI ({len(y)} foto)")

    # Ringkasan per jajanan
    per_jajanan = {}
    for d, t in zip(daftar, tebak):
        st = per_jajanan.setdefault(d["jajanan"], [0, 0])
        st[1] += 1
        if int(t) == d["label"]:
            st[0] += 1
    print("Akurasi per jajanan (data uji):")
    for j, (b, tot) in sorted(per_jajanan.items()):
        print(f"  {j:28s}: {b}/{tot} ({b / tot * 100:.0f}%)")

    with open(os.path.join(config.HASIL_DIR, "hasil_data_uji.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "jajanan", "label_benar", "tebakan", "peluang_susu", "benar"])
        for d, t, pr in zip(daftar, tebak, proba):
            w.writerow([
                d["path"],
                d["jajanan"],
                NAMA[d["label"]],
                NAMA[int(t)],
                f"{float(pr[idx_susu]):.4f}",
                int(t == d["label"]),
            ])
    print("Rincian per foto: hasil/hasil_data_uji.csv")

    ringkasan_full = {
        "n_latih": int(n_latih),
        "n_uji": int(len(y)),
        "k": int(config.K_TETANGGA),
        "metric": config.KNN_METRIC,
        "weights": config.KNN_WEIGHTS,
        "ukuran_kamus": int(config.UKURAN_KAMUS),
        **ringkasan,
    }
    with open(os.path.join(config.HASIL_DIR, "ringkasan_evaluasi.json"), "w", encoding="utf-8") as f:
        json.dump(ringkasan_full, f, indent=2)
    print("Ringkasan evaluasi: hasil/ringkasan_evaluasi.json")
    return ringkasan_full


def cross_validation(hist, y, grup):
    knn = _buat_knn()
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
    laporan(y, cross_val_predict(knn, hist, y, cv=skf),
            "CV ACAK (foto jajanan yang sama ada di latih dan uji; cenderung terlalu optimis)")
    n_splits_g = min(7, len(set(grup)))
    if n_splits_g >= 2:
        gkf = GroupKFold(n_splits=n_splits_g)
        laporan(y, cross_val_predict(knn, hist, y, cv=gkf, groups=grup),
                "CV PER JAJANAN (jajanan di data uji tidak pernah dilihat saat latih; lebih jujur)")


def main():
    hist, y, grup = muat_latih()
    print(f"Data latih: {len(y)} foto (susu={int((y == 1).sum())}, tidak={int((y == 0).sum())}), "
          f"vektor fitur {hist.shape[1]} angka")
    print(f"Parameter KNN: k={config.K_TETANGGA}, metric={config.KNN_METRIC}, weights={config.KNN_WEIGHTS}")
    knn = _buat_knn()
    knn.fit(hist, y)
    joblib.dump(knn, os.path.join(config.HASIL_DIR, "knn.joblib"))
    print("KNN tersimpan: hasil/knn.joblib")

    kmeans = joblib.load(os.path.join(config.HASIL_DIR, "kamus_bovw.joblib"))
    evaluasi_data_uji(knn, kmeans, len(y))
    if "--cv" in sys.argv:
        cross_validation(hist, y, grup)


if __name__ == "__main__":
    main()