"""TAHAP 0: Bagi folder dataset/ menjadi data_latih/ dan data_uji/.

Pembagian dilakukan per jajanan, jadi tiap jajanan ada di kedua kelompok.
File yang isinya sama persis selalu masuk ke kelompok yang sama.
"""
import hashlib
import os
import random
import shutil

import config
import fitur


def main():
    for folder in (config.DATASET_DIR, config.DATA_UJI_DIR):
        if os.path.exists(folder):
            print(f"Folder '{folder}' sudah ada. Hapus dulu kalau mau membagi ulang.")
            return

    # kelompokkan: jajanan -> isi file (md5) -> daftar foto
    per_jajanan = {}
    for d in fitur.daftar_gambar(config.SUMBER_DIR):
        with open(d["path"], "rb") as f:
            kode = hashlib.md5(f.read()).hexdigest()
        per_jajanan.setdefault(d["jajanan"], {}).setdefault(kode, []).append(d["path"])

    rng = random.Random(config.SEED)
    total_latih = total_uji = 0
    for jajanan, isi in per_jajanan.items():
        grup = list(isi.values())
        rng.shuffle(grup)
        jumlah = sum(len(g) for g in grup)
        target_uji = round(jumlah * config.PORSI_UJI)

        n_latih = n_uji = 0
        for g in grup:
            if n_uji + len(g) <= target_uji:
                tujuan = config.DATA_UJI_DIR
                n_uji += len(g)
            else:
                tujuan = config.DATASET_DIR
                n_latih += len(g)
            for path in g:
                baru = os.path.join(tujuan, os.path.relpath(path, config.SUMBER_DIR))
                os.makedirs(os.path.dirname(baru), exist_ok=True)
                shutil.copy2(path, baru)

        print(f"{jajanan:28s} latih={n_latih:3d}  uji={n_uji:3d}")
        total_latih += n_latih
        total_uji += n_uji

    print(f"\nTotal: data latih = {total_latih}, data uji = {total_uji}")


if __name__ == "__main__":
    main()
