
import numpy as np
import os

path = os.path.join("hasil", "orb_train.npz")

data = np.load(path)

print("Daftar data:", data.files)

for nama in data.files:
    desc = data[nama]
    print(f"{nama}: bentuk={desc.shape}, tipe={desc.dtype}")
    
    if len(desc) > 0:
        print("Contoh descriptor pertama:")
        print(desc[0])
        
    print("-" * 40)
