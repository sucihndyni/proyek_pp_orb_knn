# Jalankan dari folder proyek: python eksperimen.py
import numpy as np, importlib, config, fitur, joblib
from sklearn.neighbors import KNeighborsClassifier as K
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
m = importlib.import_module("3_latih_knn")
X, y, g = m.muat_latih()
print("k metric weights cv_acak cv_per_jajanan")
for k in (1,3,5,7):
    for met, w in (("euclidean","uniform"),("cosine","distance")):
        c = K(n_neighbors=k, metric=met, weights=w)
        a = (cross_val_predict(c,X,y,cv=StratifiedKFold(4,shuffle=True,random_state=0))==y).mean()
        b = (cross_val_predict(c,X,y,cv=GroupKFold(7),groups=g)==y).mean()
        print(k, met, w, round(a*100,1), round(b*100,1))
knn = joblib.load("hasil/knn.joblib"); km = joblib.load("hasil/kamus_bovw.joblib")
T = np.vstack([fitur.histogram_bovw(fitur.ekstrak_orb(fitur.praproses(d["path"]))[1], km) for d in fitur.daftar_gambar(config.DATA_UJI_DIR)])
s = 1 - knn.kneighbors(T)[0][:,0]
print("uji: kemiripan min/rata/max", s.min(), s.mean(), s.max(), "di bawah ambang:", (s<config.AMBANG_MIRIP).sum())
u = []
for tr, te in GroupKFold(7).split(X,y,g):
    c = K(n_neighbors=3, metric="cosine").fit(X[tr],y[tr]); u += list(1-c.kneighbors(X[te])[0][:,0])
u = np.array(u); print("jajanan baru: min/rata/max", u.min(), u.mean(), u.max(), "ditolak:", (u<config.AMBANG_MIRIP).sum(), len(u))
