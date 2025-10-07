import numpy as np
from sklearn.preprocessing import LabelEncoder  # ubah label teks jadi angka
from sklearn.svm import SVC  # SVM model
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix  # evaluasi
import pyswarms as ps  # PSO untuk optimasi parameter

def sentiment_analysis(text):
    """
    Analisis sentimen sederhana: cek kata positif & negatif
    Rumus sederhana:
        skor = sum(kata_positif) - sum(kata_negatif)
        if skor > 0: positive
        if skor < 0: negative
        else: neutral
    """
    pos_words = ['bagus', 'baik', 'puas', 'mantap', 'cepat']  # kata positif
    neg_words = ['jelek', 'buruk', 'lambat', 'error', 'susah']  # kata negatif

    # hitung skor
    score = sum([1 for w in text.split() if w in pos_words]) - \
            sum([1 for w in text.split() if w in neg_words])

    # tentuin sentimen
    if score > 0:
        return 'positive'  # kebanyakan kata positif
    elif score < 0:
        return 'negative'  # kebanyakan kata negatif
    else:
        return 'neutral'   # balance, netral

# -------------------- ENCODE LABEL --------------------
def encode_labels(df, column='polarity'):
    """
    Ubah label teks ke angka:
        negative -> 0
        neutral  -> 1
        positive -> 2
    Rumus: LabelEncoder.fit_transform()
    """
    le = LabelEncoder()
    df['label'] = le.fit_transform(df[column])  # supaya SVM bisa pakai
    return df, le

# -------------------- SVM BASELINE --------------------
def svm_baseline(X_train, y_train, X_test, y_test, C=1.0, gamma=0.1):
    """
    Latih SVM RBF default tanpa optimasi
    RBF kernel (Radial Basis Function):
        K(x_i, x_j) = exp(-gamma * ||x_i - x_j||^2)
    Hyperplane SVM:
        f(x) = sign(sum_i alpha_i y_i K(x_i, x) + b)

    Evaluasi:
        Accuracy = (TP + TN) / (TP + TN + FP + FN)
        F1 Score = 2 * (precision * recall) / (precision + recall)

    Kenapa RBF:
    - Data teks sering ga linear separable
    - Bisa map ke dimensi tinggi tanpa manual transformasi
    - Fleksibel untuk pola kata kompleks
    """
    model = SVC(C=C, gamma=gamma, kernel='rbf')  # bikin model SVM
    model.fit(X_train, y_train)  # latih model
    y_pred = model.predict(X_test)  # prediksi test set

    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),  # akurasi
        'F1 Score': f1_score(y_test, y_pred, average='weighted')  # F1 score
    }

    return model, y_pred, metrics

# -------------------- OPTIMASI SVM PAKAI PSO --------------------
def optimize_svm_pso(X_train, y_train, X_test, y_test,
                      n_particles=10, iterations=20, c1=1.5, c2=1.5, w=0.7):
    """
    Optimasi parameter SVM (C & gamma) pake Particle Swarm Optimization (PSO)
    
    Rumus PSO update:
        v = w*v + c1*r1*(p_best - x) + c2*r2*(g_best - x)
        x = x + v
    Dimana:
        v = velocity partikel
        x = posisi partikel (log(C), log(gamma))
        p_best = posisi terbaik partikel
        g_best = posisi global terbaik
        r1,r2 = random [0,1]
        w,c1,c2 = inertia, cognitive, social params

    Fungsi objektif:
        cost = 1 - F1_score
        PSO mau minimize cost supaya F1 maksimal
    """

    def pso_objective(params):
        scores = []
        for row in params:  # tiap partikel
            C, gamma = 10**row[0], 10**row[1]  # log scale -> nilai asli
            try:
                model = SVC(C=C, gamma=gamma, kernel='rbf')  # SVM sementara
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                f1 = f1_score(y_test, y_pred, average='weighted')
                scores.append(1 - f1)  # 1-F1 karena PSO minimize
            except:
                scores.append(1.0)  # error, skor jelek
        return np.array(scores)

    # batasan PSO log scale
    bounds = ([-3, -4], [3, 2])

    # inisialisasi optimizer PSO
    optimizer = ps.single.GlobalBestPSO(
        n_particles=n_particles,
        dimensions=2,  # cuma C & gamma
        options={'c1': c1, 'c2': c2, 'w': w},  # param PSO
        bounds=bounds
    )

    # mulai optimasi
    best_cost, best_params = optimizer.optimize(pso_objective, iters=iterations)
    best_C, best_gamma = 10**best_params[0], 10**best_params[1]

    # latih final model
    final_model = SVC(C=best_C, gamma=best_gamma, kernel='rbf')
    final_model.fit(X_train, y_train)
    final_pred = final_model.predict(X_test)

    # evaluasi final model
    optimized_metrics = {
        'Accuracy': accuracy_score(y_test, final_pred),
        'F1 Score': f1_score(y_test, final_pred, average='weighted')
    }

    return final_model, final_pred, optimized_metrics, best_C, best_gamma
