# -------------------- IMPORT LIBRARY --------------------
import streamlit as st  # buat bikin web app interaktif, gampang banget buat frontend
import pandas as pd  # buat olah data tabular (CSV, Excel, dll)
import numpy as np  # buat operasi matematis & array
from io import StringIO  # buat simpen buffer teks sementara
from sklearn.model_selection import train_test_split  # buat bagi data train & test
from sklearn.feature_extraction.text import TfidfVectorizer  # buat ubah teks ke fitur numerik
from imblearn.over_sampling import SMOTE  # buat atasi class imbalance (naikin data minoritas)
import matplotlib.pyplot as plt  # buat bikin plot/visualisasi
import seaborn as sns  # buat plot yang lebih cakep & gampang
from wordcloud import WordCloud  # buat bikin word cloud

# import modul sendiri
from preprocessing import preprocess_text, filter_by_year  # fungsi buat bersihin teks & filter tahun
from model import sentiment_analysis, encode_labels, svm_baseline, optimize_svm_pso  # fungsi ML

# buat nltk
import nltk
nltk.download('punkt')  # tokenizer buat pisahin kata
nltk.download('stopwords')  # kata umum yang ga penting, misal "dan", "di"

# -------------------- CONFIG HALAMAN STREAMLIT --------------------
st.set_page_config(page_title="Analisis Sentimen & Optimasi SVM", layout="wide")  # set judul & layout web
st.title("📊 Analisis Sentimen & Optimasi SVM dengan PSO")  # judul gede di halaman
st.markdown("Aplikasi ini membantu menganalisis sentimen ulasan dan mengoptimalkan SVM menggunakan PSO.")  # deskripsi singkat

# -------------------- UPLOAD DATA --------------------
st.header("1️⃣ Unggah Dataset (CSV)")  # header section
uploaded_file = st.file_uploader("Pilih file CSV dari komputer Anda", type=["csv"])  # tombol upload CSV
if uploaded_file:
    df = pd.read_csv(uploaded_file)  # baca CSV pake pandas
    st.session_state['reviews_df'] = df  # simpen dataframe ke session biar bisa dipake di step lain
    st.success("✅ File berhasil diunggah!")
    st.subheader("Preview Dataset")
    st.dataframe(df.head(10))  # tampilkan 10 baris pertama
    st.write("Info Dataset:")
    buffer = StringIO()
    df.info(buf=buffer)  # info dataframe disimpen di buffer
    st.text(buffer.getvalue())  # tampilkan info dataframe
    st.write("Statistik Deskriptif:")
    st.dataframe(df.describe(include='all'))  # tampilkan statistik singkat (mean, count, dll)

# -------------------- PREPROCESSING --------------------
st.header("2️⃣ Preprocessing Teks")
with st.expander("Pengaturan Preprocessing"):  # bisa di-expand/collapse
    remove_numbers = st.checkbox("Hapus Angka", value=True)  # opsi hapus angka
    remove_punct = st.checkbox("Hapus Tanda Baca", value=True)  # opsi hapus tanda baca
    remove_stopwords = st.checkbox("Hapus Stopwords", value=True)  # opsi hapus kata ga penting
    do_stemming = st.checkbox("Stemming", value=True)  # opsi stemming (balikin ke kata dasar)
    remove_special = st.checkbox("Hapus Karakter Khusus", value=True)  # opsi hapus simbol
    start_year = st.number_input("Tahun Awal", min_value=2000, max_value=2030, value=2021)  # filter tahun awal
    end_year = st.number_input("Tahun Akhir", min_value=2000, max_value=2030, value=2024)  # filter tahun akhir

if st.button("▶ Proses Data"):
    if 'reviews_df' not in st.session_state:  # cek apakah user udah upload CSV
        st.warning("❗ Silakan unggah file CSV terlebih dahulu.")
    else:
        st.info("⚙ Memproses data...")
        df = st.session_state['reviews_df']
        clean_df = filter_by_year(df, start_year, end_year)  # filter data berdasarkan tahun
        # bersihin teks pake fungsi preprocessing
        clean_df['text_akhir'] = clean_df['content'].apply(
            lambda x: preprocess_text(x, remove_stopwords, do_stemming)
        )
        st.session_state['processed_df'] = clean_df  # simpen ke session

        st.subheader("Perbandingan Teks Sebelum & Sesudah Preprocessing")
        col1, col2 = st.columns(2)  # bikin dua kolom biar gampang bandingin
        with col1:
            st.write("Teks Asli")
            st.dataframe(df[['content']].head(5))
        with col2:
            st.write("Teks Hasil Preprocessing")
            st.dataframe(clean_df[['text_akhir']].head(5))
        st.success("✅ Preprocessing selesai!")  # notifikasi berhasil

# -------------------- SENTIMENT ANALYSIS --------------------
st.header("3️⃣ Analisis Sentimen")
if st.button("▶ Analisis Sentimen"):
    if 'processed_df' not in st.session_state:  # cek dulu udah preprocessing belum
        st.warning("❗ Silakan lakukan preprocessing terlebih dahulu.")
    else:
        st.info("🔍 Melakukan analisis sentimen...")
        df = st.session_state['processed_df']
        df['polarity'] = df['text_akhir'].apply(sentiment_analysis)  # hitung sentimen tiap teks
        df, le = encode_labels(df)  # encode label jadi numerik
        st.session_state['processed_df'] = df  # simpen ke session lagi

        st.subheader("Distribusi Sentimen")
        st.bar_chart(df['polarity'].value_counts())  # tampilkan chart jumlah tiap sentimen

# -------------------- SVM + PSO --------------------
st.header("4️⃣ Optimasi SVM dengan PSO")
with st.expander("Pengaturan SVM & PSO"):
    initial_C = st.number_input("C Awal", value=1.0)  # parameter C SVM
    initial_gamma = st.number_input("Gamma Awal", value=0.1)  # parameter gamma SVM
    n_particles = st.number_input("Jumlah Partikel", value=10)  # jumlah partikel PSO
    iterations = st.number_input("Iterasi", value=20)  # iterasi PSO
    c1 = st.number_input("c1 (PSO)", value=1.5)  # parameter PSO
    c2 = st.number_input("c2 (PSO)", value=1.5)  # parameter PSO
    w = st.number_input("w (PSO)", value=0.7)  # inertia weight PSO

if st.button("▶ Latih SVM dengan PSO"):
    if 'processed_df' not in st.session_state:
        st.warning("❗ Silakan lakukan analisis sentimen terlebih dahulu.")
    else:
        st.info("⚙ Melatih SVM dengan PSO...")
        df = st.session_state['processed_df']
        # bagi data train & test
        X_train, X_test, y_train, y_test = train_test_split(
            df['text_akhir'], df['label'], test_size=0.2, random_state=42
        )
        # ubah teks jadi numerik
        vectorizer = TfidfVectorizer(max_features=5000, min_df=5)
        X_train_tfidf = vectorizer.fit_transform(X_train).toarray()
        X_test_tfidf = vectorizer.transform(X_test).toarray()
        smote = SMOTE(random_state=42)  # atasi imbalance
        X_res, y_res = smote.fit_resample(X_train_tfidf, y_train)

        # Baseline SVM
        baseline_model, baseline_pred, baseline_metrics = svm_baseline(
            X_res, y_res, X_test_tfidf, y_test, initial_C, initial_gamma
        )

        # Optimized SVM pake PSO
        final_model, final_pred, optimized_metrics, best_C, best_gamma = optimize_svm_pso(
            X_res, y_res, X_test_tfidf, y_test,
            n_particles, iterations, c1, c2, w
        )

        st.subheader("Hasil Evaluasi Model")
        st.write(f"🔹 Parameter Terbaik: C={best_C:.4f}, Gamma={best_gamma:.4f}")
        results = pd.DataFrame({
            'Model': ['SVM Awal', 'SVM Optimasi (PSO)'],
            'C': [initial_C, best_C],
            'Gamma': [initial_gamma, best_gamma],
            'Akurasi': [baseline_metrics['Accuracy'], optimized_metrics['Accuracy']],
            'F1 Score': [baseline_metrics['F1 Score'], optimized_metrics['F1 Score']]
        })
        st.dataframe(results)

        st.subheader("Confusion Matrix")
        fig, axes = plt.subplots(1, 2, figsize=(12,5))
        sns.heatmap(confusion_matrix(y_test, baseline_pred), annot=True, fmt='d', ax=axes[0], cmap='Blues')
        axes[0].set_title("SVM Awal")
        sns.heatmap(confusion_matrix(y_test, final_pred), annot=True, fmt='d', ax=axes[1], cmap='Oranges')
        axes[1].set_title("SVM Optimasi")
        st.pyplot(fig)

# -------------------- VISUALISASI TAMBAHAN --------------------
st.header("5️⃣ Visualisasi Tambahan")
if st.button("▶ Tampilkan Visualisasi"):
    if 'processed_df' not in st.session_state:
        st.warning("❗ Silakan selesaikan analisis sentimen terlebih dahulu.")
    else:
        df = st.session_state['processed_df']
        df['month'] = df['at'].dt.to_period('M')  # ambil info bulan dari tanggal
        sentiment_time = df.groupby(['month', 'polarity']).size().unstack(fill_value=0)
        st.subheader("Tren Sentimen dari Waktu ke Waktu")
        st.line_chart(sentiment_time)  # line chart tren sentimen

        st.subheader("Word Cloud Sentimen")
        fig, axes = plt.subplots(1,3, figsize=(18,5))
        # gabung teks berdasarkan polarity
        pos_text = ' '.join(df[df['polarity']=='positive']['text_akhir'])
        neu_text = ' '.join(df[df['polarity']=='neutral']['text_akhir'])
        neg_text = ' '.join(df[df['polarity']=='negative']['text_akhir'])
        axes[0].imshow(WordCloud(width=400, height=300, background_color='white').generate(pos_text))
        axes[0].set_title('Kata Positif')
        axes[0].axis('off')
        axes[1].imshow(WordCloud(width=400, height=300, background_color='white').generate(neu_text))
        axes[1].set_title('Kata Netral')
        axes[1].axis('off')
        axes[2].imshow(WordCloud(width=400, height=300, background_color='white').generate(neg_text))
        axes[2].set_title('Kata Negatif')
        axes[2].axis('off')
        st.pyplot(fig)
