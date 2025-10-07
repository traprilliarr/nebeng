import re
import string
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# -------------------- FUNGSI BERSIHKAN TEKS --------------------
def clean_text(text, remove_numbers=True, remove_punct=True, remove_special=True):
    # ---------- hapus special characters ----------
    if remove_special:
        text = re.sub(r'@[A-Za-z0-9]+', '', text)  
        # woi, ini buang mention @username, biar SVM ga kepikiran nama orang, ga ngaruh ke sentimen
        text = re.sub(r'#[A-Za-z0-9]+', '', text)  
        # hashtag juga dibuang, biar fokus ke kata beneran
        text = re.sub(r'RT[\s]', '', text)  
        # kalo dari Twitter, RT (retweet) itu cuma info repost, ga penting
        text = re.sub(r"http\S+", '', text)  
        # link juga ga penting, biasanya ga ngasih info sentimen

    # ---------- hapus angka ----------
    if remove_numbers:
        text = re.sub(r'\d+', '', text)  
        # angka kayak "5 stars" atau "rating 10" kadang malah bikin ribet SVM, jadi dihapus aja

    # ---------- hapus tanda baca ----------
    if remove_punct:
        text = re.sub(r'[^\w\s]', '', text)  
        # buang semua selain huruf/angka/spasi
        text = text.translate(str.maketrans('', '', string.punctuation))  
        # hapus tanda baca tambahan biar bersih

    # ---------- hapus huruf kepanjangan ----------
    text = re.sub(r'(.)\1+', r'\1', text)  
    # misal "heyyyy" -> "hey", biar kata konsisten, ga bikin SVM bingung

    # ---------- replace newline ----------
    text = text.replace('\n', ' ')  
    # biar teks jadi satu baris, gampang tokenisasi

    return text.strip()  
    # buang spasi depan & belakang, bersih

# -------------------- FUNGSI PREPROCESSING TEKS --------------------
def preprocess_text(text, remove_stopwords=True, do_stemming=True):
    stemmer = StemmerFactory().create_stemmer() if do_stemming else None  
    # ini buat stem kata, misal "memakan" -> "makan"
    stop_words_set = set(stopwords.words('indonesian') + stopwords.words('english'))  
    # stopwords gabungan Indo & Inggris, kata umum yg ga penting

    text = clean_text(str(text))  
    # bersihin teks dulu biar ga ada noise kayak angka, link, hashtag
    text = text.lower()  
    # bikin huruf kecil semua, biar "Happy" sama "happy" dianggap sama
    tokens = word_tokenize(text)  
    # pecah teks jadi kata-kata

    # ---------- hapus stopwords ----------
    if remove_stopwords:
        tokens = [w for w in tokens if w not in stop_words_set]
        # buang kata ga penting kayak "di", "dan", "the", biar model fokus ke kata penting

    # ---------- stemming ----------
    if do_stemming:
        tokens = [stemmer.stem(w) for w in tokens]
        # ubah kata ke bentuk dasar, biar "makan", "memakan", "dimakan" jadi "makan"
        # supaya model ga bingung sama variasi kata

    return ' '.join(tokens)  
    # gabung kata lagi jadi string, siap buat ML/SVM

# -------------------- FUNGSI FILTER DATA BERDASARKAN TAHUN --------------------
def filter_by_year(df, start_year, end_year, date_column='at'):
    df[date_column] = pd.to_datetime(df[date_column], errors='coerce')  
    # ubah kolom tanggal ke datetime, kalo error jadi NaT, biar gampang filter

    clean_df = df[(df[date_column].dt.year >= start_year) & (df[date_column].dt.year <= end_year)]
    # ambil data sesuai tahun yang lo mau, misal 2021-2024

    clean_df = clean_df.dropna().drop_duplicates()  
    # buang baris kosong & duplikat, biar dataset rapi

    return clean_df
