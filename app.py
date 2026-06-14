import json
import joblib
import pandas as pd
import streamlit as st

num_cols = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2"
]
cat_cols = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic", "course"
]

st.set_page_config(page_title="Prediksi Kelulusan Siswa", page_icon="🎓", layout="wide")
st.title("Prediksi Kelulusan Siswa")
st.write("Aplikasi prediksi kelulusan menggunakan Logistic Regression dan Random Forest.")

@st.cache_resource
def muat_model():
    best = joblib.load("models/best_model_name.joblib")
    lr = joblib.load("models/logistic_regression.joblib")
    rf = joblib.load("models/random_forest.joblib")
    with open("models/metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    return best, {"logistic_regression": lr, "random_forest": rf}, metrics

try:
    best_model, models, metrics = muat_model()
except FileNotFoundError:
    st.error("Model belum ada. Jalankan dulu: python model.py")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Prediksi", "Evaluasi Model", "Tentang"])

with tab1:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Data Akademik")
        age = st.slider("Usia", 15, 22, 18)
        studytime = st.selectbox("Waktu Belajar/Minggu", [1, 2, 3, 4],
            format_func=lambda x: {1: "< 2 jam", 2: "2-5 jam", 3: "5-10 jam", 4: "> 10 jam"}[x])
        failures = st.selectbox("Jumlah Kegagalan Sebelumnya", [0, 1, 2, 3, 4])
        absences = st.slider("Jumlah Absen (Hari)", 0, 75, 6)
        g1 = st.slider("Nilai Periode 1 (0-100)", 0, 100, 75)
        g2 = st.slider("Nilai Periode 2 (0-100)", 0, 100, 75)
        health = st.slider("Status Kesehatan (1-5)", 1, 5, 3)
        freetime = st.slider("Waktu Luang (1-5)", 1, 5, 3)

    with col2:
        st.subheader("Data Pribadi")
        sex = st.selectbox("Jenis Kelamin", ["F", "M"],
            format_func=lambda x: "Perempuan" if x == "F" else "Laki-laki")
        address = st.selectbox("Tempat Tinggal", ["U", "R"],
            format_func=lambda x: "Kota" if x == "U" else "Desa")
        famsize = st.selectbox("Ukuran Keluarga", ["LE3", "GT3"],
            format_func=lambda x: "<= 3 orang" if x == "LE3" else "> 3 orang")
        pstatus = st.selectbox("Status Orang Tua", ["T", "A"],
            format_func=lambda x: "Tinggal bersama" if x == "T" else "Terpisah")
        medu = st.selectbox("Pendidikan Ibu", [0, 1, 2, 3, 4],
            format_func=lambda x: {0: "Tidak sekolah", 1: "SD", 2: "SMP", 3: "SMA", 4: "Sarjana"}[x], index=2)
        fedu = st.selectbox("Pendidikan Ayah", [0, 1, 2, 3, 4],
            format_func=lambda x: {0: "Tidak sekolah", 1: "SD", 2: "SMP", 3: "SMA", 4: "Sarjana"}[x], index=2)
        mjob = st.selectbox("Pekerjaan Ibu", ["teacher", "health", "services", "at_home", "other"])
        fjob = st.selectbox("Pekerjaan Ayah", ["teacher", "health", "services", "at_home", "other"])
        traveltime = st.selectbox("Waktu ke Sekolah", [1, 2, 3, 4],
            format_func=lambda x: {1: "< 15 menit", 2: "15-30 menit", 3: "30-60 menit", 4: "> 1 jam"}[x])

    with col3:
        st.subheader("Faktor Pendukung")
        schoolsup = st.selectbox("Support Sekolah", ["yes", "no"])
        famsup = st.selectbox("Support Keluarga", ["yes", "no"])
        paid = st.selectbox("Les Tambahan Berbayar", ["yes", "no"])
        activities = st.selectbox("Ekstrakurikuler", ["yes", "no"])
        higher = st.selectbox("Ingin Lanjut Kuliah", ["yes", "no"])
        internet = st.selectbox("Ada Internet di Rumah", ["yes", "no"])
        famrel = st.slider("Hubungan Keluarga (1-5)", 1, 5, 4)

    pilihan = st.selectbox("Pilih Model", ["logistic_regression", "random_forest"],
        format_func=lambda x: "Logistic Regression" if x == "logistic_regression" else "Random Forest")

    if st.button("Prediksi", type="primary", use_container_width=True):
        data = {
            "age": age, "Medu": medu, "Fedu": fedu, "traveltime": traveltime,
            "studytime": studytime, "failures": failures, "famrel": famrel,
            "freetime": freetime, "goout": 3, "Dalc": 1, "Walc": 1,
            "health": health, "absences": absences,
            "G1": g1 / 5.0, "G2": g2 / 5.0,
            "school": "GP", "sex": sex, "address": address, "famsize": famsize,
            "Pstatus": pstatus, "Mjob": mjob, "Fjob": fjob,
            "reason": "home", "guardian": "mother",
            "schoolsup": schoolsup, "famsup": famsup, "paid": paid,
            "activities": activities, "nursery": "yes", "higher": higher,
            "internet": internet, "romantic": "no", "course": "math"
        }

        df_input = pd.DataFrame([data])[num_cols + cat_cols]
        pipe = models[pilihan]
        pred = int(pipe.predict(df_input)[0])
        prob = float(pipe.predict_proba(df_input)[0][1])

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            if pred == 1:
                st.success("Prediksi: LULUS")
            else:
                st.error("Prediksi: TIDAK LULUS")
        with c2:
            st.metric("Probabilitas Lulus", f"{prob:.1%}")

        st.info("Siswa dianggap lulus jika nilai G3 >= 10 (skala 20).")

with tab2:
    st.subheader("Perbandingan Model")
    st.write(f"Model terbaik: **{best_model.replace('_', ' ').title()}**")

    rows = []
    for nama, m in metrics["models"].items():
        rows.append({
            "Model": nama.replace("_", " ").title(),
            "Accuracy": round(m["accuracy"], 3),
            "Precision": round(m["precision"], 3),
            "Recall": round(m["recall"], 3),
            "F1-Score": round(m["f1_score"], 3),
            "CV F1": round(m["cv_f1_mean"], 3),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    for nama, m in metrics["models"].items():
        with st.expander(f"Classification Report - {nama.replace('_', ' ').title()}"):
            st.code(m["classification_report"])

with tab3:
    st.markdown("""
    ### Tentang Proyek
    Proyek ini dibuat untuk memprediksi kelulusan siswa menggunakan data akademik dan sosial.

    ### Dataset
    Student Performance Dataset dari UCI ML Repository, gabungan data Matematika dan Bahasa Portugis.

    ### Model
    - Logistic Regression (baseline)
    - Random Forest (pembanding)

    ### Referensi
    - Cortez & Silva (2008). Using Data Mining to Predict Secondary School Student Performance.
    - Scikit-learn documentation.
    """)
