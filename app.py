
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime


# ==================================================
# 1. KONFIGURASI HALAMAN
# ==================================================

st.set_page_config(
    page_title="Room Occupancy Detection",
    layout="wide"
)


# ==================================================
# 2. LOAD MODEL RANDOM FOREST
# ==================================================

@st.cache_resource
def load_model():
    model_path = (
        Path(__file__).parent
        / "models"
        / "OccupationDetectionModel.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "File model tidak ditemukan di folder models!"
        )

    return joblib.load(model_path)


# ==================================================
# 3. FUNGSI FEATURE ENGINEERING
# ==================================================

def get_part_of_day(x):

    if x <= 4:
        return 5  # late night

    elif 4 < x <= 8:
        return 0  # early morning

    elif 8 < x <= 12:
        return 1  # morning

    elif 12 < x <= 16:
        return 2  # afternoon

    elif 16 < x <= 20:
        return 3  # evening

    elif 20 < x <= 24:
        return 4  # night


# ==================================================
# 4. JUDUL APLIKASI
# ==================================================

st.title("Room Occupancy Detection")

st.write(
    """
    Aplikasi ini digunakan untuk memprediksi kondisi
    ruangan berdasarkan data sensor lingkungan
    menggunakan algoritma Random Forest.
    """
)

st.divider()


# ==================================================
# 5. INPUT DATA
# ==================================================

st.subheader("1. Input Data Sensor")

st.write(
    "Masukkan informasi waktu dan nilai sensor "
    "untuk melakukan prediksi okupansi ruangan."
)

with st.form("occupancy_form"):

    # Input tanggal dan waktu
    st.markdown("**Informasi Waktu**")

    col1, col2 = st.columns(2)

    with col1:
        input_date = st.date_input(
            "Tanggal",
            min_value=datetime(2015, 1, 1).date(),
            max_value=datetime.now().date(),
            value=datetime.now().date()
        )

    with col2:
        input_time = st.time_input(
            "Waktu",
            value=datetime.now().time().replace(
                second=0,
                microsecond=0
            )
        )

    st.markdown("**Data Sensor**")

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.number_input(
            "Temperature (°C)",
            value=23.0,
            step=0.1
        )

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=27.0,
            step=0.1
        )

        light = st.number_input(
            "Light",
            min_value=0.0,
            value=400.0,
            step=1.0
        )

    with col2:
        co2 = st.number_input(
            "CO2 (ppm)",
            min_value=0.0,
            value=600.0,
            step=1.0
        )

        humidity_ratio = st.number_input(
            "Humidity Ratio",
            min_value=0.0,
            value=0.004,
            step=0.0001,
            format="%.4f"
        )

    # Tombol prediksi
    submit = st.form_submit_button(
        "Prediksi Occupancy",
        use_container_width=True
    )


# ==================================================
# 6. PROSES PREDIKSI
# ==================================================

if submit:

    st.divider()

    try:

        # --------------------------------------------------
        # A. MEMBENTUK DATA INPUT
        # --------------------------------------------------

        input_datetime = datetime.combine(
            input_date,
            input_time
        )

        input_data = pd.DataFrame({
            "date": [input_datetime],
            "Temperature": [temperature],
            "Humidity": [humidity],
            "Light": [light],
            "CO2": [co2],
            "HumidityRatio": [humidity_ratio]
        })


        # --------------------------------------------------
        # B. FEATURE ENGINEERING
        # --------------------------------------------------

        input_data["hour_of_the_day"] = (
            input_data["date"].dt.hour
        )

        input_data["part_of_the_day"] = (
            input_data["hour_of_the_day"].apply(
                get_part_of_day
            )
        )


        # --------------------------------------------------
        # C. MENAMPILKAN HASIL FEATURE ENGINEERING
        # --------------------------------------------------

        st.subheader("2. Feature Engineering")

        st.write(
            "Data waktu diolah menjadi fitur "
            "hour_of_the_day dan part_of_the_day."
        )

        feature_engineering = input_data[
            [
                "hour_of_the_day",
                "part_of_the_day"
            ]
        ]

        st.dataframe(
            feature_engineering,
            use_container_width=True,
            hide_index=True
        )


        # --------------------------------------------------
        # D. ANOVA FEATURE SELECTION
        # --------------------------------------------------

        st.subheader("3. ANOVA Feature Selection")

        # Lima fitur final dari hasil ANOVA notebook.
        # Tidak dilakukan perhitungan ANOVA ulang.

        selected_features = [
            "Light",
            "CO2",
            "Temperature",
            "part_of_the_day",
            "HumidityRatio"
        ]

        X_selected = input_data[selected_features]

        st.write(
            "Model menggunakan lima fitur terpilih "
            "berdasarkan hasil seleksi ANOVA pada notebook."
        )

        st.dataframe(
            X_selected,
            use_container_width=True,
            hide_index=True
        )


        # --------------------------------------------------
        # E. RANDOM FOREST PREDICTION
        # --------------------------------------------------

        st.subheader("4. Random Forest Prediction")

        model = load_model()

        # Memastikan urutan fitur sesuai model
        if hasattr(model, "feature_names_in_"):

            expected_features = list(
                model.feature_names_in_
            )

            if expected_features != selected_features:

                raise ValueError(
                    "Urutan fitur tidak sesuai dengan model. "
                    f"Model membutuhkan: {expected_features}"
                )

        # Melakukan prediksi
        prediction = model.predict(X_selected)[0]


        # --------------------------------------------------
        # F. MENGHITUNG PROBABILITAS
        # --------------------------------------------------

        probabilities = model.predict_proba(
            X_selected
        )[0]

        predicted_class_index = list(
            model.classes_
        ).index(prediction)

        probability = (
            probabilities[predicted_class_index] * 100
        )


        # --------------------------------------------------
        # G. MENAMPILKAN HASIL PREDIKSI
        # --------------------------------------------------

        st.divider()

        st.subheader("5. Hasil Prediksi Room Occupancy")

        col1, col2 = st.columns(2)

        with col1:

            if prediction == 1:

                st.success(
                    "### 🟢 Ruangan Terisi (Occupied)"
                )

            elif prediction == 0:

                st.info(
                    "### 🔵 Ruangan Kosong (Not Occupied)"
                )

            else:

                st.warning(
                    f"Hasil prediksi: {prediction}"
                )

        with col2:

            st.metric(
                label="Probabilitas Prediksi",
                value=f"{probability:.2f}%"
            )

        # Progress bar probabilitas
        st.write("Tingkat keyakinan prediksi model")

        st.progress(
            int(round(probability))
        )

        # --------------------------------------------------
        # H. RINGKASAN HASIL
        # --------------------------------------------------

        with st.expander("Lihat Detail Data Prediksi"):

            st.write("Data sensor yang dimasukkan:")

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

            st.write("Lima fitur yang digunakan model:")

            st.dataframe(
                X_selected,
                use_container_width=True,
                hide_index=True
            )

            st.write(
                "Probabilitas setiap kelas:"
            )

            probability_data = pd.DataFrame({
                "Kelas": model.classes_,
                "Probabilitas (%)": [
                    round(p * 100, 2)
                    for p in probabilities
                ]
            })

            st.dataframe(
                probability_data,
                use_container_width=True,
                hide_index=True
            )


    except FileNotFoundError as e:

        st.error(str(e))

    except Exception as e:

        st.error(
            f"Terjadi kesalahan saat prediksi: {e}"
        )


# ==================================================
# 7. FOOTER
# ==================================================

st.divider()

st.caption(
    "Room Occupancy Detection | "
    "Random Forest Classification"
)
