
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from datetime import datetime
from uuid import uuid4


# ==================================================
# 1. KONFIGURASI HALAMAN
# ==================================================

st.set_page_config(
    page_title="Room Occupancy Detection",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f3f8fc 0%, #f8fafc 300px, #f8fafc 100%);
    }
    .block-container {
        max-width: 1180px;
        padding-top: 2.2rem;
        padding-bottom: 3rem;
    }
    h1, h2, h3 {
        color: #17324d;
        letter-spacing: -0.025em;
    }
    [data-testid="stForm"] {
        padding: 1.4rem 1.5rem 1.2rem;
        border: 1px solid #dce6ef;
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.92);
        box-shadow: 0 10px 28px rgba(31, 65, 91, 0.06);
    }
    [data-testid="stSidebar"] {
        background: #eef5f8;
        border-right: 1px solid #dce6ef;
    }
    [data-testid="stSidebar"] [data-testid="stMetric"] {
        background: #ffffff;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #dce6ef;
        border-radius: 16px;
        background: #ffffff;
        box-shadow: 0 8px 24px rgba(31, 65, 91, 0.045);
    }
    [data-testid="stMetric"] {
        padding: 0.85rem 1rem;
        border: 1px solid #dce6ef;
        border-radius: 14px;
        background: #f7fbff;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #dce6ef;
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stFormSubmitButton"] button {
        min-height: 3rem;
        border: 0;
        border-radius: 12px;
        background: #087e8b;
        color: #ffffff;
        font-weight: 650;
        transition: background 150ms ease, transform 150ms ease;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background: #066a75;
        color: #ffffff;
        transform: translateY(-1px);
    }
    </style>
    """,
    unsafe_allow_html=True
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


HISTORY_PATH = Path(__file__).parent / "data" / "prediction_history.csv"
SAMPLE_DATA_PATH = Path(__file__).parent / "data.csv"


def load_history():
    if not HISTORY_PATH.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(HISTORY_PATH)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError):
        return pd.DataFrame()


def save_prediction(record):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    history_exists = HISTORY_PATH.exists() and HISTORY_PATH.stat().st_size > 0

    pd.DataFrame([record]).to_csv(
        HISTORY_PATH,
        mode="a",
        header=not history_exists,
        index=False,
        encoding="utf-8"
    )


def mark_prediction_submitted():
    st.session_state["prediction_submission_id"] = uuid4().hex


@st.cache_data
def load_sample_rows(source_version=None):
    if not SAMPLE_DATA_PATH.exists():
        return pd.DataFrame()

    try:
        data = pd.read_csv(SAMPLE_DATA_PATH)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()

    required_columns = {
        "date",
        "Temperature",
        "Humidity",
        "Light",
        "CO2",
        "HumidityRatio",
        "Occupancy"
    }

    if not required_columns.issubset(data.columns):
        return pd.DataFrame()

    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=list(required_columns))

    samples = []
    for occupancy in (1, 0):
        group = data[data["Occupancy"] == occupancy]
        if group.empty:
            continue

        positions = sorted({0, len(group) // 2, len(group) - 1})
        samples.extend(group.iloc[position] for position in positions)

    return pd.DataFrame(samples).reset_index(drop=True)


sample_data_version = (
    SAMPLE_DATA_PATH.stat().st_mtime_ns
    if SAMPLE_DATA_PATH.exists()
    else None
)
SAMPLE_ROWS = load_sample_rows(sample_data_version)


def apply_sample_to_inputs():
    sample_index = st.session_state.get("sample_choice")
    if sample_index is None or SAMPLE_ROWS.empty:
        return

    sample = SAMPLE_ROWS.iloc[sample_index]
    sample_datetime = pd.Timestamp(sample["date"]).to_pydatetime()

    st.session_state["input_date"] = sample_datetime.date()
    st.session_state["input_time"] = sample_datetime.time().replace(
        second=0,
        microsecond=0
    )
    st.session_state["temperature"] = float(sample["Temperature"])
    st.session_state["humidity"] = float(sample["Humidity"])
    st.session_state["light"] = float(sample["Light"])
    st.session_state["co2"] = float(sample["CO2"])
    st.session_state["humidity_ratio"] = float(sample["HumidityRatio"])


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

st.markdown(
    """
    <div style="max-width: 760px; color: #52677c; font-size: 1.05rem;">
        Prediksi kondisi ruangan dari waktu dan data sensor lingkungan
        menggunakan model <strong>Random Forest</strong>.
    </div>
    """,
    unsafe_allow_html=True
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

if not SAMPLE_ROWS.empty:
    sample_options = [None, *range(len(SAMPLE_ROWS))]

    def format_sample_option(sample_index):
        if sample_index is None:
            return "Pilih contoh data dari data.csv"

        sample = SAMPLE_ROWS.iloc[sample_index]
        occupancy_label = "Terisi" if int(sample["Occupancy"]) == 1 else "Kosong"
        sample_datetime = pd.Timestamp(sample["date"])
        return (
            f"Contoh {sample_index + 1} · {occupancy_label} · "
            f"{sample_datetime:%d %b %Y, %H:%M}"
        )

    with st.container(border=True):
        st.markdown("**Isi otomatis dengan data contoh**")
        st.selectbox(
            "Pilih sampel",
            options=sample_options,
            key="sample_choice",
            format_func=format_sample_option,
            on_change=apply_sample_to_inputs,
            help="Memilih contoh akan mengisi waktu dan nilai sensor di formulir."
        )
        st.caption(
            "Contoh diambil dari data.csv. Label okupansi hanya membantu "
            "mengenali sampel; prediksi tetap dihitung oleh model."
        )
else:
    st.info("Contoh data tidak tersedia. Pastikan data.csv ada di folder aplikasi.")

st.session_state.setdefault("input_date", datetime.now().date())
st.session_state.setdefault(
    "input_time",
    datetime.now().time().replace(second=0, microsecond=0)
)
st.session_state.setdefault("temperature", 23.0)
st.session_state.setdefault("humidity", 27.0)
st.session_state.setdefault("light", 400.0)
st.session_state.setdefault("co2", 600.0)
st.session_state.setdefault("humidity_ratio", 0.004)

with st.form("occupancy_form"):

    # Input tanggal dan waktu
    st.markdown("**Informasi Waktu**")

    col1, col2 = st.columns(2)

    with col1:
        input_date = st.date_input(
            "Tanggal",
            min_value=datetime(2015, 1, 1).date(),
            max_value=datetime.now().date(),
            key="input_date"
        )

    with col2:
        input_time = st.time_input(
            "Waktu",
            key="input_time"
        )

    st.markdown("**Data Sensor**")

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.number_input(
            "Temperature (°C)",
            key="temperature",
            step=0.1
        )

        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            key="humidity",
            step=0.1
        )

        light = st.number_input(
            "Light",
            min_value=0.0,
            key="light",
            step=1.0
        )

    with col2:
        co2 = st.number_input(
            "CO2 (ppm)",
            min_value=0.0,
            key="co2",
            step=1.0
        )

        humidity_ratio = st.number_input(
            "Humidity Ratio",
            min_value=0.0,
            key="humidity_ratio",
            step=0.0001,
            format="%.4f"
        )

    # Tombol prediksi
    submit = st.form_submit_button(
        "Prediksi Okupansi",
        use_container_width=True,
        on_click=mark_prediction_submitted
    )


if not submit:
    st.subheader("Alur Prediksi")
    step_feature, step_selection, step_model = st.columns(3)

    with step_feature:
        with st.container(border=True):
            st.markdown("#### 2. Feature Engineering")
            st.caption(
                "Waktu input diubah menjadi fitur jam dan bagian hari."
            )

    with step_selection:
        with st.container(border=True):
            st.markdown("#### 3. ANOVA Feature Selection")
            st.caption(
                "Lima fitur sensor terpilih menjadi masukan model."
            )

    with step_model:
        with st.container(border=True):
            st.markdown("#### 4. Random Forest Prediction")
            st.caption(
                "Model Random Forest mengklasifikasikan ruangan "
                "sebagai terisi atau kosong."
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

        submission_id = st.session_state.get("prediction_submission_id")
        saved_submission_id = st.session_state.get("saved_submission_id")
        save_error = None

        if submission_id != saved_submission_id:
            result_label = {
                0: "Ruangan Kosong",
                1: "Ruangan Terisi"
            }.get(prediction, str(prediction))

            prediction_record = {
                "waktu_prediksi": datetime.now().isoformat(timespec="seconds"),
                "tanggal_input": input_date.isoformat(),
                "jam_input": input_time.strftime("%H:%M"),
                "suhu_c": temperature,
                "kelembapan_pct": humidity,
                "cahaya": light,
                "co2_ppm": co2,
                "humidity_ratio": humidity_ratio,
                "hour_of_the_day": int(input_data["hour_of_the_day"].iloc[0]),
                "part_of_the_day": int(input_data["part_of_the_day"].iloc[0]),
                "hasil_prediksi": result_label,
                "probabilitas_pct": round(float(probability), 2)
            }

            try:
                save_prediction(prediction_record)
                st.session_state["saved_submission_id"] = submission_id
            except OSError as e:
                save_error = str(e)

        with st.container(border=True):
            st.markdown("**Model berhasil memproses data sensor**")
            model_col, tree_col, feature_col = st.columns(3)

            with model_col:
                st.metric("Algoritma", "Random Forest")

            with tree_col:
                st.metric(
                    "Jumlah pohon keputusan",
                    getattr(model, "n_estimators", "—")
                )

            with feature_col:
                st.metric("Fitur yang diproses", len(selected_features))

            st.caption(
                "Lima fitur terpilih diteruskan ke model untuk menentukan "
                "apakah ruangan sedang terisi."
            )


        # --------------------------------------------------
        # G. MENAMPILKAN HASIL PREDIKSI
        # --------------------------------------------------

        st.divider()

        st.subheader("5. Hasil Prediksi Room Occupancy")

        if save_error:
            st.warning(
                "Prediksi berhasil, tetapi riwayat gagal disimpan: "
                f"{save_error}"
            )
        else:
            st.success("Input dan hasil prediksi tersimpan ke riwayat.")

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
# 7. SIDEBAR DAN RIWAYAT PREDIKSI
# ==================================================

with st.sidebar:
    st.markdown("### 🏢 Occupancy Detection")
    st.caption("Panel kontrol dan riwayat prediksi")
    st.divider()

    history = load_history()
    st.metric("Total prediksi tersimpan", len(history))

    if not history.empty:
        occupied_count = int(
            history["hasil_prediksi"].eq("Ruangan Terisi").sum()
        )
        st.metric("Prediksi ruangan terisi", occupied_count)

        csv_data = history.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Unduh riwayat CSV",
            data=csv_data,
            file_name="riwayat_prediksi_okupansi.csv",
            mime="text/csv",
            use_container_width=True
        )

        history_columns = [
            "tanggal_input",
            "jam_input",
            "hasil_prediksi",
            "probabilitas_pct"
        ]

        with st.expander("Riwayat terbaru"):
            st.dataframe(
                history[history_columns].tail(8).iloc[::-1],
                use_container_width=True,
                hide_index=True
            )
    else:
        st.info("Belum ada prediksi tersimpan. Riwayat akan muncul di sini.")

    st.divider()
    st.caption("Data disimpan lokal di `data/prediction_history.csv`.")


# ==================================================
# 8. FOOTER
# ==================================================

st.divider()

st.caption(
    "Room Occupancy Detection | "
    "Random Forest Classification"
)
