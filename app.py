from flask import Flask, render_template, request, jsonify, session, send_file
import pandas as pd
import os
import io
import pytesseract
import requests
import re
from io import BytesIO
from PIL import Image, ImageDraw
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from wordcloud import WordCloud

from utils import (
    preprocess_indobert,
    preprocess_bertopic,
    get_bert_prediction,
    get_topic_prediction,
    get_bert_predictions_batch,
    get_topic_predictions_batch,
    topic_labels
)

app = Flask(__name__)
app.secret_key = "test_secret_key"


@app.before_request
def make_session_temporary():
    session.permanent = False


# Sesuaikan path Tesseract jika berbeda
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

DATA_DIR = "data"
TEMP_UPLOAD_CSV = os.path.join(DATA_DIR, "temp_hasil_uji.csv")
BASELINE_CSV = os.path.join(DATA_DIR, "Hasil Data 2026.csv")

TOPIC_KEYWORDS = {
    "0": ['anak', 'indonesia', 'papua', 'anak anak', 'generasi', 'sehat', 'gizi', 'anak indonesia', 'emas', 'dukung'],
    "1": ['anak', 'ekonomi', 'lokal', 'gizi', 'sehat', 'generasi', 'umkm', 'anak anak', 'petani', 'ekonomi lokal'],
    "2": ['keracunan', 'siswa', 'makanan', 'korban', 'diduga', 'bgn', 'mengalami', 'massal', 'keracunan massal', 'menyantap'],
    "3": ['anggaran', 'rp', 'triliun', 'pemerintah', 'rp triliun', 'anggaran rp', 'bgn', 'nasional', 'gizi', 'dana'],
    "4": ['siswa', 'menu', 'sekolah', 'makanan', 'dukung', 'gizi', 'nasi', 'kabupaten', 'sppg', 'pelajar'],
    "5": ['dapur', 'kejaksaan', 'kepala', 'sppg', 'pelaksanaan', 'intelijen', 'rapat', 'menteri', 'ketua', 'negeri'],
    "6": ['ri', 'juta', 'kepala', 'anak', 'penerima', 'pelaksanaan', 'terkait', 'dapur', 'juta penerima', 'jakarta'],
    "7": ['babinsa', 'bhabinkamtibmas', 'monitoring', 'kecamatan', 'koramil', 'melaksanakan', 'polsek', 'kegiatan', 'sekolah', 'selatan'],
    "8": ['hamil', 'menyusui', 'hamil menyusui', 'balita', 'anak', 'gizi', 'balita hamil', 'stunting', 'sekolah', 'anak hamil'],
    "9": ['polri', 'sppg', 'mendukung', 'pelayanan', 'sppg polri', 'jenderal', 'kapolri', 'polisi', 'satuan pelayanan', 'satuan'],
    "10": ['kemenag', 'menu', 'bikin negara', 'bikin', 'bgn', 'kepala', 'gizi', 'biar', 'badan', 'usulan'],
    "11": ['jepang', 'indonesia', 'pengalaman', 'sepakat', 'tenaga ahli', 'mendukung', 'menyukseskan', 'pemerintah jepang', 'bantu', 'pelatihan']
}

MONTH_NAMES = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember"
}

os.makedirs(DATA_DIR, exist_ok=True)


# Bersihkan hasil upload lama saat aplikasi dijalankan ulang
if os.path.exists(TEMP_UPLOAD_CSV):
    try:
        os.remove(TEMP_UPLOAD_CSV)
        print(">>> Sesi baru dimulai: file hasil analisis sebelumnya dihapus.")
    except Exception as e:
        print(f">>> Gagal menghapus file lama: {e}")


def read_csv_auto(file_storage):
    file_bytes = file_storage.read()
    encodings = ["utf-8-sig", "utf-8", "latin1"]

    for enc in encodings:
        try:
            return pd.read_csv(
                BytesIO(file_bytes),
                sep=None,
                engine="python",
                encoding=enc
            )
        except Exception:
            continue

    raise ValueError("File CSV tidak dapat dibaca. Periksa format dan encoding file.")


def clean_ocr_output(text):
    text = str(text)

    # Hapus pesan error jika ada
    text = re.sub(r'\[ERROR:\s*HTTP\s*\d+\]', ' ', text, flags=re.IGNORECASE)
    text = re.sub(r'ERROR:\s*HTTP\s*\d+', ' ', text, flags=re.IGNORECASE)

    # Hapus literal kosong
    text = re.sub(r'\b(nan|none|null)\b', ' ', text, flags=re.IGNORECASE)

    # Hapus karakter aneh
    text = re.sub(r'[\u200b\u200c\u200d\ufeff]', '', text)

    # Hapus token campuran aneh seperti v4, il7, x9
    text = re.sub(r'\b[a-zA-Z]{1,3}\d+[a-zA-Z0-9]*\b', ' ', text)
    text = re.sub(r'\b\d+[a-zA-Z]{1,3}\b', ' ', text)

    # Hapus token satu huruf
    text = re.sub(r'\b[a-zA-Z]\b', ' ', text)

    # Hapus simbol berulang
    text = re.sub(r'[-_=+*/\\|~^]{2,}', ' ', text)

    # Rapikan spasi
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def extract_text_from_url(url):
    try:
        if not url or pd.isna(url) or str(url).strip().lower() in ["", "nan", "-", "none"]:
            return ""

        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.get(
            str(url),
            headers=headers,
            timeout=20
        )

        if response.status_code != 200:
            return ""

        img = Image.open(BytesIO(response.content)).convert("RGB")

        text = pytesseract.image_to_string(
            img,
            lang="ind+eng"
        )

        text = text.replace("\n", " ").strip()
        text = clean_ocr_output(text)

        return text

    except Exception as e:
        print(f">>> Tesseract error pada URL {url}: {e}")
        return ""


def model_predict_stance(text_bert, text_topic, apply_min_word_rule=False):
    """
    Fungsi prediksi untuk satu input teks.
    Dipakai untuk input manual di /analyze_text.
    Untuk upload CSV, gunakan batch prediction.
    """
    text_bert = str(text_bert).strip()
    text_topic = str(text_topic).strip()

    if not text_bert:
        return "NETRAL", "-"

    if apply_min_word_rule and len(text_bert.split()) <= 5:
        return "NETRAL", "-"

    stance = get_bert_prediction(text_bert)

    if not text_topic:
        topic = "-"
    else:
        topic = get_topic_prediction(text_topic)

    return stance, topic


def build_overview_data(df):
    df = df.fillna("").copy()

    if df.empty or "stance" not in df.columns or "topic" not in df.columns:
        return (
            {
                "total": 0,
                "pro": 0,
                "netral": 0,
                "kontra": 0,
                "dominant_stance": "-",
                "top_topic": "-"
            },
            {"labels": [], "pro": [], "netral": [], "kontra": []},
            {"labels": [], "pro": [], "netral": [], "kontra": []},
            [],
            {"Semua Bulan": {"labels": [], "pro": [], "netral": [], "kontra": []}}
        )

    df["stance"] = df["stance"].astype(str).str.strip().str.upper()
    df["topic"] = df["topic"].astype(str).str.strip()

    if "topic_id" in df.columns:
        df["topic_id"] = df["topic_id"].astype(str).str.strip()
    else:
        df["topic_id"] = ""

    valid_topic_df = df[
        (df["topic"] != "") &
        (df["topic"] != "-") &
        (df["topic"].str.lower() != "lain-lain (outlier)") &
        (df["topic"].str.lower() != "topik tidak terdefinisi")
    ].copy()

    total = len(df)

    stats = {
        "total": total,
        "pro": int((df["stance"] == "PRO").sum()),
        "netral": int((df["stance"] == "NETRAL").sum()),
        "kontra": int((df["stance"] == "KONTRA").sum()),
        "dominant_stance": df["stance"].value_counts().idxmax() if not df["stance"].empty else "-",
        "top_topic": valid_topic_df["topic"].value_counts().idxmax() if not valid_topic_df.empty else "-"
    }

    def make_issue_chart(source_df):
        if source_df.empty:
            return {"labels": [], "pro": [], "netral": [], "kontra": []}

        all_topics = source_df["topic"].value_counts().index.tolist()

        return {
            "labels": all_topics,
            "pro": [
                int(((source_df["topic"] == topic) & (source_df["stance"] == "PRO")).sum())
                for topic in all_topics
            ],
            "netral": [
                int(((source_df["topic"] == topic) & (source_df["stance"] == "NETRAL")).sum())
                for topic in all_topics
            ],
            "kontra": [
                int(((source_df["topic"] == topic) & (source_df["stance"] == "KONTRA")).sum())
                for topic in all_topics
            ]
        }

    chart_data = make_issue_chart(valid_topic_df)

    chart_by_month = {
        "Semua Bulan": chart_data
    }

    # Filter bulan untuk grafik sikap berdasarkan isu
    if "created_at" in valid_topic_df.columns:
        df_month = valid_topic_df.copy()

        df_month["created_at"] = pd.to_datetime(
            df_month["created_at"],
            errors="coerce",
            utc=True
        ).dt.tz_convert("Asia/Jakarta")

        df_month = df_month.dropna(subset=["created_at"])

        if not df_month.empty:
            df_month["month_key"] = df_month["created_at"].dt.to_period("M").astype(str)

            df_month["month_label"] = (
                df_month["created_at"].dt.month.map(MONTH_NAMES)
                + " "
                + df_month["created_at"].dt.year.astype(str)
            )

            month_order = (
                df_month[["month_key", "month_label"]]
                .drop_duplicates()
                .sort_values("month_key", ascending=True)
            )

            for _, row in month_order.iterrows():
                month_key = row["month_key"]
                month_label = row["month_label"]

                df_filtered = df_month[df_month["month_key"] == month_key]
                chart_by_month[month_label] = make_issue_chart(df_filtered)

    # Daftar topik untuk panel BERTopic
    topic_cards = []

    if not valid_topic_df.empty:
        topic_summary = (
            valid_topic_df
            .groupby(["topic_id", "topic"])
            .size()
            .reset_index(name="count")
        )

        topic_summary["topic_id_num"] = pd.to_numeric(
            topic_summary["topic_id"],
            errors="coerce"
        )

        topic_summary = topic_summary.sort_values(
            by="topic_id_num",
            ascending=True
        )

        for idx, row in enumerate(topic_summary.itertuples(index=False), start=1):
            topic_id_raw = str(row.topic_id).strip()
            topic_name = str(row.topic).strip()
            topic_count = int(row.count)

            keywords = TOPIC_KEYWORDS.get(topic_id_raw, [])

            topic_cards.append({
                "rank": idx,
                "topic_id": topic_id_raw,
                "topic": topic_name,
                "count": topic_count,
                "keywords": keywords
            })

    # Tren sikap berdasarkan waktu
    trend_data = {"labels": [], "pro": [], "netral": [], "kontra": []}

    if "created_at" in df.columns:
        df_trend = df.copy()

        df_trend["created_at"] = pd.to_datetime(
            df_trend["created_at"],
            errors="coerce",
            utc=True
        ).dt.tz_convert("Asia/Jakarta")

        df_trend = df_trend.dropna(subset=["created_at"]).sort_values("created_at")

        if not df_trend.empty:
            df_trend["month_key"] = df_trend["created_at"].dt.to_period("M").astype(str)

            df_trend["month_label"] = (
                df_trend["created_at"].dt.month.map(MONTH_NAMES)
                + " "
                + df_trend["created_at"].dt.year.astype(str)
            )

            trend_result = (
                df_trend
                .groupby(["month_key", "month_label", "stance"])
                .size()
                .unstack(fill_value=0)
                .reset_index()
                .sort_values("month_key", ascending=True)
            )

            labels = trend_result["month_label"].tolist()

            trend_data = {
                "labels": labels,
                "pro": trend_result["PRO"].tolist() if "PRO" in trend_result.columns else [0] * len(labels),
                "netral": trend_result["NETRAL"].tolist() if "NETRAL" in trend_result.columns else [0] * len(labels),
                "kontra": trend_result["KONTRA"].tolist() if "KONTRA" in trend_result.columns else [0] * len(labels)
            }

    return stats, chart_data, trend_data, topic_cards, chart_by_month


@app.template_filter("format_number")
def format_number(value):
    try:
        return "{:,}".format(int(value)).replace(",", ".")
    except Exception:
        return value


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analisis")
def analisis():
    return render_template("analisis.html")


@app.route("/overview")
def overview():
    data_to_show = []

    try:
        if os.path.exists(BASELINE_CSV):
            df_base = pd.read_csv(BASELINE_CSV)
            df_base = df_base.fillna("")

            # Untuk overview, gunakan hasil prediksi model
            if "pred_label" in df_base.columns:
                df_base = df_base.rename(columns={"pred_label": "stance"})
            elif "label_final" in df_base.columns:
                df_base = df_base.rename(columns={"label_final": "stance"})

            # Gunakan labels_mapping.json berdasarkan topic_id
            if "topic_id" in df_base.columns:
                df_base["topic_id"] = df_base["topic_id"].astype(str)

                df_base["topic"] = df_base["topic_id"].apply(
                    lambda x: topic_labels.get(x, "-")
                )

            # Fallback jika topic_id tidak ada
            elif "topic_label" in df_base.columns:
                df_base = df_base.rename(columns={"topic_label": "topic"})
            elif "CustomName" in df_base.columns:
                df_base = df_base.rename(columns={"CustomName": "topic"})

            # Buang outlier atau topik kosong
            if "topic" in df_base.columns:
                df_base["topic"] = df_base["topic"].astype(str).str.strip()

                df_base = df_base[
                    (df_base["topic"] != "") &
                    (df_base["topic"] != "-") &
                    (df_base["topic"].str.lower() != "lain-lain (outlier)") &
                    (df_base["topic"].str.lower() != "topik tidak terdefinisi")
                ]

            data_to_show = df_base.to_dict("records")

    except Exception as e:
        print(f">>> Error membaca data baseline overview: {e}")
        data_to_show = []

    df_overview = pd.DataFrame(data_to_show)

    stats, chart_data, trend_data, topic_cards, chart_by_month = build_overview_data(df_overview)

    return render_template(
        "overview.html",
        stats=stats,
        chart_data=chart_data,
        trend_data=trend_data,
        topic_cards=topic_cards,
        chart_by_month=chart_by_month,
        is_test_data=False
    )


@app.route("/analyze_text", methods=["POST"])
def analyze_text():
    try:
        data = request.get_json()
        raw_text = data.get("text", "")

        if not raw_text or not raw_text.strip():
            return jsonify({"error": "Teks kosong"}), 400

        text_bert = preprocess_indobert(raw_text)
        text_topic = preprocess_bertopic(raw_text)

        stance, topic = model_predict_stance(
            text_bert,
            text_topic,
            apply_min_word_rule=False
        )

        return jsonify({
            "stance": stance,
            "topic": topic
        })

    except Exception as e:
        print(f">>> Error analyze_text: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/upload", methods=["POST"])
def upload_file():
    if "file" not in request.files:
        return jsonify({"error": "Tidak ada file yang diunggah"}), 400

    file = request.files["file"]

    try:
        df = read_csv_auto(file)
        df = df.fillna("")

        # Batasi 100 data agar komputasi tetap aman untuk demo/skripsi
        #df = df.head(100)

        original_columns = set(df.columns)

        has_created_at = (
            "created_at" in original_columns and
            df["created_at"].astype(str).str.strip()
            .replace(["", "nan", "None", "none"], pd.NA)
            .notna()
            .any()
        )

        has_image_url = (
            "image_url" in original_columns and
            df["image_url"].astype(str).str.strip()
            .replace(["", "nan", "None", "none", "-"], pd.NA)
            .notna()
            .any()
        )

        required_columns = ["full_text"]
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            return jsonify({
                "error": f"Kolom wajib tidak ditemukan: {', '.join(missing_columns)}"
            }), 400

        if "created_at" not in df.columns:
            df["created_at"] = ""

        if "image_url" not in df.columns:
            df["image_url"] = ""

        if has_created_at:
            df["_created_at_dt"] = pd.to_datetime(
                df["created_at"],
                errors="coerce",
                utc=True
            )

            df["month_key"] = df["_created_at_dt"].dt.to_period("M").astype(str)

            df["month_label"] = (
                df["_created_at_dt"].dt.month.map(MONTH_NAMES)
                + " "
                + df["_created_at_dt"].dt.year.astype(str)
            )

            df["month_key"] = df["month_key"].replace("NaT", "")
            df["month_label"] = df["month_label"].fillna("")
        else:
            df["month_key"] = ""
            df["month_label"] = ""

        def process_row(row):
            text_asli = str(row.get("full_text", "")).strip()
            url_img = row.get("image_url", "")

            if has_image_url and url_img and str(url_img).strip().lower() not in ["", "nan", "-", "none"]:
                text_ocr = extract_text_from_url(url_img)
            else:
                text_ocr = ""

            if text_ocr:
                text_combined = f"{text_asli} {text_ocr}".strip()
            else:
                text_combined = text_asli

            return {
                "ocr_text": text_ocr,
                "combined_text": text_combined
            }

        print(">>> Memulai proses OCR...")

        rows = [row for _, row in df.iterrows()]

        # max_workers=2 lebih hemat RAM dibanding 4, terutama karena Tesseract cukup berat
        with ThreadPoolExecutor(max_workers=2) as executor:
            result_list = list(executor.map(process_row, rows))

        df["ocr_text"] = [result["ocr_text"] for result in result_list]
        df["combined_text"] = [result["combined_text"] for result in result_list]

        print(">>> OCR selesai. Memulai preprocessing...")

        df["text_bert"] = df["combined_text"].apply(preprocess_indobert)
        df["text_topic"] = df["combined_text"].apply(preprocess_bertopic)
        df["text_preprocess_indobert"] = df["text_bert"]
        df["text_preprocess_bertopic"] = df["text_topic"]
        df["text_preprocess"] = df["text_bert"]

        print(">>> Preprocessing selesai. Memulai prediksi model batch...")

        # Prediksi stance secara batch agar lebih efisien
        df["stance"] = get_bert_predictions_batch(
            df["text_bert"].tolist(),
            batch_size=16
        )

        # Prediksi topik secara batch agar BERTopic tidak dipanggil satu per satu
        df["topic"] = get_topic_predictions_batch(
            df["text_topic"].tolist()
        )

        # Jika text_bert kosong, samakan dengan aturan single prediction
        empty_text_mask = df["text_bert"].astype(str).str.strip() == ""
        df.loc[empty_text_mask, "stance"] = "NETRAL"
        df.loc[empty_text_mask, "topic"] = "-"

        print(">>> Prediksi selesai.")

        df_save = df.copy()
        df_save = df_save.rename(columns={"combined_text": "text"})

        cols_to_save = []

        if has_created_at:
            cols_to_save.append("created_at")

        cols_to_save.append("full_text")

        if has_image_url:
            cols_to_save.extend(["image_url", "ocr_text"])

        cols_to_save.extend([
            "text",
            "text_preprocess_indobert",
            "text_preprocess_bertopic",
            "text_preprocess",
            "stance",
            "topic"
        ])

        final_cols = [col for col in cols_to_save if col in df_save.columns]

        df_save[final_cols].to_csv(
            TEMP_UPLOAD_CSV,
            index=False,
            encoding="utf-8-sig"
        )

        session["has_analysis_data"] = True
        session.modified = True

        result_cols = []

        if has_created_at:
            result_cols.extend(["created_at", "month_key", "month_label"])

        result_cols.append("full_text")

        if has_image_url:
            result_cols.extend(["image_url", "ocr_text"])

        result_cols.extend([
            "combined_text",
            "text_preprocess_indobert",
            "text_preprocess_bertopic",
            "text_preprocess",
            "stance",
            "topic"
        ])

        result_cols = [col for col in result_cols if col in df.columns]
        df_result = df[result_cols].fillna("")

        valid_topics = df[
            (df["topic"].astype(str).str.strip() != "") &
            (df["topic"].astype(str).str.strip() != "-") &
            (df["topic"].astype(str).str.lower() != "topik tidak terdefinisi")
        ]["topic"]

        top_topic = (
            valid_topics.value_counts().idxmax()
            if not valid_topics.empty
            else "-"
        )

        return jsonify({
            "stats": {
                "total": int(len(df)),
                "pro": int((df["stance"] == "PRO").sum()),
                "netral": int((df["stance"] == "NETRAL").sum()),
                "kontra": int((df["stance"] == "KONTRA").sum()),
                "top_topic": str(top_topic),
                "has_created_at": bool(has_created_at),
                "has_image_url": bool(has_image_url)
            },
            "table_data": df_result.to_dict(orient="records")
        })

    except Exception as e:
        print(f">>> Error upload_file: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/export_excel")
def export_excel():
    try:
        if not os.path.exists(TEMP_UPLOAD_CSV):
            return "Belum ada data untuk diekspor", 404

        df = pd.read_csv(TEMP_UPLOAD_CSV)
        df = df.fillna("")

        output = io.BytesIO()

        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(
                writer,
                index=False,
                sheet_name="Hasil Analisis MBG"
            )

        output.seek(0)

        filename = f"Hasil_Analisis_MBG_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"

        return send_file(
            output,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            as_attachment=True,
            download_name=filename
        )

    except Exception as e:
        print(f">>> Error export_excel: {e}")
        return str(e), 500


def create_empty_wordcloud_image(message="Data tidak tersedia"):
    img = Image.new("RGB", (1600, 800), "white")
    draw = ImageDraw.Draw(img)

    try:
        bbox = draw.textbbox((0, 0), message)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
    except Exception:
        text_width, text_height = 300, 20

    x = (1600 - text_width) // 2
    y = (800 - text_height) // 2

    draw.text((x, y), message, fill=(100, 116, 139))

    output = io.BytesIO()
    img.save(output, format="PNG")
    output.seek(0)

    return output


@app.route("/wordcloud")
def generate_wordcloud():
    try:
        mode = request.args.get("mode", "").strip()
        value = request.args.get("value", "").strip()

        if mode not in ["stance", "topic"] or not value:
            output = create_empty_wordcloud_image("Pilih kategori terlebih dahulu")
            return send_file(output, mimetype="image/png")

        if not os.path.exists(TEMP_UPLOAD_CSV):
            output = create_empty_wordcloud_image("Belum ada data hasil analisis")
            return send_file(output, mimetype="image/png")

        df_wc = pd.read_csv(TEMP_UPLOAD_CSV)
        df_wc = df_wc.fillna("")

        if mode == "stance":
            df_wc = df_wc[df_wc["stance"].astype(str).str.upper() == value.upper()]
        elif mode == "topic":
            df_wc = df_wc[df_wc["topic"].astype(str) == value]

        if df_wc.empty:
            output = create_empty_wordcloud_image("Data pada kategori ini kosong")
            return send_file(output, mimetype="image/png")

        if mode == "stance":
            if "text_preprocess_indobert" in df_wc.columns:
                text_col = "text_preprocess_indobert"
            elif "text_preprocess" in df_wc.columns:
                text_col = "text_preprocess"
            elif "text" in df_wc.columns:
                text_col = "text"
            else:
                text_col = "full_text"

        elif mode == "topic":
            if "text_preprocess_bertopic" in df_wc.columns:
                text_col = "text_preprocess_bertopic"
            elif "text_topic" in df_wc.columns:
                text_col = "text_topic"
            elif "text_preprocess" in df_wc.columns:
                text_col = "text_preprocess"
            elif "text" in df_wc.columns:
                text_col = "text"
            else:
                text_col = "full_text"
        else:
            output = create_empty_wordcloud_image("Kolom teks tidak ditemukan")
            return send_file(output, mimetype="image/png")

        text_data = " ".join(df_wc[text_col].astype(str).tolist()).strip()

        if len(text_data.split()) < 3:
            output = create_empty_wordcloud_image("Data kata terlalu sedikit")
            return send_file(output, mimetype="image/png")

        stopwords_wc = {
            "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk",
            "dengan", "pada", "akan", "ada", "jadi", "saja", "atau",
            "karena", "agar", "dalam", "lebih", "sudah", "belum",
            "juga", "bisa", "masih", "sebagai", "oleh", "bahwa",
            "para", "saat", "harus", "dapat", "buat", "seperti",
            "bagi", "nya", "aja", "nih", "dong", "ya"
        }

        wc = WordCloud(
            width=1600,
            height=800,
            background_color="white",
            colormap="viridis",
            collocations=False,
            max_words=250,
            stopwords=stopwords_wc,
            prefer_horizontal=0.95,
            random_state=42
        ).generate(text_data)

        output = io.BytesIO()
        wc.to_image().save(output, format="PNG")
        output.seek(0)

        return send_file(output, mimetype="image/png")

    except Exception as e:
        print(f">>> Error generate_wordcloud: {e}")
        output = create_empty_wordcloud_image("Gagal membuat WordCloud")
        return send_file(output, mimetype="image/png")


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)