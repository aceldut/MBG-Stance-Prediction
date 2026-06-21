import os
import re
import json
import nltk
import torch
from nltk.corpus import stopwords
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from bertopic import BERTopic

# --- KONFIGURASI PATH ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INDOBERT_PATH = os.path.join(BASE_DIR, "models", "indobert_model")
BERTOPIC_PATH = os.path.join(BASE_DIR, "models", "bertopic_model")
TOPIC_MAPPING_PATH = os.path.join(BERTOPIC_PATH, "labels_mapping.json")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(">>> Memulai Loading Model...")

# 1. Load IndoBERT
try:
    tokenizer = AutoTokenizer.from_pretrained(
        INDOBERT_PATH,
        local_files_only=True
    )

    model_bert = AutoModelForSequenceClassification.from_pretrained(
        INDOBERT_PATH,
        use_safetensors=True,
        local_files_only=True
    )

    model_bert.to(DEVICE)
    model_bert.eval()

    print(">>> IndoBERT Berhasil Dimuat.")
    print(">>> Device:", DEVICE)
    print(">>> ID2LABEL:", model_bert.config.id2label)

except Exception as e:
    print(f">>> Gagal load IndoBERT: {e}")
    tokenizer = None
    model_bert = None


# 2. Load BERTopic
try:
    embedding_model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    model_topic = BERTopic.load(
        BERTOPIC_PATH,
        embedding_model=embedding_model_name
    )

    print(">>> BERTopic Berhasil Dimuat.")

except Exception as e:
    print(f">>> Gagal load BERTopic: {e}")
    model_topic = None

try:
    with open(TOPIC_MAPPING_PATH, "r", encoding="utf-8") as f:
        topic_labels = json.load(f)

    print(">>> Mapping Label Topik Berhasil Dimuat.")

except Exception as e:
    print(f">>> Gagal load labels_mapping.json: {e}")
    topic_labels = {}


# --- FUNGSI PREDIKSI ---

def get_bert_prediction(text_bert):

    if model_bert is None or tokenizer is None:
        return "NETRAL"

    text_bert = str(text_bert).strip()

    if not text_bert:
        return "NETRAL"

    inputs = tokenizer(
        text_bert,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding="max_length"
    )

    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model_bert(**inputs)
        logits = outputs.logits
        prediction = torch.argmax(logits, dim=-1).item()

    mapping = {
        0: "PRO",
        1: "KONTRA",
        2: "NETRAL"
    }

    return mapping.get(prediction, "NETRAL")


def get_bert_predictions_batch(texts, batch_size=16):
    """Prediksi sikap menggunakan IndoBERT secara batch."""

    texts = list(texts)

    if model_bert is None or tokenizer is None:
        return ["NETRAL"] * len(texts)

    mapping = {
        0: "PRO",
        1: "KONTRA",
        2: "NETRAL"
    }

    results = []
    clean_texts = [str(text).strip() for text in texts]

    for i in range(0, len(clean_texts), batch_size):
        batch_texts = clean_texts[i:i + batch_size]

        batch_results = ["NETRAL"] * len(batch_texts)

        non_empty_indices = [
            idx for idx, text in enumerate(batch_texts)
            if text
        ]

        non_empty_texts = [
            batch_texts[idx]
            for idx in non_empty_indices
        ]

        if non_empty_texts:
            inputs = tokenizer(
                non_empty_texts,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding="max_length"
            )

            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

            with torch.inference_mode():
                outputs = model_bert(**inputs)
                predictions = torch.argmax(outputs.logits, dim=-1).cpu().tolist()

            for local_idx, pred in zip(non_empty_indices, predictions):
                batch_results[local_idx] = mapping.get(pred, "NETRAL")

        results.extend(batch_results)

    return results


def get_topic_prediction(text_topic):
    """Prediksi topik menggunakan BERTopic dan custom mapping untuk satu teks."""

    if model_topic is None:
        return "Topik Tidak Terdefinisi"

    text_topic = str(text_topic).strip()

    if not text_topic:
        return "Topik Tidak Terdefinisi"

    topics, _ = model_topic.transform([text_topic])
    topic_id = topics[0]
    str_topic_id = str(topic_id)

    if str_topic_id in topic_labels:
        return topic_labels[str_topic_id]

    if topic_id == -1:
        return "-"

    try:
        topic_info = model_topic.get_topic_info(topic_id)
        topic_name = topic_info["Name"].values[0]
        return " ".join(topic_name.split("_")[1:]).title()
    except Exception:
        return "Topik Tidak Terdefinisi"


def get_topic_predictions_batch(texts):
    """Prediksi topik menggunakan BERTopic secara batch."""

    texts = list(texts)

    if model_topic is None:
        return ["Topik Tidak Terdefinisi"] * len(texts)

    clean_texts = [str(text).strip() for text in texts]
    results = ["Topik Tidak Terdefinisi"] * len(clean_texts)

    non_empty_indices = [
        idx for idx, text in enumerate(clean_texts)
        if text
    ]

    non_empty_texts = [
        clean_texts[idx]
        for idx in non_empty_indices
    ]

    if not non_empty_texts:
        return results

    try:
        topics, _ = model_topic.transform(non_empty_texts)

        for local_idx, topic_id in zip(non_empty_indices, topics):
            str_topic_id = str(topic_id)

            if str_topic_id in topic_labels:
                results[local_idx] = topic_labels[str_topic_id]

            elif topic_id == -1:
                results[local_idx] = "-"

            else:
                try:
                    topic_info = model_topic.get_topic_info(topic_id)
                    topic_name = topic_info["Name"].values[0]
                    results[local_idx] = " ".join(topic_name.split("_")[1:]).title()
                except Exception:
                    results[local_idx] = "Topik Tidak Terdefinisi"

    except Exception as e:
        print(f">>> Error batch BERTopic: {e}")

    return results


# --- PREPROCESSING ---

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

norm_groups = {
    "tidak": ["gak", "ga", "nggak", "tdk", "enggak"],
    "yang": ["yg"],
    "untuk": ["utk", "untk"],
    "sudah": ["udah", "udh", "sdh", "sdah"],
    "dengan": ["dgn", "dg", "dngn", "dngan", "dng"],
    "karena": ["krn", "karna"],
    "kalau": ["kalo", "klo", "klu", "kl"],
    "belum": ["blm", "belom"],
    "tapi": ["tp"],
    "sama": ["sm"],
    "saja": ["aja"],
    "banget": ["bgt"],
    "saya": ["gw", "gue", "gua"],
    "dalam": ["dlm"],
    "menjadi": ["mnjadi", "mnjdi"],
    "jadi": ["jd", "jdi"],
    "sebagai": ["sbagai", "sbgai", "sbg"],
    "bagus": ["bgus", "bgs"],
    "ibu hamil": ["bumil"],
    "ibu menyusui": ["busui"],
    "makan bergizi gratis": ["mbg"]
}

norm_dict = {
    slang: baku
    for baku, slang_list in norm_groups.items()
    for slang in slang_list
}

list_stopwords = set(stopwords.words("indonesian"))

important_words = {
    "tidak", "bukan", "jangan", "tapi", "namun", "padahal",
    "belum", "kurang", "biar", "supaya", "dukung", "setuju", "masalah"
}

final_stopword_list = list_stopwords - important_words


def cleaning_text(text):
    text = re.sub(r"http\S+|www\S+|https\S+", "", str(text), flags=re.MULTILINE)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"\b(amp|gt|lt)\b", " ", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_text(text):
    return " ".join([
        norm_dict.get(word, word)
        for word in text.split()
    ])


def stopword_removal(text):
    words = text.split()
    return " ".join([
        word for word in words
        if word not in final_stopword_list
    ])


def preprocess_indobert(text):
    return normalize_text(cleaning_text(text).lower())


def preprocess_bertopic(text):
    return stopword_removal(preprocess_indobert(text))