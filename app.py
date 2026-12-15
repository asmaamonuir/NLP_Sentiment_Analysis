
import streamlit as st
import numpy as np
import pickle
import json
import re
import emoji
import contractions
import torch
import nltk

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

from transformers import AutoTokenizer, AutoModelForSequenceClassification

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# NLTK resources
for resource in ['stopwords', 'punkt', 'punkt_tab', 'wordnet', 'omw-1.4']:
    nltk.download(resource, quiet=True)

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

MODEL_PATH = "/content/saved_models"

# Text preprocessing
stop_words = set(stopwords.words('english'))
stop_words -= {'not', 'no', 'nor', 'never'}

lemmatizer = WordNetLemmatizer()


def preprocess_text(text):

    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'@\w+', '', text)

    text = emoji.demojize(text)
    text = contractions.fix(text)

    text = re.sub(r'#', '', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

    return ' '.join(tokens)


@st.cache_resource
def load_resources():

    with open(f"{MODEL_PATH}/keras_tokenizer.pkl", "rb") as f:
        keras_tokenizer = pickle.load(f)

    with open(f"{MODEL_PATH}/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    with open(f"{MODEL_PATH}/config.json") as f:
        config = json.load(f)

    rnn = load_model(f"{MODEL_PATH}/rnn_model.keras")
    lstm = load_model(f"{MODEL_PATH}/lstm_model.keras")

    bert_path = f"{MODEL_PATH}/distilbert_sentiment_model"

    bert_tokenizer = AutoTokenizer.from_pretrained(bert_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    bert_model = AutoModelForSequenceClassification.from_pretrained(
        bert_path
    ).to(device)

    bert_model.eval()

    return (
        keras_tokenizer,
        label_encoder,
        config,
        rnn,
        lstm,
        bert_tokenizer,
        bert_model,
        device
    )


st.title("💬 Sentiment Analysis System")

st.write(
    "Analyze tweets using Simple RNN, BiLSTM and DistilBERT."
)

try:

    (
        keras_tokenizer,
        label_encoder,
        config,
        rnn,
        lstm,
        bert_tokenizer,
        bert_model,
        device
    ) = load_resources()

    st.success("Models loaded successfully!")

    tweet = st.text_area(
        "Enter your tweet:",
        placeholder="Write your tweet here..."
    )

    selected_model = st.selectbox(
        "Choose Model:",
        ["Simple RNN", "BiLSTM", "DistilBERT"]
    )

    if st.button("Analyze Sentiment"):

        if not tweet.strip():

            st.warning("Please enter a tweet.")

        else:

            if selected_model in ["Simple RNN", "BiLSTM"]:

                clean_text = preprocess_text(tweet)

                sequence = keras_tokenizer.texts_to_sequences(
                    [clean_text]
                )

                padded = pad_sequences(
                    sequence,
                    maxlen=config["max_len"],
                    padding="post",
                    truncating="post"
                )

                model = rnn if selected_model == "Simple RNN" else lstm

                probabilities = model.predict(
                    padded,
                    verbose=0
                )[0]

            else:

                inputs = bert_tokenizer(
                    tweet,
                    return_tensors="pt",
                    truncation=True,
                    padding="max_length",
                    max_length=128
                )

                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

                with torch.no_grad():

                    outputs = bert_model(**inputs)

                    probabilities = torch.softmax(
                        outputs.logits,
                        dim=1
                    ).cpu().numpy()[0]

            predicted_index = int(np.argmax(probabilities))

            predicted_label = label_encoder.inverse_transform(
                [predicted_index]
            )[0]

            confidence = float(probabilities[predicted_index])

            st.divider()

            st.subheader("Prediction Result")

            st.success(f"Sentiment: {predicted_label}")

            st.metric(
                "Confidence",
                f"{confidence * 100:.2f}%"
            )

            st.subheader("Class Probabilities")

            for index, label in enumerate(label_encoder.classes_):

                probability = float(probabilities[index])

                st.write(
                    f"{label}: {probability * 100:.2f}%"
                )

                st.progress(probability)

except Exception as e:

    st.error(f"Application Error: {e}")
