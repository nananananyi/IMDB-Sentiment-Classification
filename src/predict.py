
from pathlib import Path
import json
import argparse
import joblib
import torch

from preprocess import preprocess_baseline, preprocess_deep
from deep_data import encode_text
from deep_models import build_model

ROOT = Path(__file__).resolve().parents[1]


class SentimentClassifier:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        with open(
            ROOT / "configs/vocab.json",
            encoding="utf-8"
        ) as f:
            self.vocab = json.load(f)

        with open(
            ROOT / "configs/fusion.json",
            encoding="utf-8"
        ) as f:
            self.config = json.load(f)

        self.lr = joblib.load(
            ROOT / "checkpoints/tfidf_lr.joblib"
        )

        self.cnn = self.load_model(
            "TextCNN", "TextCNN_word2vec.pt"
        )

        self.gru = self.load_model(
            "BiGRU", "BiGRU_word2vec.pt"
        )

    def load_model(self, name, filename):

        model = build_model(name, len(self.vocab))

        model.load_state_dict(
            torch.load(
                ROOT / "checkpoints" / filename,
                map_location="cpu",
                weights_only=True
            )
        )

        return model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, text):

        # LR 特征提取
        baseline_text = preprocess_baseline(text)

        features = self.lr["vectorizer"].transform(
            [baseline_text]
        )

        p_lr = self.lr["model"].predict_proba(
            features
        )[0, 1]

        # 深度模型文本编码
        deep_text = preprocess_deep(text)

        ids, length = encode_text(
            deep_text, self.vocab, max_len=256
        )

        x = torch.tensor(
            [ids], dtype=torch.long
        ).to(self.device)

        lengths = torch.tensor([length])

        p_cnn = torch.softmax(
            self.cnn(x, lengths), dim=1
        )[0, 1].item()

        p_gru = torch.softmax(
            self.gru(x, lengths), dim=1
        )[0, 1].item()

        # 加权软投票
        w1, w2, w3 = self.config["weights"]

        probability = (
            w1 * p_lr
            + w2 * p_cnn
            + w3 * p_gru
        )

        return {
            "LR": float(p_lr),
            "TextCNN": p_cnn,
            "BiGRU": p_gru,
            "Fusion": float(probability),
            "Sentiment": (
                "Positive" if probability >= 0.5
                else "Negative"
            )
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    args = parser.parse_args()

    classifier = SentimentClassifier()

    result = classifier.predict(args.text)

    for key, value in result.items():
        print(f"{key}: {value}")
