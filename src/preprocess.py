
import re
import html
from functools import lru_cache
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import SnowballStemmer

# 情感相关词，即使属于停用词也保留
KEEP_WORDS = {
    "not", "no", "never", "nor", "neither",
    "without", "very", "too", "really",
    "but", "however", "only", "more",
    "most", "less", "least", "still"
}

STOP_WORDS = set(ENGLISH_STOP_WORDS) - KEEP_WORDS

stemmer = SnowballStemmer("english")


def clean_text(text):
    text = html.unescape(str(text))
    text = text.lower()
    text = text.replace("’", "'")

    # 去除 HTML 标签
    text = re.sub(r"<[^>]+>", " ", text)

    # 展开常见否定缩写
    text = text.replace("can't", "can not")
    text = text.replace("won't", "will not")
    text = text.replace("shan't", "shall not")
    text = re.sub(r"n't\b", " not", text)

    # 提取英文单词
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text)

    return " ".join(tokens)


def tokenize(text):
    return clean_text(text).split()


@lru_cache(maxsize=100000)
def stem_word(word):
    return stemmer.stem(word)


def preprocess_baseline(text):
    tokens = tokenize(text)

    return " ".join(
        stem_word(word)
        for word in tokens
        if word not in STOP_WORDS
    )


def preprocess_deep(text):
    return clean_text(text)
