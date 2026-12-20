# import math
# import string
# from collections import Counter


# def tokenize(text: str) -> list[str]:
#     return (
#         text.lower()
#         .translate(str.maketrans("", "", string.punctuation))
#         .split()
#     )


# def compute_tfidf(documents: list[str]) -> list[dict[str, float]]:
   
#     tokenized_docs = [tokenize(doc) for doc in documents]
#     num_docs = len(tokenized_docs)

 
#     doc_freq = Counter()
#     for tokens in tokenized_docs:
#         for word in set(tokens):  
#             doc_freq[word] += 1

   
#     idf = {
#         word: math.log(num_docs / count)
#         for word, count in doc_freq.items()
#     }

  
#     tfidf_scores = []
#     for tokens in tokenized_docs:
#         counts = Counter(tokens)
#         total_words = len(tokens)
#         doc_tfidf = {
#             word: (count / total_words) * idf[word]
#             for word, count in counts.items()
#         }
#         tfidf_scores.append(doc_tfidf)

#     return tfidf_scores


# # Quick test
# sample_docs = [
#     "I am a boy, yes.",
#     "I am a girl, no.",
#     "Oil prices soar today, oil hits record.",
# ]
# for i, scores in enumerate(compute_tfidf(sample_docs)):
#     print(f"Doc {i}:", {k: round(v, 3) for k, v in scores.items()})




from sklearn.feature_extraction.text import TfidfVectorizer
from loaddataset import get_tr_data,get_te_data


import re

def clean_text(text: str) -> str:
    # Remove datelines like "LONDON (Reuters) -" or "WASHINGTON (AP) -"
    text = re.sub(r"^[A-Z\s,.]+\([A-Za-z\s]+\)\s*[-–—]\s*", "", text)
    # Remove publisher/credit artifacts
    text = re.sub(
        r"\b(reuters|associated press|getty images|featured image|image via|read more)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Remove URLs and @mentions
    text = re.sub(r"http\S+|www\.\S+|@\w+", "", text)
    # Clean up extra whitespace
    return re.sub(r"\s+", " ", text).strip()

train_df = get_tr_data()
test_df = get_te_data()

train_texts = train_df["text"].astype(str).apply(clean_text)
train_labels = train_df["label"].astype(int)

test_texts = test_df["text"].astype(str).apply(clean_text)
test_labels = test_df["label"].astype(int)



vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=50000,
    ngram_range=(1, 2),
)
X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)

