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

