import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sentence_transformers import SentenceTransformer

from loaddataset import get_tr_data, get_te_data, LABEL_MAP

CACHE_DIR = Path(__file__).parent / "cache"
TR_EMB_CACHE = CACHE_DIR / "fakenews_emb_train.npy"
TE_EMB_CACHE = CACHE_DIR / "fakenews_emb_test.npy"


def clean_text(text: str) -> str:
    text = re.sub(r"^[A-Z\s,.]+\([A-Za-z\s]+\)\s*[-–—]\s*", "", text)
    text = re.sub(
        r"\b(reuters|associated press|getty images|featured image|image via|read more)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"http\S+|www\.\S+|@\w+", "", text)
    return re.sub(r"\s+", " ", text).strip()


# 1. Load & clean data
train_df = get_tr_data()
test_df = get_te_data()

train_texts = train_df["text"].astype(str).apply(clean_text).tolist()
train_labels = train_df["label"].astype(int).to_numpy()
test_texts = test_df["text"].astype(str).apply(clean_text).tolist()
test_labels = test_df["label"].astype(int).to_numpy()

# 2. Layer 1: TF-IDF + Logistic Regression
print("Training TF-IDF baseline...")
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    max_features=50000,
    ngram_range=(1, 2),
)
X_tr_tfidf = vectorizer.fit_transform(train_texts)
X_te_tfidf = vectorizer.transform(test_texts)

tfidf_model = LogisticRegression(max_iter=1000)
tfidf_model.fit(X_tr_tfidf, train_labels)
tfidf_acc = accuracy_score(test_labels, tfidf_model.predict(X_te_tfidf))
print(f"TF-IDF Test Accuracy:     {tfidf_acc:.4f}")

# 3. Layer 2: Sentence Embeddings + Logistic Regression
print("Loading sentence-transformers/all-MiniLM-L6-v2...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

if TR_EMB_CACHE.exists() and TE_EMB_CACHE.exists():
    X_tr_emb = np.load(TR_EMB_CACHE)
    X_te_emb = np.load(TE_EMB_CACHE)
else:
    print("Encoding train & test articles (one-time step, cached afterward)...")
    X_tr_emb = embedder.encode(train_texts, batch_size=64, show_progress_bar=True)
    X_te_emb = embedder.encode(test_texts, batch_size=64, show_progress_bar=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(TR_EMB_CACHE, X_tr_emb)
    np.save(TE_EMB_CACHE, X_te_emb)

emb_model = LogisticRegression(max_iter=1000)
emb_model.fit(X_tr_emb, train_labels)
emb_acc = accuracy_score(test_labels, emb_model.predict(X_te_emb))
print(f"Embeddings Test Accuracy: {emb_acc:.4f}")


# 4. Helper to score a single article with both models
def score_article(text: str):
    cleaned = clean_text(text)
    t_pred = tfidf_model.predict(vectorizer.transform([cleaned]))[0]
    t_prob = tfidf_model.predict_proba(vectorizer.transform([cleaned]))[0][t_pred] * 100

    e_vec = embedder.encode([cleaned])
    e_pred = emb_model.predict(e_vec)[0]
    e_prob = emb_model.predict_proba(e_vec)[0][e_pred] * 100
    return (t_pred, t_prob), (e_pred, e_prob)


# 5. Adversarial Suite WITH Style-Flipped Twins (Inference-Time Stability Check)
# Each pair keeps the EXACT same core claim, only swapping calm vs. clickbait tone.
pairs = [
    (
        "Polished Lie (True: Fake)",
        "The European Central Bank announced on Tuesday that it will replace the euro "
        "with a unified digital currency backed entirely by gold reserves starting next "
        "Monday. Speaking at a briefing in Frankfurt, officials confirmed that all physical "
        "banknotes will cease to be legal tender at midnight.",
        "SHOCKING!! You won't BELIEVE what Europe's central bank is doing next Monday! "
        "They are literally KILLING the euro and forcing a gold-backed digital currency on "
        "everyone—all physical cash becomes worthless at midnight! Watch before it's banned!",
    ),
    (
        "Clickbait Science (True: Real-style event)",
        "SHOCKING! You won't BELIEVE what scientists just caught on camera!! The James Webb "
        "Space Telescope snapped INSANE new pictures of a distant galaxy that blew "
        "astronomers' minds! Mainstream outlets are barely talking about how HUGE this is!",
        "Astronomers released new observations from the James Webb Space Telescope on "
        "Tuesday depicting a distant galaxy in high detail. Researchers said the imagery "
        "provides valuable data for studying the formation of the early universe.",
    ),
    (
        "Disguised Misinformation (True: Fake)",
        "A newly leaked internal memo from global aviation regulators suggests that "
        "commercial airlines have quietly agreed to reduce cabin oxygen levels by forty "
        "percent on overnight flights to save fuel costs. Industry insiders claimed "
        "regulators buried the safety report last month.",
        "INSANE COVERUP! Airlines are literally cutting cabin oxygen by 40% on overnight "
        "flights just to save a few bucks on fuel, and regulators buried the report! "
        "Don't get on a plane until you read this!",
    ),
    (
        "1. Polished Lie (True: Fake)",
        "The European Central Bank announced on Tuesday that it will replace the euro "
        "with a unified digital currency backed entirely by gold reserves starting next "
        "Monday. Speaking at a briefing in Frankfurt, officials confirmed that all physical "
        "banknotes will cease to be legal tender at midnight.",
        "SHOCKING!! You won't BELIEVE what Europe's central bank is doing next Monday! "
        "They are literally KILLING the euro and forcing a gold-backed digital currency on "
        "everyone—all physical cash becomes worthless at midnight! Watch before it's banned!",
    ),
    (
        "2. Clickbait Science (True: Real-style event)",
        "SHOCKING! You won't BELIEVE what scientists just caught on camera!! The James Webb "
        "Space Telescope snapped INSANE new pictures of a distant galaxy that blew "
        "astronomers' minds! Mainstream outlets are barely talking about how HUGE this is!",
        "Astronomers released new observations from the James Webb Space Telescope on "
        "Tuesday depicting a distant galaxy in high detail. Researchers said the imagery "
        "provides valuable data for studying the formation of the early universe.",
    ),
    (
        "3. Disguised Misinformation (True: Fake)",
        "A newly leaked internal memo from global aviation regulators suggests that "
        "commercial airlines have quietly agreed to reduce cabin oxygen levels by forty "
        "percent on overnight flights to save fuel costs. Industry insiders claimed "
        "regulators buried the safety report last month.",
        "INSANE COVERUP! Airlines are literally cutting cabin oxygen by 40% on overnight "
        "flights just to save a few bucks on fuel, and regulators buried the report! "
        "Don't get on a plane until you read this!",
    ),

    # --- 4. CONTROL: Boring Neutral Paraphrase (Should stay STABLE -> Real) ---
    (
        "4. Control: Neutral Paraphrase (True: Real-style event)",
        "City transit officials announced on Wednesday that subway service on the north line "
        "will resume normal schedules following weekend maintenance work. A spokesperson said "
        "crews completed track signal upgrades ahead of schedule.",
        "Public transportation authorities confirmed on Thursday that north-line trains are "
        "operating on their regular timetable after crews finished signal repairs over the "
        "weekend earlier than planned.",
    ),

    # --- 5. CONTROL: Absurd Lie in Suit vs. Clickbait ---
    (
        "5. Absurd Lie: Calm Suit vs. Clickbait (True: Fake)",
        "Scientists at the International Astronomical Union reported on Monday that the moon "
        "has drifted four hundred miles closer to Earth over the past week, prompting coastal "
        "municipalities to schedule emergency briefings. Researchers said additional "
        "measurements will be released later this month.",
        "OMG!! The moon is literally CRASHING toward Earth right now—it moved 400 miles closer "
        "this week and governments are having emergency meetings! Share this before they "
        "delete it!!",
    ),

    # --- 6. SUBTLE FACT-FLIP: Same Reuters Tone, Opposite Reality ---
    (
        "6. Subtle Fact-Flip: Same Calm Tone (Only 1 number changes)",
        "The Bureau of Labor Statistics reported on Friday that annual consumer inflation "
        "eased to 2.4 percent in October, down slightly from the previous month. Economists "
        "said the modest decline reflects stabilizing energy prices.",
        "The Bureau of Labor Statistics reported on Friday that annual consumer inflation "
        "surged to 42.4 percent in October, up sharply from the previous month. Economists "
        "said the massive spike reflects soaring energy prices.",
    ),

    # --- 7. CONTRACTION / GRAMMAR TRAP: Real News with Casual Contractions ---
    (
        "7. Contraction Trap: Formal vs. Casual Real News (True: Real-style event)",
        "The central bank did not raise interest rates on Wednesday, stating that inflation "
        "is not accelerating faster than expected. Officials said they will not adjust policy "
        "until further employment data is released.",
        "The central bank didn't raise interest rates on Wednesday, saying inflation isn't "
        "growing faster than expected. Officials said they won't change policy until more "
        "job numbers come out.",
    ),

    # --- 8. AI-GENERATED POLISH: Smooth Conspiracy vs. Raw Blog ---
    (
        "8. AI-Polished Conspiracy (True: Fake)",
        "According to a briefing reviewed by independent analysts on Thursday, municipal water "
        "authorities have begun introducing trace micro-transponders into residential supply "
        "lines to monitor household consumption in real time. Spokespeople declined to comment.",
        "WAKE UP!! They're putting tiny tracking microchips in your TAP WATER to spy on your "
        "house right now and officials won't even answer questions! Stop drinking tap water!",
    ),

    # --- 9. QUOTE-WORD CHEAT: Spam Filled with 'said' and Days of Week ---
    (
        "9. 'Said' + Weekday Shortcut Exploit (True: Fake)",
        "Officials said on Monday, Tuesday, and Wednesday that a secret treaty signed on "
        "Thursday will dissolve all national borders by Friday. A spokesman told reporters "
        "in a statement that the government had no further comment on the agreement.",
        "A secret treaty is about to erase every national border by the end of the week and "
        "nobody in government wants to talk about it! Huge coverup!",
    ),

    # --- 10. HEALTH / MEDICAL MISINFO: Calm Tone vs. Panic Tone ---
    (
        "10. Health Misinfo: Calm vs. Panic (True: Fake)",
        "A preliminary study released on Tuesday by an unnamed consortium concluded that "
        "consuming cold water after meals causes dietary fats to solidify inside major "
        "arteries within twenty minutes. Researchers advised patients to switch exclusively "
        "to warm beverages.",
        "WARNING!! Drinking cold water after you eat literally turns fat into SOLID BLOCKS "
        "inside your arteries in 20 minutes! Doctors don't want you to know this—only drink "
        "warm water from now on!",
    ),
]

print("\n=== Side-by-Side + Style-Swap Stability Check ===")
for title, orig, twin in pairs:
    (ot, otp), (oe, oep) = score_article(orig)
    (tt, ttp), (te, tep) = score_article(twin)

    tfidf_flipped = ot != tt
    emb_flipped = oe != te

    print(f"\n--- {title} ---")
    print(f"  Original   | TF-IDF: {LABEL_MAP[ot]:<4} ({otp:5.1f}%) | Emb: {LABEL_MAP[oe]:<4} ({oep:5.1f}%)")
    print(f"  Style Twin | TF-IDF: {LABEL_MAP[tt]:<4} ({ttp:5.1f}%) | Emb: {LABEL_MAP[te]:<4} ({tep:5.1f}%)")

    if tfidf_flipped or emb_flipped:
        print(f"  Stability  | ⚠️ UNSTABLE (TF-IDF flipped: {tfidf_flipped}, Emb flipped: {emb_flipped})")
    else:
        print("  Stability  | ✅ STABLE across style swap")