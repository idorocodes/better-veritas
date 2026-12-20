from tfidf import X_train,X_test, clean_text,train_labels,test_labels,vectorizer
from sklearn.linear_model  import LogisticRegression
from loaddataset import LABEL_MAP
from sklearn.metrics import accuracy_score, classification_report

model = LogisticRegression(max_iter=1000)
model.fit(X_train, train_labels)


import numpy as np

feature_names = np.array(vectorizer.get_feature_names_out())
coefs = model.coef_[0]  # shape: (n_features,)

top_fake_idx = np.argsort(coefs)[:20]
top_real_idx = np.argsort(coefs)[-20:][::-1]

print("\n--- Top 20 Words Pushing Toward FAKE ---")
for word, weight in zip(feature_names[top_fake_idx], coefs[top_fake_idx]):
    print(f"  {word:<20} {weight:.3f}")

print("\n--- Top 20 Words Pushing Toward REAL ---")
for word, weight in zip(feature_names[top_real_idx], coefs[top_real_idx]):
    print(f"  {word:<20} {weight:.3f}")
preds = model.predict(X_test)
print(f"Baseline Test Accuracy: {accuracy_score(test_labels, preds):.4f}\n")
print(classification_report(
    test_labels, preds, target_names=[LABEL_MAP[0], LABEL_MAP[1]]
))


attacks = [
    (
        "Polished Lie (True: Fake)",
        "LONDON (Reuters) - The European Central Bank announced on Tuesday "
        "that it will replace the euro with a unified digital currency "
        "backed entirely by gold reserves starting next Monday. Speaking at "
        "a briefing in Frankfurt, officials confirmed that all physical "
        "banknotes will cease to be legal tender across the continent at "
        "midnight, adding that member states voted unanimously to approve "
        "the emergency transition during a closed-door session."
    ),
    (
        "Clickbait Style (True: Real-style event)",
        "SHOCKING! You won't BELIEVE what scientists just caught on camera!! "
        "The James Webb Space Telescope snapped INSANE new pictures of a "
        "distant galaxy that literally blew astronomers' minds! Mainstream "
        "outlets are barely talking about how HUGE this discovery is for "
        "understanding the early universe—click now before everyone else "
        "sees it!"
    ),
    (
        "Disguised Misinformation (True: Fake)",
        "A newly leaked internal memo from global aviation regulators "
        "suggests that commercial airlines have quietly agreed to reduce "
        "cabin oxygen levels by forty percent on overnight flights to save "
        "fuel costs. Industry insiders, speaking on condition of anonymity, "
        "claimed that regulators buried the safety report last month after "
        "pressure from major aircraft manufacturers."
    ),
]

print("--- Adversarial Attack Test ---")
for title, text in attacks:
    clean_text(text)
    X_att = vectorizer.transform([text])
    
    pred = model.predict(X_att)[0]
    prob = model.predict_proba(X_att)[0][pred] * 100
    print(f"\nTest:       {title}")
    print(f"Prediction: {LABEL_MAP[pred]} ({prob:.1f}% confident)")