# MD 0: Hybrid Fake News Detection — Project Log (Phase 1)

## 1. Project Goal & Philosophy
* **Core Objective:** Learn advanced AI concepts through hands-on building by constructing a **hybrid/ensemble Fake News classifier (`Real` vs. `Fake`)**.
* **Engineering Thesis:** Single-technology models look impressive on standard test splits while hiding severe blind spots. By exposing *how* and *why* a simple baseline breaks, we can intentionally layer complementary technologies (TF-IDF + Sentence Embeddings + future Evidence Verification) to cover those gaps.

---

## 2. Dataset Evolution
1. **AG News (`fancyzhx/ag_news`):** Started with headline + short description topic classification (120k train / 7.6k test). Hit **92.18%** baseline accuracy.
2. **BBC News (`SetFit/bbc-news`):** Upgraded to full-length articles across 5 topics (`Tech`, `Business`, `Sport`, `Entertainment`, `Politics`). Hit **96.60%** baseline accuracy.
3. **Final Pivot — Fake News (`GonzaloA/fake_news`):** Refined the project goal from topic classification to **binary Fake News classification (`0: Fake`, `1: Real`)**.
   * **Size:** ~40,587 full-length articles (`24,353` train / `8,117` validation / `8,117` test).
   * **Pipeline:** Cached locally as `.pkl` files (`fakenews_train_df.pkl` and `fakenews_test_df.pkl`) via `loaddataset.py` for instant loading.

---

## 3. Phase 1: TF-IDF + Logistic Regression Baseline

### Initial Run (Raw Text)
* **Test Accuracy:** **96.85%** (0.97 F1 on both `Fake` and `Real` across 8,117 unseen articles).
* **Adversarial Attack Test Results:**
  * *Polished Lie (True: Fake):* Predicted **`Real` (90.2% confident)**
  * *Clickbait Style (True: Real-style event):* Predicted **`Fake` (88.8% confident)**
  * *Disguised Misinformation (True: Fake):* Predicted **`Fake` (52.5% confident)**

### Artifact Cleaning & Weight Inspection
To prevent the model from cheating off obvious tags, we added `clean_text()` to strip:
* Datelines (e.g., `LONDON (Reuters) -`, `WASHINGTON (AP) -`)
* Publisher names (`Reuters`, `Associated Press`, `Getty Images`, `Featured image`, `Image via`, `Read more`)
* URLs and `@mentions`

* **Cleaned Test Accuracy:** **96.08%** (only a ~0.77% drop).
* **Cleaned Adversarial Attack Results:**
  * *Polished Lie (True: Fake):* Predicted **`Real` (82.5% confident)**
  * *Clickbait Style (True: Real-style event):* Predicted **`Fake` (89.6% confident)**
  * *Disguised Misinformation (True: Fake):* Predicted **`Real` (54.9% confident)** — flipped!

### Inside the Model's Brain (Top Trigger Words)
* **Pushing Toward `FAKE` (Blog / Social Media Habits):**
  * Embedded media/URL junk: `com`, `twitter com`, `pic`, `pic twitter`, `video`, `watch`
  * Casual contractions: `didn`, `doesn`, `isn`, `don`
  * Emotional/partisan phrasing: `just`, `like`, `fact`, `america`, `gop`, `isis`, `president trump`, `president obama`
* **Pushing Toward `REAL` (Wire-Service Habits):**
  * Heavy quote attribution: **`said` (`+17.613` weight — nearly 3× stronger than any other word)**, `told`, `spokesman`, `said statement`, `told reporters`
  * Dateline/time words: `monday`, `tuesday`, `wednesday`, `thursday`, `friday`, `nov`
  * Formal house style: `president donald`, `president barack` (using full names on first reference)

---

## 4. Key Diagnosis: Shortcut Learning (Dataset Bias)
* **Not Overfitting:** Overfitting fails on the unseen test split. Our model scored **96.08%** on 8,117 unseen test articles.
* **Shortcut Learning (Spurious Correlation):** TF-IDF mathematically did its job—it found lazy cheat codes that exist in both the train and test splits (`"said"` + weekdays = `Real`, contractions + `pic.twitter` = `Fake`).
* **The Core Limitation:** Because TF-IDF only counts words, it acts as a **style detector**, not a truth detector. Anyone who writes a lie in calm, journalistic style passes as `Real`.

---

## 5. Next Steps (Phase 2 & Beyond)
1. **Phase 2 — Sentence Embeddings (`sentence-transformers`):** Add `all-MiniLM-L6-v2` to capture deep semantic meaning and context across full sentences, comparing it side-by-side against the 96.08% TF-IDF baseline on the exact same cleaned dataset and attack articles.
2. **Phase 3 — Hybrid Agreement Engine:** Blend TF-IDF and Embedding probabilities into one unified output, adding a **disagreement flag** when the two models conflict.
3. **Phase 4 (Optional) — Fact-Checking / Verification:** Combine claim extraction, live retrieval (RAG), and Natural Language Inference (NLI) to verify actual real-world truth beyond style and semantics.