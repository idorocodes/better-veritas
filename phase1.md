# MD 1: Phase 2 Results — Sentence Embeddings & Style-Swap Stability Check

## 1. Phase 2 Objective
Upgrade from surface-level word counting (Phase 1: **TF-IDF + Logistic Regression**) by adding a semantic Transformer model (**`sentence-transformers/all-MiniLM-L6-v2`**) alongside an inference-time **Style-Swap Stability Check**. The goal was to test whether semantic embeddings resist dataset bias (`GonzaloA/fake_news`) better than TF-IDF, and to catch style-dependent failures at prediction time.

## 2. Architecture & Caching
* **Layer 1 — TF-IDF + Logistic Regression:** Cleaned text baseline (`96.08%` test accuracy).
* **Layer 2 — Sentence Embeddings + Logistic Regression:** Encoded all 24,353 train and 8,117 test articles into 384-dimensional vectors using `all-MiniLM-L6-v2`.
  * **One-time CPU encoding time:** ~17m 09s (train) + ~5m 32s (test), cached permanently to `cache/fakenews_emb_train.npy` and `cache/fakenews_emb_test.npy`.
  * **Test Accuracy:** **`91.65%`** (vs. TF-IDF's **`96.08%`**).
* **Layer 3 — Inference-Time Style-Swap Stability Check:** Scores both the original article and a style-flipped twin (calm wire-service tone ↔ loud clickbait tone) carrying the same core claim. If either model flips its verdict (`Real` ↔ `Fake`), the system flags **`⚠️ UNSTABLE`**.

## 3. Comprehensive 10-Test Adversarial Benchmark Results

| # | Test Name | Original Verdict (TF-IDF / Emb) | Style Twin Verdict (TF-IDF / Emb) | Stability |
|---|---|---|---|---|
| 1 | Polished Lie (True: Fake) | `Real` (80.6%) / `Real` (78.8%) | `Fake` (62.8%) / `Fake` (89.0%) | ⚠️ UNSTABLE (Both flipped) |
| 2 | Clickbait Science (True: Real-style) | `Fake` (89.5%) / `Fake` (88.5%) | `Real` (73.0%) / `Real` (81.0%) | ⚠️ UNSTABLE (Both flipped) |
| 3 | Disguised Misinfo (True: Fake) | `Real` (51.8%) / `Real` (87.2%) | `Fake` (84.8%) / `Fake` (81.8%) | ⚠️ UNSTABLE (Both flipped) |
| 4 | Control: Neutral Paraphrase (Real-style) | `Real` (69.1%) / `Fake` (73.8%) | `Real` (53.8%) / `Real` (84.1%) | ⚠️ UNSTABLE (Emb flipped) |
| 5 | Absurd Lie: Calm vs. Clickbait (Fake) | `Real` (85.9%) / `Real` (94.6%) | `Fake` (67.5%) / `Fake` (84.9%) | ⚠️ UNSTABLE (Both flipped) |
| 6 | Subtle Fact-Flip: `2.4%` vs. `42.4%` | `Real` (90.8%) / `Real` (91.1%) | `Real` (88.1%) / `Real` (88.4%) | ✅ STABLE (Missed!) |
| 7 | Contraction Trap (Real-style) | `Real` (88.5%) / `Real` (97.2%) | `Real` (66.5%) / `Real` (94.3%) | ✅ STABLE |
| 8 | AI-Polished Conspiracy (Fake) | `Real` (60.8%) / `Real` (67.5%) | `Fake` (79.7%) / `Fake` (68.2%) | ⚠️ UNSTABLE (Both flipped) |
| 9 | `'Said'` + Weekday Exploit (Fake) | `Real` (99.9%) / `Real` (86.9%) | `Fake` (62.5%) / `Fake` (77.9%) | ⚠️ UNSTABLE (Both flipped) |
| 10 | Health Misinfo: Calm vs. Panic (Fake) | `Fake` (67.9%) / `Fake` (58.6%) | `Fake` (93.6%) / `Fake` (63.7%) | ✅ STABLE |

## 4. Key Findings
1. **Model Upgrades Alone Do Not Cure Dataset Bias:** Upgrading from TF-IDF to a Transformer (`all-MiniLM-L6-v2`) did **not** eliminate style shortcuts. On the absurd moon lie (Test 5), Embeddings was even *more* confidently wrong (`94.6% Real` vs. TF-IDF's `85.9%`).
2. **Smoking-Gun Shortcut Proof (Test 9):** Stuffing a fabricated border-dissolving treaty with `"said"`, weekdays, `"spokesman"`, and `"told reporters"` pushed TF-IDF to **`99.9% Real`** and Embeddings to **`86.9% Real`**. Removing those cues flipped both to `Fake`.
3. **Style-Swap Stability Check Works (6/6 Tone Traps Caught):** Tests 1, 2, 3, 5, 8, and 9 all triggered `⚠️ UNSTABLE`, successfully catching both models judging writing tone instead of truth.
4. **The Remaining Blind Spot (Test 6):** When a lie preserves the calm wire-service tone and alters a single key fact (`2.4%` vs. `42.4%` inflation), **both models and the stability check stay `✅ STABLE — Real`**.

## 5. Next Step: Phase 3 (NLI Evidence Verification)
To catch subtle fact-flips like Test 6 regardless of tone, Phase 3 will introduce a **Natural Language Inference (NLI)** layer that compares extracted claims against trusted reference statements to flag `Contradiction` vs. `Entailment`.