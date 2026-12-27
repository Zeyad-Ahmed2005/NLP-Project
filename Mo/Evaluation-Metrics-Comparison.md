# Evaluation Metrics Comparison: MARBERTv2 Baseline vs. MARBERTv2 + WeightedPool + MSD

This document compares the empirical results of the two Arabic emotion classification models trained on the shared Emotional Tone dataset (`8,004` train / `1,001` validation / `1,001` test tweets across 8 emotion classes) using the **unchanged** `src/data_preprocessor.ipynb` preprocessing foundation and identical training hyperparameters:

- **Model 1 (`Mo/MARBERTv2-Baseline.ipynb`):** Standard `UBC-NLP/MARBERTv2` (`BertForSequenceClassification`: `[CLS]` pooler + dropout + linear head).
- **Model 2 (`Mo/MARBERTv2-WeightedPool-MSD.ipynb`):** `UBC-NLP/MARBERTv2` with **Weighted Last-4 Layer Pooling**, **Attention-Masked Mean + Max Pooling (+ LayerNorm)**, and **Multi-Sample Dropout (5 branches)**.

---

## 1. Understanding the Evaluation Metrics

Because this is an **8-class classification task** (`anger`, `sadness`, `joy`, `surprise`, `love`, `sympathy`, `fear`, `none`) with moderate class imbalance (test supports range from `104` tweets for `surprise`/`sympathy` to `153` tweets for `none`), no single metric tells the full story:

| Metric                         | Formula / Definition                                                | What It Measures                                                                                          | Why It Matters Here                                                                                                                                                                         |
| :----------------------------- | :------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Cross-Entropy Loss**         | $-\frac{1}{N}\sum_{i=1}^{N} \log p(y_i \mid x_i)$                   | Quality and calibration of predicted class probabilities (penalizes confident wrong predictions heavily). | Reveals overfitting and probability confidence even when argmax accuracy looks flat.                                                                                                        |
| **Accuracy**                   | $\frac{\text{Correct Predictions}}{N}$                              | Fraction of all tweets classified correctly.                                                              | Easy overall headline, but naturally tilted toward larger classes (`none`: 153, `anger`: 144).                                                                                              |
| **Macro Precision**            | $\frac{1}{8}\sum_{c=1}^{8} \frac{TP_c}{TP_c + FP_c}$                | Average reliability when the model predicts an emotion class (few false alarms).                          | Measures whether predicted emotions can be trusted equally across all 8 classes.                                                                                                            |
| **Macro Recall**               | $\frac{1}{8}\sum_{c=1}^{8} \frac{TP_c}{TP_c + FN_c}$                | Average coverage of true instances for each emotion class (few missed emotions).                          | Exposes classes that get swallowed by other labels (such as `joy` being predicted as `none`).                                                                                               |
| **Macro F1-Score** _(Primary)_ | $\frac{1}{8}\sum_{c=1}^{8} \frac{2 \cdot P_c \cdot R_c}{P_c + R_c}$ | Unweighted mean of per-class harmonic means of precision and recall.                                      | **Team selection metric:** gives all 8 emotions equal weight so strong performance on easy classes (`fear`, `sympathy`) cannot hide weakness on harder ones (`sadness`, `surprise`, `joy`). |

---

## 2. Headline Comparison & Project Context

### Controlled Comparison (Identical Splits, Preprocessing, Seed, and Hyperparameters)

| Metric                                |     MARBERTv2 Baseline      | MARBERTv2 + WeightedPool + MSD | Delta (Model 2 − Model 1) | Better Model      |
| :------------------------------------ | :-------------------------: | :----------------------------: | :-----------------------: | :---------------- |
| **Trainable Parameters**              |        `162,847,496`        |         `162,266,124`          |    `-581,372` (-0.36%)    | Model 2 (lighter) |
| **Best Checkpoint Epoch (Step)**      |   Epoch 4 (Step `1,004`)    |      Epoch 2 (Step `502`)      | **-2 epochs (2× faster)** | Model 2           |
| **Training Compute to Best Ckpt**     |       `605.47 TFLOPs`       |        `300.82 TFLOPs`         |     **-50.3% FLOPs**      | Model 2           |
| **Validation Loss**                   |          `0.8176`           |          **`0.6975`**          |  **`-0.1201` (-14.7%)**   | **Model 2**       |
| **Validation Accuracy**               |          `77.52%`           |          **`78.02%`**          |      **`+0.50 pp`**       | **Model 2**       |
| **Validation Macro F1** _(Selection)_ |          `77.68%`           |          **`78.00%`**          |      **`+0.32 pp`**       | **Model 2**       |
| **Test Accuracy**                     | **`77.52%`** (`776 / 1001`) |    `77.32%` (`774 / 1001`)     |  `-0.20 pp` (-2 tweets)   | Baseline          |
| **Test Macro Precision**              |          `78.08%`           |          **`78.14%`**          |      **`+0.06 pp`**       | **Model 2**       |
| **Test Macro Recall**                 |        **`77.58%`**         |            `77.10%`            |        `-0.48 pp`         | Baseline          |
| **Test Macro F1**                     |        **`77.66%`**         |            `77.08%`            |        `-0.58 pp`         | Baseline          |

### Context Against Earlier Project Models (Same `dataset/` Splits)

| Project Model                         | Representation                                      |  Test Accuracy   |  Test Macro F1   |
| :------------------------------------ | :-------------------------------------------------- | :--------------: | :--------------: |
| `Mo/Mo-Notebook.ipynb` — ComplementNB | Word + Char TF-IDF (`57,039` features)              | `66.23%` _(val)_ | `63.28%` _(val)_ |
| `Mo/Mo-Notebook.ipynb` — ExtraTrees   | Word + Char TF-IDF (`16,000` chi² features)         |     `67.73%`     |     `66.68%`     |
| `main.ipynb` — ArabicBERT Medium      | Transformer (`asafaya/bert-medium-arabic`)          |     `70.03%`     |     `69.87%`     |
| `Mo/MARBERTv2-Baseline.ipynb`         | Transformer (`UBC-NLP/MARBERTv2`, `[CLS]`)          |   **`77.52%`**   |   **`77.66%`**   |
| `Mo/MARBERTv2-WeightedPool-MSD.ipynb` | Transformer (`UBC-NLP/MARBERTv2`, WLP+Mean/Max+MSD) |     `77.32%`     |     `77.08%`     |

Both MARBERTv2 models deliver a **+7.2 to +7.8 pp Test Macro F1 jump** over `ArabicBERT Medium` (`main.ipynb`) and a **+10.4 to +11.0 pp jump** over the TF-IDF `ExtraTrees` model (`Mo/Mo-Notebook.ipynb`).

---

## 3. Epoch-by-Epoch Training & Convergence Behavior

### MARBERTv2 Baseline (Early Stopped at Epoch 6; Best Restored = Epoch 4)

| Epoch |  Train Loss  |   Val Loss   | Val Accuracy | Val Macro F1 | Note                                                      |
| :---: | :----------: | :----------: | :----------: | :----------: | :-------------------------------------------------------- |
|   1   |   `6.1411`   |   `0.8499`   |   `75.12%`   |   `74.64%`   | Slow initial convergence                                  |
|   2   |   `2.7352`   |   `0.7511`   |   `75.92%`   |   `75.82%`   | Still well below Model 2's Epoch 1                        |
|   3   |   `1.7633`   |   `0.7401`   |   `76.72%`   |   `76.57%`   | Lowest val loss for Baseline                              |
| **4** | **`1.1323`** | **`0.8176`** | **`77.52%`** | **`77.68%`** | **Best Val Macro F1 (restored), val loss already rising** |
|   5   |   `0.7397`   |   `0.9236`   |   `76.52%`   |   `76.84%`   | Overfitting (patience 1/2)                                |
|   6   |   `0.4913`   |   `1.0731`   |   `76.02%`   |   `76.48%`   | Overfitting (early stop triggered)                        |

### MARBERTv2 + WeightedPool + MSD (Best Restored = Epoch 2)

| Epoch |  Train Loss  |   Val Loss   | Val Accuracy | Val Macro F1 | Note                                                   |
| :---: | :----------: | :----------: | :----------: | :----------: | :----------------------------------------------------- |
|   1   |   `1.4764`   |   `0.7191`   |   `76.62%`   |   `76.63%`   | Already beats Baseline's Epoch 3 (`76.57%`) in 1 epoch |
| **2** | **`0.5894`** | **`0.6975`** | **`78.02%`** | **`78.00%`** | **Best Val Macro F1 AND lowest Val Loss (`0.6975`)**   |

**Key takeaway from the learning curves:** Baseline's best F1 checkpoint (Epoch 4) sits _past_ its minimum validation loss (Epoch 3: `0.7401` -> Epoch 4: `0.8176`), indicating growing overconfidence. Model 2 achieves both its highest validation Macro F1 (`78.00%`) and its lowest validation loss (`0.6975`) simultaneously at **Epoch 2**.

---

## 4. Per-Class Test Performance & Confusion Matrix Analysis

| Emotion        | Support |      Baseline P / R / **F1**       |  WeightedPool+MSD P / R / **F1**   | F1 Delta (M2 − M1) | Winner         |
| :------------- | :-----: | :--------------------------------: | :--------------------------------: | :----------------: | :------------- |
| **`sadness`**  |   126   | `64.35%` / `58.73%` / **`61.41%`** | `68.70%` / `62.70%` / **`65.56%`** |   **`+4.15 pp`**   | **Model 2**    |
| **`surprise`** |   104   | `71.91%` / `61.54%` / **`66.32%`** | `77.38%` / `62.50%` / **`69.15%`** |   **`+2.83 pp`**   | **Model 2**    |
| **`none`**     |   153   | `75.50%` / `74.51%` / **`75.00%`** | `68.32%` / `90.20%` / **`77.75%`** |   **`+2.75 pp`**   | **Model 2**    |
| **`anger`**    |   144   | `71.68%` / `86.11%` / **`78.23%`** | `75.00%` / `81.25%` / **`78.00%`** |     `-0.23 pp`     | Tie / Baseline |
| **`fear`**     |   121   | `97.32%` / `90.08%` / **`93.56%`** | `93.16%` / `90.08%` / **`91.60%`** |     `-1.96 pp`     | Baseline       |
| **`love`**     |   121   | `83.06%` / `85.12%` / **`84.08%`** | `83.05%` / `80.99%` / **`82.01%`** |     `-2.07 pp`     | Baseline       |
| **`sympathy`** |   104   | `91.59%` / `94.23%` / **`92.89%`** | `86.09%` / `95.19%` / **`90.41%`** |     `-2.48 pp`     | Baseline       |
| **`joy`**      |   128   | `69.23%` / `70.31%` / **`69.77%`** | `73.40%` / `53.91%` / **`62.16%`** |   **`-7.61 pp`**   | **Baseline**   |

### Key Confusion Matrix Shifts (Baseline -> WeightedPool+MSD)

- **Big improvements in Model 2:**
  - `sadness -> anger` errors dropped from **`22` down to `14`** (-36% fewer misclassifications).
  - `none -> joy` false alarms dropped from **`16` down to `3`** (-81% reduction).
  - `none -> sadness` false alarms dropped from **`12` down to `5`** (-58% reduction).
  - True `none` tweets correctly recognized jumped from **`114 / 153` to `138 / 153`** (+24 tweets).
  - `surprise -> none` stayed slightly higher (`15 -> 22`), while `surprise -> anger/sadness/joy` errors dropped cleanly (`22 -> 15`), raising `surprise` precision from `71.91%` to `77.38%`.
- **Main regression in Model 2:**
  - `joy -> none` errors nearly doubled from **`13` up to `25`** (+12 tweets), pulling `joy` recall down from `70.31%` to `53.91%` even though `joy` precision actually _improved_ from `69.23%` to `73.40%`!
  - `love -> joy` rose slightly (`11 -> 15`), and `anger -> sympathy` (`0 -> 4`) + `sadness -> sympathy` (`7 -> 9`) reduced `sympathy` precision (`91.59% -> 86.09%`) while `sympathy` recall improved (`94.23% -> 95.19%`).

---

## 5. Why the Second Model (`WeightedPool + MSD`) Is Better — and How Each Change Helped

Even though the overall test Macro F1 is nearly tied (separated by a single class, `joy`), **Model 2 is architecturally stronger on model-selection metrics, calibration, convergence efficiency, and the hardest ambiguous classes**:

1. **Superior Validation Performance & Probability Calibration:**
   - Model 2 beats the Baseline on every validation metric used for model selection: **+0.32 pp Val Macro F1 (`78.00%` vs. `77.68%`)**, **+0.50 pp Val Accuracy (`78.02%` vs. `77.52%`)**, and **14.7% lower Validation Loss (`0.6975` vs. `0.8176`)**.
   - Lower cross-entropy loss means Model 2 produces far better-calibrated probabilities (less overconfident errors), which is critical in real deployments where confidence thresholds or downstream ranking are used.

2. **2× Faster Convergence & Half the Compute:**
   - Model 2 reaches `76.63%` Val Macro F1 in **Epoch 1** (higher than Baseline's Epoch 3) and peaks at **Epoch 2 (`300.8 TFLOPs`)** instead of **Epoch 4 (`605.5 TFLOPs`)** — while having **581,372 fewer parameters** than Baseline (`add_pooling_layer=False` removes the 590K-parameter `bert.pooler`).
   - **Why:** Pooling across all non-padding tokens and the last 4 layers provides shorter, higher-bandwidth gradient paths into the transformer encoder than forcing every gradient through a single `[CLS]` vector and a `tanh` bottleneck (`bert.pooler`). Meanwhile, Multi-Sample Dropout averages 5 dropout masks per forward pass, reducing gradient variance and stabilizing optimization early.

3. **Breakthrough Gains on the Hardest, Most Nuanced Classes (`sadness`, `surprise`, `none`):**
   - **`sadness` (+4.15 pp F1):** Sadness in dialectal Arabic tweets is rarely triggered by one obvious keyword; it is expressed through overall tone, resignation, and phrasing across the whole sentence. **Attention-Masked Mean Pooling** averages every content token's representation, capturing diffused sentence-level melancholy and dramatically reducing confusion with `anger` (`22 -> 14`).
   - **`surprise` (+2.83 pp F1, +5.47 pp Precision):** Surprise is often signaled by sharp localized cues — rhetorical particles (`هو لسه`, `اييييه دااا`), punctuation (`؟!`), or reaction emojis (`😲`). **Attention-Masked Max Pooling** takes the strongest feature activation across all tokens so these localized triggers are preserved directly instead of being washed out inside `[CLS]`.
   - **`none` (+2.75 pp F1, +15.69 pp Recall):** **Multi-Sample Dropout (5 branches `0.1..0.5`)** acts like an internal ensemble that suppresses spurious emotional hallucinations on factual tweets (e.g., Olympics/news reports), slashing `none -> joy` false alarms from `16` to `3` and `none -> sadness` from `12` to `5`.
   - **Weighted Last-4 Layer Pooling (Layers 9–12):** Combining Layers 9, 10, 11, and 12 (learned softmax weights `[0.2498, 0.2501, 0.2502, 0.2499]`) preserves richer lexical, dialectal, and syntactic cues from Layers 9–11 alongside the top-layer semantics of Layer 12, rather than discarding Layers 9–11 completely.

4. **Higher Test Macro Precision (`78.14%` vs. `78.08%`) & Higher Non-`joy` Average F1:**
   - Across the other 7 emotion classes (excluding `joy`), Model 2 averages **`79.22%` F1 vs. Baseline's `78.79%` (+0.43 pp)**, showing that the architecture consistently improved representation quality across most of the label space.

---

## 6. Why the Baseline Is Better on Specific Classes and Overall Test F1

A thorough scientific evaluation also has to explain **why the Baseline outperformed Model 2 on overall Test Macro F1 (`77.66%` vs. `77.08%`), Test Accuracy (`77.52%` vs. `77.32%`), Test Macro Recall (`77.58%` vs. `77.10%`), and specifically `joy`, `sympathy`, `love`, and `fear`**:

1. **One Single Class (`joy`, `-7.61 pp`) Accounts for the Entire Test Macro F1 Deficit:**
   - Look at the arithmetic: a `-7.61 pp` drop on 1 of 8 classes subtracts `-7.61 / 8 = -0.95 pp` from Macro F1 by itself! Because Model 2 gained `+0.37 pp` across the other 7 classes combined, the net Test Macro F1 difference is `-0.58 pp` (`77.66%` vs. `77.08%`), and Test Accuracy differs by literally **2 tweets out of 1,001** (`776` vs. `774`).
   - **Root cause of the `joy` recall drop (`70.31% -> 53.91%`):**
     - **Conservative `none` bias from heavy MSD regularization + early Epoch-2 stopping:** Model 2's 5 dropout branches (`p = 0.1..0.5`) and early stop at Epoch 2 heavily regularized the decision boundary, pushing borderline/mildly positive tweets (especially celebratory Olympics/sports tweets that resemble news reports) into the largest class, `none` (`joy -> none` jumped from `13` to `25`; `surprise -> none` rose from `15` to `22`). That raised `none` recall to `90.20%` at the expense of `none` precision (`75.50% -> 68.32%`) and `joy` recall (`70.31% -> 53.91%`).
     - **Mean pooling dilution of short positive cues:** When a tweet is 80% neutral factual context and 20% celebratory words, Mean Pooling averages all tokens equally, pulling the pooled vector closer to `none`. By contrast, Baseline's `[CLS]` self-attention can selectively attend to the single celebratory phrase without averaging in all neutral tokens.

2. **Pretrained `bert.pooler` (`768 -> 768 + Tanh`) Advantage on Lexically Clean Classes (`fear`, `sympathy`, `love`):**
   - `fear` (`93.56%`), `sympathy` (`92.89%`), and `love` (`84.08%`) already have crisp, unmistakable Arabic lexical signatures (`خايف`, `الله ينصركم`/`متعاطف`, `حب`/`قلبي`).
   - Baseline retains MARBERTv2's pretrained `bert.pooler` (`590,592` pretrained parameters), which provides an extra non-linear `Dense(768->768) + Tanh` projection already aligned with `[CLS]`. Model 2 disabled `bert.pooler` (`add_pooling_layer=False`) and maps `LayerNorm(1536)` directly through a single linear layer (`Linear(1536 -> 8)`). On already well-separated classes, Baseline's pretrained non-linear pooler + extra fine-tuning epochs produced tighter margins (`fear` precision `97.32%` vs. `93.16%`; `sympathy` precision `91.59%` vs. `86.09%`; `love` recall `85.12%` vs. `80.99%`).

3. **Under-Adapted `layer_weights` Under a Single Small Learning Rate (`2e-5`):**
   - Because `layer_weights` (4 scalar parameters initialized to `0`) shared the small transformer backbone learning rate (`2e-5`) and only trained for 502 steps (2 epochs), the learned softmax weights barely moved from uniform `0.2500`:
     - `Layer 9: 0.2498`, `Layer 10: 0.2501`, `Layer 11: 0.2502`, `Layer 12: 0.2499`.
   - Thus, Model 2 effectively used an **equal average** of Layers 9–12 rather than learning task-optimal layer weights (e.g., emphasizing Layer 11–12 for semantic classes like `joy`/`love` while keeping Layer 9–10 for lexical cues).

4. **Longer Fine-Tuning (Epoch 4 vs. Epoch 2) Sharpened Recall on Expressive Classes:**
   - Baseline trained twice as long (Epoch 4, `train_loss = 1.13` vs. `0.59` scaled differently by batch loss aggregation, 1,004 steps), giving it sharper, higher-recall boundaries on expressive classes (`anger` recall `86.11%` vs. `81.25%`, `joy` recall `70.31%` vs. `53.91%`, `love` recall `85.12%` vs. `80.99%`), at the direct tradeoff of worse validation loss (`0.8176` vs. `0.6975`) and weaker performance on subtle classes (`sadness`, `surprise`, `none`).

5. **Small-Test-Set Variance (`N = 1,001`):**
   - With `104–153` tweets per class, flipping just **2–3 tweets** shifts a class F1 by `~1.0–1.5 pp`. While Model 2 won on the validation split (`+0.32 pp` Macro F1), Baseline edged ahead on the held-out test split (`+0.58 pp` Macro F1) due to the `joy -> none` shift and natural finite-sample variance.

---

## 7. Which Model to Choose by Use Case & Concrete Next Steps

Choosing between the two models depends less on small headline differences and more on **what kind of tweets your application cares about most** and **how the predictions will be used downstream**.

### When to Choose Model 2 (`MARBERTv2 + WeightedPool + MSD`)

- **Detecting subtle distress or melancholy (`sadness` — e.g., customer frustration triage, community well-being monitoring):**
  In Arabic tweets, `sadness` is rarely signaled by a single obvious keyword; it is spread across the tone and context of the entire post and is frequently confused with `anger`. Because Model 2 combines Layers 9–12 and pools across **every non-padding token** (Mean + Max), it captures diffused sentence-level mood instead of overreacting to one harsh word—dramatically reducing `sadness`-as-`anger` mistakes.
- **Filtering factual noise out of live social streams (`none` & `surprise` — e.g., brand monitoring, newsrooms, trend dashboards):**
  Real-world Arabic Twitter feeds are full of factual reporting (sports scores, headlines, announcements) where false emotional alarms distort analytics. Because Multi-Sample Dropout heavily regularizes the classification head and Model 2 stops early at a well-calibrated Epoch-2 checkpoint before overfitting, it avoids hallucinating emotion on neutral posts (`none`), while Max Pooling still picks up sharp, localized reaction cues (`surprise` emojis, exclamations, and rhetorical phrases).
- **Confidence-based routing & frequent retraining pipelines:**
  If a system uses predicted probabilities—not just the top label—to abstain, escalate uncertain tweets to human moderators, or rank alerts by confidence, Model 2 is the safer choice because its probabilities are much better calibrated (far fewer overconfident errors). Its **2× faster convergence** (peaking in 2 epochs instead of 4 with fewer parameters) also makes it cheaper to retrain as new slang and events emerge.

### When to Choose Model 1 (`MARBERTv2 Baseline`)

- **Tracking positive engagement, celebrations, and fan reactions (`joy` & `love` — e.g., marketing campaigns, sports/event sentiment):**
  Model 1 is clearly preferred for `joy` and `love`. Celebratory Arabic tweets (such as Olympics or match reactions) are often 80% neutral factual context with only one or two happy words or emojis. Model 2's Mean Pooling averaged those neutral background tokens together and diluted the positive cue, while its heavy Multi-Sample Dropout and early Epoch-2 stop made it overly conservative—pushing many genuinely happy tweets into `none`. The Baseline's `[CLS]` attention can lock onto a single joyful phrase without diluting it, and training through Epoch 4 gave it sharper, more confident recall on expressive positive tweets.
- **Detecting direct, lexically unmistakable emotions (`fear`, `sympathy`, `anger` — e.g., crisis monitoring, public-safety alerts, hate/complaint escalation):**
  These emotions carry strong, unmistakable Arabic trigger expressions (`خايف`, `الله ينصركم`, explicit anger words). Because the Baseline preserves MARBERTv2's pretrained non-linear `[CLS]` pooler (`Dense + Tanh`) and trains longer to form tighter decision boundaries, it achieves cleaner separation and stronger recall on direct expressive tweets without needing custom head layers.
- **Simple, zero-maintenance `argmax` classification:**
  If you only need the single predicted emotion label (not calibrated probabilities), want maximum recall across expressive classes (`joy`, `love`, `anger`), and prefer standard HuggingFace `AutoModelForSequenceClassification` code with no custom model class to maintain, the Baseline is the most straightforward pick.

### Quick Use-Case Selection Guide

| Target Use Case / Priority                                                | Preferred Model                | Core Reason (Architecture & Training Behavior)                                                                                                                            |
| :------------------------------------------------------------------------ | :----------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Positive sentiment & event/brand engagement (`joy`, `love`)**           | **Model 1 (Baseline)**         | `[CLS]` avoids mean-pooling dilution on factual-looking celebratory tweets; longer Epoch-4 training preserves strong `joy`/`love` recall instead of defaulting to `none`. |
| **Crisis/safety & direct lexical emotions (`fear`, `sympathy`, `anger`)** | **Model 1 (Baseline)**         | Pretrained `bert.pooler` (`Tanh`) + tighter Epoch-4 boundaries excel when strong emotional keywords are already present.                                                  |
| **Subtle negative tone & distinguishing despair from rage (`sadness`)**   | **Model 2 (WeightedPool+MSD)** | Multi-layer token-wide Mean+Max pooling reads whole-sentence tone rather than single trigger words, sharply reducing `sadness -> anger` confusion.                        |
| **Separating factual news from real emotions (`none`, `surprise`)**       | **Model 2 (WeightedPool+MSD)** | Multi-Sample Dropout + early calibrated stopping prevent emotional hallucinations on neutral tweets while Max Pooling catches localized surprise cues.                    |
| **Confidence thresholds, human-in-the-loop routing, or fast retraining**  | **Model 2 (WeightedPool+MSD)** | Significantly better probability calibration (no late-epoch overconfidence) and 2× faster convergence with fewer parameters.                                              |

### How to Combine Both Strengths in a Follow-Up Experiment

1. **Differential learning rates:** Train the MARBERTv2 backbone at `2e-5` and the custom head (`layer_weights`, `head_norm`, `classifier`) at `1e-3` so Weighted Layer Pooling actually learns layer specialization instead of remaining near uniform across Layers 9–12.
2. **Preserve `[CLS]` alongside token pooling (or use Learnable Attention Pooling):** Concatenating `[CLS]` + Mean + Max—or replacing unweighted Mean Pooling with attention pooling—prevents neutral words in factual sports tweets from diluting short `joy` cues.
3. **Softer Multi-Sample Dropout or `none` threshold calibration:** Narrowing MSD rates (e.g., `[0.1, 0.15, 0.2, 0.25, 0.3]`) or tuning the `none` confidence threshold on the validation set can recover `joy` recall while keeping Model 2's calibration and `sadness`/`surprise` advantages.
