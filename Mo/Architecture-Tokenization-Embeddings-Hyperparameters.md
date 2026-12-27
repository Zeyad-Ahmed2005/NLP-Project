# Technical Reference: Architecture, Tokenization, TF-IDF vs. Embeddings, and Hyperparameters

This document explains every technical component behind the two MARBERTv2 emotion classification notebooks in `Mo/` — **`Mo/MARBERTv2-Baseline.ipynb`** and **`Mo/MARBERTv2-WeightedPool-MSD.ipynb`** — and contrasts their transformer representations with the classic TF-IDF pipeline used in **`Mo/Mo-Notebook.ipynb`**.

---

## 1. End-to-End Pipeline & Preprocessing Foundation (`src`)

Both MARBERTv2 notebooks strictly reuse the **unchanged** preprocessing pipeline from `src/data_preprocessor.ipynb` (verified in-memory against `dataset/cleaned.csv`, `dataset/label_mapping.json`, and the shared 80/10/10 stratified splits):

1. **Raw dataset (`dataset/original.csv`):** `10,065` rows.
2. **Valid row filtering:** Drop null/blank tweets and unknown labels (`10,064` rows retained; `none` is explicitly kept as valid label ID `7`).
3. **Original deduplication & conflict removal:** Remove exact `(TWEET, LABEL)` duplicates and drop all copies of tweets that carry conflicting labels (`10,012` rows).
4. **Minimal Arabic-safe text cleaning (`CLEANED_TWEET`):**
   - Strip HTML tags (`</?[A-Za-z][^<>]*>`), unescape HTML entities, replace zero-width space (`\u200b`), strip directional/layout control characters (`\u00ad`, `\u061c`, `\u200e-\u200f`, `\u202a-\u202e`, `\u2066-\u2069`, `\ufeff`), and normalize whitespace.
   - **Intentionally preserved:** emojis (`😂`, `😲`, `❤`), punctuation (`!`, `؟`, `..`), negation words, character elongations (`اييييه دااا`), and Arabic dialects (Egyptian, Gulf, Levantine, Maghrebi, MSA). These signals carry strong emotional polarity and match MARBERTv2's pretraining distribution.
5. **Post-cleaning deduplication & fixed encoding (`10,006` rows):**
   - Fixed 8-class mapping (`dataset/label_mapping.json`): `anger=0`, `sadness=1`, `joy=2`, `surprise=3`, `love=4`, `sympathy=5`, `fear=6`, `none=7`.
   - Shared stratified splits: **`train = 8,004` (80%)**, **`validation = 1,001` (10%)**, **`test = 1,001` (10%)** with zero tweet overlap across splits.

---

## 2. Tokenization (MARBERTv2 WordPiece)

Unlike whitespace splitting, `UBC-NLP/MARBERTv2` uses a **WordPiece subword tokenizer** with a **`100,000`-token vocabulary** specifically trained on Arabic tweets and MSA text (much larger than standard BERT's `30,522` vocab to handle Arabic's rich morphology, prefixes/suffixes, dialectal spellings, and emojis).

### Special Tokens

| Token    | Role                                                                                                                   |
| :------- | :--------------------------------------------------------------------------------------------------------------------- |
| `[CLS]`  | Prepended to every tweet (position `0`). Its final hidden state is used as the sentence summary in the Baseline model. |
| `[SEP]`  | Appended to mark the end of the tweet.                                                                                 |
| `[PAD]`  | Added dynamically to shorter tweets inside a batch so all sequences in the batch have the same length.                 |
| `[UNK]`  | Fallback for rare out-of-vocabulary symbols.                                                                           |
| `[MASK]` | Used during MARBERTv2 masked-language-model pretraining (unused during fine-tuning).                                   |

### Real Example from Our Dataset

- **Cleaned tweet:** `حفل افتتاح الاوليمبياد ممتع`
- **WordPiece tokens:** `['[CLS]', 'حفل', 'افتتاح', 'الاوليم', '##بياد', 'ممتع', '[SEP]']`
  - Common words (`حفل`, `افتتاح`, `ممتع`) stay whole tokens.
  - Less frequent / morphologically compound words (`الاوليمبياد`) split cleanly into subwords (`الاوليم` + `##بياد`, where `##` marks continuation of the previous word), preventing `[UNK]` loss on dialectal variants or typos.

### Dataset Token Length Distribution & Dynamic Padding

Measured directly with the `UBC-NLP/MARBERTv2` tokenizer on our splits:

| Split               | Min | Median |  Mean   | 95th %ile | 99th %ile | Max | Tweets > `96` tokens  |
| :------------------ | :-: | :----: | :-----: | :-------: | :-------: | :-: | :-------------------: |
| **Train (`8,004`)** |  3  | `20.0` | `20.41` |  `34.0`   |  `40.0`   | 196 | `5 / 8,004` (`0.06%`) |
| **Test (`1,001`)**  |  3  | `20.0` | `20.39` |  `34.0`   |  `39.0`   | 58  | `0 / 1,001` (`0.00%`) |

- **`MAX_LEN = 96`** preserves **99.94%** of training tweets and **100%** of test tweets without truncation, while avoiding the quadratic $O(L^2)$ self-attention cost of BERT's 512-token limit.
- **Dynamic Padding (`DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)`):** Instead of padding every tweet to `96`, each mini-batch is padded only up to the longest tweet in _that batch_, rounded up to a multiple of `8` for optimal NVIDIA Tensor Core `bf16` throughput.
- **Attention Mask:** Binary vector (`1` for real tokens including `[CLS]`/`[SEP]`, `0` for `[PAD]`). Ensures self-attention and Model 2's Mean/Max pooling completely ignore padding positions.

---

## 3. Text Representations: TF-IDF vs. Static Embeddings vs. MARBERTv2 Contextual Embeddings

Understanding the progression from `Mo/Mo-Notebook.ipynb` (TF-IDF) to the two MARBERTv2 notebooks explains the **+10 to +11 pp Macro F1** jump.

### 3.1 TF-IDF (Used in `Mo/Mo-Notebook.ipynb`)

In `Mo/Mo-Notebook.ipynb`, tweets are vectorized by concatenating:

- **Word TF-IDF:** unigrams & bigrams (`ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`, `max_features=20,000`).
- **Character WB TF-IDF:** character 2–5 grams inside word boundaries (`analyzer="char_wb"`, `ngram_range=(2, 5)`, `min_df=3`, `sublinear_tf=True`, `max_features=40,000`).
- Combined sparse matrix shape: `(8,004, 57,039)`.

Each entry weights term $t$ in tweet $d$ via sublinear Term Frequency × Inverse Document Frequency:

$$
\text{TF-IDF}(t, d) = \left(1 + \log \text{tf}(t, d)\right) \times \log\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1
$$

**Strengths:** Fast on CPU, interpretable (`ComplementNB` top words), and character n-grams capture Arabic prefixes/suffixes (`الـ`, `ـها`, `ـين`).
**Limitations (why it plateaued at `66.68%` Macro F1):**

- **High-dimensional & sparse:** `57,039` orthogonal columns where dialectal synonyms (`مبسوط`, `فرحان`, `سعيد`) share zero similarity unless they share character n-grams.
- **No word order or compositionality:** Cannot distinguish _"مش فرحان"_ ("not happy") from _"فرحان"_ reliably when negation is separated by several words.
- **No world knowledge:** Only knows patterns seen inside the `8,004` training tweets.

### 3.2 Static Embeddings (Word2Vec / FastText — Conceptual Bridge)

Static embeddings map each token to a dense low-dimensional vector (e.g., `300`-dim) where semantically similar words lie close together (`فرحان ≈ مبسوط`). However, each word still has **only one fixed vector regardless of context** — so sarcastic or polysemous Arabic words (e.g., _"والله حلاوة"_ used sarcastically in anger vs. literally in joy) get the exact same representation.

### 3.3 MARBERTv2 Contextual Embeddings (Used in Both New Notebooks)

`UBC-NLP/MARBERTv2` is a **12-layer BERT-base Transformer** pretrained on **~1 billion Arabic tweets** plus large-scale Modern Standard Arabic (MSA) and general Arabic corpora (news, books, Wikipedia, crawl data) with Masked Language Modeling (MLM).

#### Stage A — Input Embedding Layer (`(B, L) -> (B, L, 768)`)

Each token $t_i$ at sequence position $i$ receives the sum of three learned lookup vectors, followed by Layer Normalization and Dropout (`0.1`):

$$
E_i = \text{WordEmbed}(t_i) + \text{PosEmbed}(i) + \text{SegmentEmbed}(s_i) \in \mathbb{R}^{768}
$$

- `WordEmbed`: `100,000 × 768 = 76,800,000` parameters (nearly half the entire model — reflecting Arabic's rich vocabulary).
- `PosEmbed`: `512 × 768 = 393,216` parameters (encodes exact token order).
- `SegmentEmbed`: `2 × 768 = 1,536` parameters (sentence A/B indicator, all `0` for single-tweet classification).

#### Stage B — 12 Transformer Encoder Layers (`(B, L, 768) -> (B, L, 768)`)

Each layer $l \in \{1, \dots, 12\}$ refines every token's vector using **all other tokens in the tweet** via:

1. **Multi-Head Self-Attention (12 heads × 64 dims = 768):**

   $$
   \text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{64}} + M_{\text{pad}}\right)V
   $$

   Every token dynamically attends to negation words, emojis, subject/object relations, and dialectal modifiers anywhere in the tweet.

2. **Residual Connection + LayerNorm (`eps = 1e-12`).**
3. **Position-wise Feed-Forward Network (FFN):** `Linear(768 -> 3072) -> GELU -> Linear(3072 -> 768)`.
4. **Residual Connection + LayerNorm.**

**Result:** Every token produces **13 representations** (the embedding output `h_0` plus 12 contextualized layer outputs `h_1 ... h_12`), where lower layers encode surface lexical/morphological patterns, middle layers encode syntax and dialectal idioms, and upper layers encode high-level emotion and intent.

---

## 4. Detailed Architecture of Both MARBERTv2 Models

### Side-by-Side Architecture Diagram

```mermaid
flowchart TB
    Input["Input Tweet (CLEANED_TWEET)"] --> Tok["WordPiece Tokenizer (vocab=100k, max_len=96)"]
    Tok --> Enc["Shared Backbone: UBC-NLP/MARBERTv2 (12 Transformer Layers, hidden=768)"]

    Enc --> B1
    Enc --> M1

    subgraph model1 ["Model 1: MARBERTv2 Baseline (162,847,496 params)"]
        B1["1. Take Final Layer [CLS] Token ONLY — h_12[:, 0, :]  (B, 768)"]
        B2["2. Pretrained bert.pooler: Linear(768 -> 768) + Tanh  [590,592 params]"]
        B3["3. Single Dropout (p = 0.1)"]
        B4["4. Linear Classifier (768 -> 8)  [6,152 params]"]
        B5["5. Output Logits (B, 8) -> CrossEntropyLoss"]
        B1 --> B2 --> B3 --> B4 --> B5
    end

    subgraph model2 ["Model 2: MARBERTv2 + WeightedPool + MSD (162,266,124 params)"]
        M1["1. Stack ALL Tokens from Last 4 Layers: h_9, h_10, h_11, h_12  (4, B, L, 768)"]
        M2["2. Weighted Layer Pooling: softmax(w) weighted sum  (B, L, 768)  [4 params]"]
        M3a["3a. Masked Mean Pool (B, 768)"]
        M3b["3b. Masked Max Pool (B, 768)"]
        M4["4. Concat [Mean || Max] + LayerNorm(1536)  [3,072 params]"]
        M5["5. Multi-Sample Dropout: 5 branches (p = 0.1, 0.2, 0.3, 0.4, 0.5)"]
        M6["6. Shared Linear (1536 -> 8) on all 5 branches  [12,296 params]"]
        M7["7. Average 5 Logits -> (B, 8) -> CrossEntropyLoss"]
        M1 --> M2
        M2 --> M3a
        M2 --> M3b
        M3a --> M4
        M3b --> M4
        M4 --> M5 --> M6 --> M7
    end
```

### Stage-by-Stage Data Flow Comparison

| Stage                  | Model 1: MARBERTv2 Baseline                                              | Model 2: MARBERTv2 + WeightedPool + MSD                                                         |
| :--------------------- | :----------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------- |
| **Input & Encoder**    | `UBC-NLP/MARBERTv2` (12 layers, `hidden=768`)                            | `UBC-NLP/MARBERTv2` (`add_pooling_layer=False`, 12 layers, `hidden=768`)                        |
| **Layers Used**        | Final layer only (`h_12`)                                                | Last 4 layers (`h_9`, `h_10`, `h_11`, `h_12`) combined via learned softmax weights (`4` params) |
| **Tokens Used**        | `[CLS]` token only -> `(B, 768)`                                         | All non-padding tokens -> Masked Mean `(B, 768)` + Masked Max `(B, 768)`                        |
| **Intermediate Layer** | Pretrained `bert.pooler`: `Linear(768 -> 768) + Tanh` (`590,592` params) | Concat `[Mean \|\| Max]` + `LayerNorm(1536)` (`3,072` params)                                   |
| **Regularization**     | Single `Dropout(0.1)`                                                    | Multi-Sample Dropout: 5 parallel branches `p = [0.1, 0.2, 0.3, 0.4, 0.5]`                       |
| **Classifier Head**    | `Linear(768 -> 8)` (`6,152` params)                                      | Shared `Linear(1536 -> 8)` (`12,296` params) applied to all 5 branches, logits averaged         |
| **Output & Loss**      | Logits `(B, 8)` -> `CrossEntropyLoss`                                    | Averaged Logits `(B, 8)` -> `CrossEntropyLoss`                                                  |
| **Total Parameters**   | **`162,847,496`**                                                        | **`162,266,124`** (`581,372` fewer params)                                                      |

### 4.1 Model 1 — `MARBERTv2 Baseline` (`BertForSequenceClassification`)

- **Total / Trainable Parameters:** `162,847,496` (`~162.85M`).
- **Backbone:** `UBC-NLP/MARBERTv2` (`162,250,752` encoder + embedding params + `590,592` pretrained `bert.pooler` params).
- **Classification Head:** `Dropout(0.1) -> Linear(768 -> 8)` (`6,152` newly initialized params).
- **Design characteristics:** Relies exclusively on the final layer's `[CLS]` representation passed through MARBERTv2's pretrained `tanh` pooler. Simple, strong baseline, and benefits from pretrained `bert.pooler` weights, but discards Layers 1–11 and all non-`[CLS]` token vectors at the head.

### 4.2 Model 2 — `MARBERTv2WeightedPoolMSD` (`BertPreTrainedModel` Subclass)

- **Total / Trainable Parameters:** `162,266,124` (`~162.27M`) — **`581,372` fewer parameters than Baseline** because `BertModel(config, add_pooling_layer=False)` removes the unused `590,592`-param `bert.pooler`, while the custom head adds only `15,372` parameters (`4` layer weights + `3,072` LayerNorm + `12,296` Linear).
- **Component-by-Component Formulation:**
  1. **Weighted Last-4 Layer Pooling:**
     Given hidden states $H^{(9)}, H^{(10)}, H^{(11)}, H^{(12)} \in \mathbb{R}^{B \times L \times 768}$ and learnable logits $w \in \mathbb{R}^4$ (initialized to zeros so initial weights are `[0.25, 0.25, 0.25, 0.25]`):

     $$
     \alpha = \text{softmax}(w), \qquad S = \sum_{k=1}^{4} \alpha_k H^{(8+k)} \in \mathbb{R}^{B \times L \times 768}
     $$

  2. **Attention-Masked Mean + Max Pooling + LayerNorm:**
     Let $m \in \{0, 1\}^{B \times L \times 1}$ be the broadcast `attention_mask`:

     $$
     v_{\text{mean}} = \frac{\sum_{t=1}^{L} m_t S_t}{\max\!\left(\sum_{t=1}^{L} m_t,\; 10^{-9}\right)}, \qquad v_{\text{max}} = \max_{t:\, m_t = 1} S_t
     $$
     - Masking for `v_max` uses `torch.finfo(seq_out.dtype).min` (rather than hardcoded `-1e9`), preventing overflow in both `bf16` and `fp16`.
     - Concatenate and normalize: $z = \text{LayerNorm}([v_{\text{mean}} \mathbin{\|} v_{\text{max}}]) \in \mathbb{R}^{B \times 1536}$.

  3. **Multi-Sample Dropout (MSD):**
     Pass $z$ through 5 dropout modules with rates $p \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$ and a **single shared** linear projection $W \in \mathbb{R}^{8 \times 1536}$:

     $$
     \hat{y} = \frac{1}{5} \sum_{j=1}^{5} \left(W \cdot \text{Dropout}_{p_j}(z) + b\right) \in \mathbb{R}^{B \times 8}
     $$

     During training, this computes 5 slightly different thinned sub-networks per tweet in parallel and averages their logits before `CrossEntropyLoss` — acting like an internal ensemble with negligible compute overhead. During inference (`model.eval()`), dropout is disabled so the 5 branches collapse identically into a single deterministic forward pass.

  4. **HuggingFace `Trainer` Compatibility:**
     Subclasses `BertPreTrainedModel` so `from_pretrained("UBC-NLP/MARBERTv2")`, `safetensors` checkpoint saving, and `load_best_model_at_end=True` work natively. Calls `self.bert(..., output_hidden_states=True)` internally while setting `hidden_states=None` on `SequenceClassifierOutput` by default so `Trainer` evaluation only gathers `(N, 8)` logits instead of all 13 hidden states.

---

## 5. Complete Hyperparameter Reference

All training hyperparameters were held **strictly identical** across both notebooks so any difference in learning curves or metrics isolates the architecture change cleanly.

### 5.1 Backbone Architecture Hyperparameters (Fixed by `UBC-NLP/MARBERTv2`)

| Parameter                      |   Value   | Meaning                                                     |
| :----------------------------- | :-------: | :---------------------------------------------------------- |
| `vocab_size`                   | `100,000` | WordPiece vocabulary size (Arabic dialects + MSA + emojis). |
| `num_hidden_layers`            |   `12`    | Number of Transformer encoder blocks.                       |
| `hidden_size`                  |   `768`   | Dimensionality of token embeddings and hidden states.       |
| `num_attention_heads`          |   `12`    | Parallel attention heads per layer (`64` dims per head).    |
| `intermediate_size`            |  `3,072`  | Inner FFN dimension (`4 × hidden_size`).                    |
| `hidden_act`                   |  `gelu`   | Gaussian Error Linear Unit activation in FFN blocks.        |
| `hidden_dropout_prob`          |   `0.1`   | Dropout inside encoder layers.                              |
| `attention_probs_dropout_prob` |   `0.1`   | Dropout on self-attention weights.                          |
| `max_position_embeddings`      |   `512`   | Maximum supported sequence length of pretrained weights.    |
| `layer_norm_eps`               |  `1e-12`  | Numerical stability constant in BERT LayerNorm layers.      |

### 5.2 Shared Training & Optimization Hyperparameters (Both Models)

| Hyperparameter                    |                  Value                  | Purpose & Design Rationale                                                                                                                                                                                                                        |
| :-------------------------------- | :-------------------------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `SEED` (`seed` & `data_seed`)     |                  `42`                   | Reproducible weight initialization, data shuffling, and dropout masks matching `src/data_splitter.ipynb` and `main.ipynb`.                                                                                                                        |
| `MAX_LEN`                         |                  `96`                   | Covers `99.94%` of training tweets and `100%` of test tweets (p99 is `40` tokens) while keeping attention fast and VRAM low.                                                                                                                      |
| `EPOCHS` (`num_train_epochs`)     |                   `8`                   | Upper ceiling allowing full convergence; actual run terminates earlier via Early Stopping.                                                                                                                                                        |
| `LEARNING_RATE`                   |                 `2e-5`                  | Standard fine-tuning learning rate for 12-layer BERT-base / MARBERTv2 models (large enough to adapt weights cleanly without catastrophic forgetting).                                                                                             |
| `optim`                           |              `adamw_torch`              | Decoupled Weight Decay Adam optimizer (`\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}`), standard for Transformers.                                                                                                                                |
| `WEIGHT_DECAY`                    |                 `0.01`                  | L2 regularization applied decoupled from adaptive gradient scaling to curb overfitting on `8,004` tweets.                                                                                                                                         |
| `lr_scheduler_type`               |                `linear`                 | Linearly warms up from `0` to `2e-5`, then linearly decays to `0` across remaining steps.                                                                                                                                                         |
| `WARMUP_RATIO` -> `warmup_steps`  |          `0.1` -> `200` steps           | `10%` of total `2,008` optimizer steps (`251 steps/epoch × 8 epochs`); stabilizes randomly initialized classification head gradients before modifying pretrained layers. Computed as explicit `warmup_steps` for `transformers` v5 compatibility. |
| `TRAIN_BATCH_SIZE`                |                   `8`                   | Per-GPU micro-batch size; keeps peak VRAM well within laptop GPUs (6–8 GB VRAM, verified on RTX 3070 Laptop GPU).                                                                                                                                 |
| `GRAD_ACCUM_STEPS`                |                   `4`                   | Accumulates gradients over 4 micro-batches -> **effective batch size = `32`** (`251` optimizer updates/epoch), giving stable Macro F1 gradients without OOM.                                                                                      |
| `EVAL_BATCH_SIZE`                 |                  `16`                   | Larger no-grad evaluation batch size (~`1.2s` per full validation epoch).                                                                                                                                                                         |
| `pad_to_multiple_of`              |                   `8`                   | Aligns dynamic batch tensor dimensions to multiples of 8 for Tensor Core efficiency.                                                                                                                                                              |
| `bf16` / `fp16`                   |          `bf16=True` _(CUDA)_           | Automatic `bfloat16` mixed precision on Ampere+ GPUs (same dynamic range as `fp32`, avoids `fp16` gradient underflow/overflow; falls back to `fp16` on older GPUs).                                                                               |
| `eval_strategy` / `save_strategy` |                `"epoch"`                | Evaluates full validation set and checkpoints after every epoch.                                                                                                                                                                                  |
| `metric_for_best_model`           | `"macro_f1"` (`greater_is_better=True`) | Restores the checkpoint maximizing 8-class Validation Macro F1 (`load_best_model_at_end=True`, `save_total_limit=1`).                                                                                                                             |
| `EARLY_STOPPING_PATIENCE`         |                   `2`                   | Stops training after 2 consecutive epochs without a validation Macro F1 improvement, preventing unnecessary overfitting epochs.                                                                                                                   |
| Loss Function                     |          `CrossEntropyLoss()`           | Standard unweighted 8-class negative log-likelihood, kept identical between both notebooks to isolate architecture effects.                                                                                                                       |

### 5.3 Model-Specific Architectural Hyperparameters

| Hyperparameter                               |     Model 1 (Baseline)      |                   Model 2 (WeightedPool + MSD)                    |
| :------------------------------------------- | :-------------------------: | :---------------------------------------------------------------: |
| Pretrained `bert.pooler` (`768->768 + Tanh`) | Enabled (`590,592` params)  |               Disabled (`add_pooling_layer=False`)                |
| `NUM_POOL_LAYERS`                            | `1` (Layer 12 `[CLS]` only) |      `4` (Layers 9, 10, 11, 12 via learned softmax weights)       |
| Token Aggregation                            |  `[CLS]` token (`768`-dim)  | Masked Mean + Masked Max concat (`1,536`-dim) + `LayerNorm(1536)` |
| `MSD_DROPOUT_RATES`                          |    Single `Dropout(0.1)`    |         5 parallel branches: `(0.1, 0.2, 0.3, 0.4, 0.5)`          |
| Classifier Projection                        |     `Linear(768 -> 8)`      |       Shared `Linear(1536 -> 8)` averaged across 5 branches       |
| Total Parameters                             |        `162,847,496`        |              `162,266,124` (`-581,372` vs. Baseline)              |
