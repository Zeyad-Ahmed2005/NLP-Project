Arabic Emotion Classification

Classify each Arabic tweet into one of eight emotions using PyTorch and
Hugging Face Transformers. The original dataset has about 10,065 tweets.
The loader uses dataset/original.csv (UTF-8 with ID, TWEET, LABEL) and
downloads it from Emotional-Tone on GitHub only if the file is missing.
The labels in ID order from 0 to 7 are anger, sadness, joy, surprise, love,
sympathy, fear and none. The last label is a valid class.

Setup
Use Python 3.11 in a fresh environment with an NVIDIA GPU and a driver
compatible with CUDA 12.6. Run these commands in that environment.

python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install transformers==4.55.4 accelerate==1.10.1 safetensors==0.6.2 pandas==2.2.3 scikit-learn==1.6.1 matplotlib==3.10.1 emoji==2.14.1 ipykernel==6.29.5

Emoji compatibility
The analyzer and preprocessor require emoji==2.14.1 for emoji detection
and Arabic descriptions. arabert==1.0.1 requires emoji==1.4.2, so keep
that package in a separate environment. After changing emoji versions,
restart the VS Code Jupyter kernel before running the notebooks again.

Run
Open NLPP as the workspace in VS Code with the Python and Jupyter extensions.
Open main.ipynb, select the environment as the kernel and click Run All.
The first run needs internet access for the tokenizer and model. Allow
disk space for a full checkpoint after each epoch.

Use PREPARE_DATA = True on the first run and after input or cleaning changes.
main.ipynb runs these notebooks in src/ before the selected experiment.
For data preparation alone, run them in this order and stop after step 4.

1. data_loader.ipynb loads the original tweets.
2. data_analyzer.ipynb explores the raw data.
3. data_preprocessor.ipynb keeps the six V2 switches and adds NFC,
   leading colon cleanup after emoticon conversion, Tatweel removal and
   Arabic diacritic removal. Private-use symbols are counted and preserved
   unless REMOVE_UNKNOWN_PRIVATE_SYMBOLS is enabled. TWEET stays unchanged.
   The notebook removes conflicting groups before keeping the first copy
   of each remaining text. It saves cleaned.csv and the removed cleaned
   rows in conflicting_tweets.csv and duplicate_tweets.csv.
   Unicode counts refer to raw tweets. Modified tweets are counted after
   empty text removal and before resolving cleaned text duplicates.
4. data_splitter.ipynb groups connected tweets at cosine similarity 0.95
   or higher, including indirect links. Edit group_threshold to adjust it.
   SciPy (installed with scikit-learn) finds sparse connected components.
   StratifiedGroupKFold shuffles with seed 42. Eight folds form training,
   one validation and one testing, so percentages can vary around 80/10/10.
   group_assignments.csv records each cleaned text, group and subset.
   The notebook checks coverage, all eight labels, exact text overlap and
   group overlap before saving. See data_quality_report.csv for counts.

All data files are under the project-root dataset/ directory. File hashes
and settings in the report identify valid train.csv, validation.csv,
test.csv, group_assignments.csv and label_mapping.json files. A preparation
run backs up replaced files under backups/ in a timestamped folder before
replacement. Unchanged partitions are reused. PREPARE_DATA = False skips
cleaning and only accepts verified splits. Keep the report and diagnostic
files alongside the splits. Older runs need one preparation run with True.

Review near_duplicates.csv and cross_split_near_duplicates.csv manually.
Sparse character TF-IDF (char_wb, 3 to 5 characters) flags pairs with
cosine similarity of at least 0.90. With default settings, cross-split
candidates have scores from 0.90 inclusive to 0.95 exclusive. Similarity
never removes tweets, changes labels or provides E1 features. Zero text
and group overlap does not rule out semantic leakage.

Experiment
experiments/E1.ipynb fine-tunes UBC-NLP/MARBERTv2 on up to 96 tokens.
Learned scores give each non-padding token a weight. The weighted sum
passes through dropout (0.2) and a linear layer with eight outputs.
E1 uses BF16 when supported and FP32 otherwise. Validation Macro F1
selects the best checkpoint. Only then does E1 evaluate the test set.

results/E1/ holds checkpoints/, best_model/, metrics.csv, predictions.csv,
classification_report.csv, training_history.csv, confusion_matrix.png and
training_curves.png. Reload instructions are at the end of E1.ipynb.
Running E1 again can replace its previous outputs.

For a new experiment, add an independent notebook in experiments/, read
the same prepared files and save under results/ using its own name.
Set EXPERIMENT in main.ipynb to the notebook name without the extension
and set PREPARE_DATA = False.
