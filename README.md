# Multilingual Customer Feedback Insights

An end-to-end, beginner-friendly review analytics application for English, Telugu and Hindi, with CSV/XLSX ingestion, Unicode-safe cleaning, language identification, optional translation, sentiment and topic predictions, complaint clustering, evidence-based reporting, evaluation and a Streamlit UI.

## Problem and workflow

Customer teams need to understand recurring complaints without losing the source words. This project loads reviews → retains original text, records dropped duplicates/empty rows and flags invalid dates → detects language → attempts translation → predicts sentiment and topics → clusters negative reviews → produces a dated report from the retained records. Test labels are never passed into prediction functions. The UI and report display translations and status separately, and show actual comments with their IDs and detected language.

The default runs without API keys, model downloads or an internet connection after dependencies are installed: script heuristics/LangDetect, keyword sentiment/topics and character TF-IDF/DBSCAN. Rules do **not** perform general translation: non-English reviews remain unchanged with `unavailable` status. They can recognize a limited multilingual vocabulary. Optional Hugging Face translation, multilingual sentiment, zero-shot topic and sentence-transformer models can be enabled; they may be large, slow on CPU, or fail to download. Their availability was not verified in the included test run. Translation failure preserves original text and records an error. Transformer failures in classifiers and embedding fallback to rules/TF-IDF. Model predictions are not trained on the included data.

The optional OpenAI-compatible LLM integration selects from three prewritten improvement actions using only aggregate topic counts; it does **not** write the report or invent statistics or evidence. This deliberately constrained design rejects malformed/out-of-vocabulary responses and falls back to deterministic actions. Report counts and quotations are always assembled directly from records. Treat action selection as advice, not a validated causal conclusion.

## Stack and files

Python 3.11+, Pandas, NumPy, LangDetect, scikit-learn, Streamlit, Plotly, Matplotlib, pytest, and optional Transformers / Sentence Transformers. DBSCAN uses cosine distances; similar-review lookup uses cosine similarity. The default character TF-IDF clusters surface-form similarity, **not robust cross-language semantics**.

```text
app.py                         Streamlit UI
src/data_loader.py             CSV/XLSX validation
src/preprocessing.py           cleaning, duplicate and invalid-date logs
src/language_detection.py      language identification
src/translation.py             optional translation and status
src/sentiment_analysis.py      sentiment inference
src/topic_classification.py    topic inference
src/embeddings.py              embeddings with fallback
src/clustering.py              DBSCAN, similarity and silhouette
src/pipeline.py                per-review orchestration
src/report_generator.py        verified evidence and reports
src/evaluation.py              separate test evaluation and CLI
utils/                         environment config and logging
data/sample_reviews.csv        223 synthetic records including deliberately bad rows
data/labelled_test_data.csv    36 separately authored, hand-labelled synthetic examples
reports/sample_week.md         generated example
outputs/                       actual evaluation and pytest output
 tests/                        unit tests
```

**Data provenance:** Both files are synthetic, not actual customer data. The author explicitly assigned each test example's labels; these are not independent professional annotator labels. The 36 evaluation sentences have separate wording from the example templates, but both are synthetic and developed alongside simple rules; there is no representative held-out real-world test, no training/validation experiment and no claim of generalization. Some vocabulary overlaps by design. The evaluation is an implementation check, not an unbiased benchmark. Repeated sample templates are intentionally used to exercise grouping and do not represent diverse customers.

## Install and run (Windows PowerShell)

Install Python 3.11 or later, unzip the archive, open PowerShell in the extracted project folder, then:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m streamlit run app.py
```

If activation is blocked for the current session only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Then visit the URL displayed by Streamlit, usually http://localhost:8501. To use a different Python version, replace `py -3.11` with the appropriate installed launcher version.

Optional local model backend (potentially multiple gigabytes of dependencies/models and substantial CPU/RAM; downloads need internet):

```powershell
python -m pip install transformers torch sentence-transformers sentencepiece sacremoses
```

Edit `.env` and set `MODEL_BACKEND=transformers` and `ALLOW_MODEL_DOWNLOAD=1` for first use; set it back to `0` for cached-only use. The configured translation checkpoints cover Hindi, Telugu and Tamil, but a checkpoint may be inaccessible or incompatible; status will say `failed` if so. Sentence embedding and sentiment are multilingual; the configured zero-shot topic model is English-oriented and should only be trusted after task-specific validation. Optional model inference has not been validated here, and requires individual model licenses/restrictions to be reviewed before deployment. `SENTIMENT_THRESHOLD`, `TOPIC_THRESHOLD`, and `CLUSTER_THRESHOLD` control confidence or cosine similarity. Rule confidence scores are heuristic, **not calibrated probabilities**. For transformer zero-shot topics the threshold applies to each independent label. The basic rules mark ties/low confidence neutral and track `sentiment_uncertain`.

## Input and dashboard

Under **Upload Reviews**, upload `.csv` (UTF-8) or `.xlsx`. Only `original_review` is required; recommended columns: `review_id`, `customer_id`, `review_date` (ISO `YYYY-MM-DD`). Missing IDs are generated; rows with duplicate IDs are removed to keep references unambiguous. Dates are interpreted in UTC; invalid dates remain in analysis but are excluded from date-filtered reports. Empty and duplicate comments are removed globally after whitespace normalization and case folding, even if different customers submitted them. You can inspect/download removed rows in the upload screen; invalid-date records are displayed separately. Original comments are not modified in the cleaned output. Upload and processing occur in memory; do not upload sensitive production data without authorization.

Use sidebar filters for date, language, sentiment and topic. The date filter excludes invalid dates. **Feedback Analysis** exposes original text, translation status, errors, confidence and multi-topic flags. **Complaint Clustering** shows group sizes, IDs, descriptions and records; `-1` is an outlier or not clustered. Similarity lookup searches negative reviews. The dashboard is per-session and does not persist uploads.

For a report, select **Weekly Reports**, choose an inclusive start/end date (e.g. any Monday through Sunday), and click **Generate report**; download Markdown. The report applies the sidebar filters *and* its own date range, and displays supporting original records. Cluster IDs are assigned over the processed dataset before report filtering; counts shown in the report are within the selected period. Review comments may contain personal information; redact or restrict access before distribution. Report statistics are computed from retained predicted records, not raw rows or ground truth.

## Optional LLM selection

Edit `.env` to set `LLM_URL` to an OpenAI-compatible `/v1/chat/completions` endpoint (e.g. a local service), set `LLM_MODEL`, and optionally set `LLM_API_KEY` and `LLM_TIMEOUT`. Only negative-topic aggregate counts are sent; no review text is sent. On missing config, timeout, network/API error, invalid JSON or unrecognized keys, report generation falls back to predefined actions. The endpoint is user-configured; ensure it is trusted and appropriate for your data.

## Evaluation, outputs and tests

```powershell
python -m pytest -q
python -m src.evaluation
python -m src.evaluation --input data/labelled_test_data.csv --output outputs
```

The CLI saves `evaluation.json`, `evaluation_predictions.csv`, and `incorrect_predictions.csv`. For each task it reports number tested and correct, accuracy, macro precision/recall/F1 and confusion matrix (rows actual, columns predicted); missing labels are excluded per task. The UI displays these and incorrect examples. Clustering silhouette uses only clustered complaints and is omitted when mathematically inapplicable; use the displayed examples for manual inspection. Since there are no ground-truth cluster labels, silhouette is not an accuracy metric. `outputs/pytest_results.txt` and `outputs/evaluation_console.txt` are actual runs in the build environment and can be regenerated.

The included baseline run on the **36 synthetic test examples** obtained language 36/36, sentiment 28/36, and topic 31/36. The apparent 100% language result is only on these simple scripted examples; it is not evidence of perfect detection or real-world performance. Results may differ across dependency/model versions. See `outputs/evaluation.json` for complete values. `reports/sample_week.md` is a generated, synthetic-data example.

## Important limitations and operating boundaries

- Negation, sarcasm, implicit sentiment, domain jargon, typos, very short texts, mixed scripts, transliteration and emoji-only reviews are difficult. Hindi script heuristics may mistake other Devanagari languages for Hindi. Unsupported languages may be detected but not translated.
- Rule-based topic scores are keyword proportions and may miss implicit topics. Ties use fixed label ordering; multiple detected topics are surfaced separately. Unknown is used when no signal or confidence below threshold. Uncertain sentiment is neutral and explicitly flagged.
- Default TF-IDF is lexical, not semantic or reliably multilingual; DBSCAN threshold needs tuning. A cluster can contain unrelated comments; outliers stay unclustered. Pairwise distance storage is quadratic; clustering is skipped above 3,000 predicted negative reviews to prevent memory exhaustion. Ingestion/inference is not streaming and large uploads still need adequate memory.
- LLM-generated prose is intentionally not supported; the LLM selects a bounded list of suggestions only. PDF export is not implemented; Markdown is supported.
- No authentication, deployment hardening, encryption, PII redaction, monitoring, asynchronous processing, or production storage is included. Validate licenses, privacy, models and infrastructure before production. Never use the illustrative metrics as a deployment acceptance test.
- Future improvements: independently annotated representative multilingual holdout, calibrated confidence, human annotation and review workflow, validated lightweight translation models, batching/streaming, secure access controls, PII redaction and human-reviewed narrative generation with claim-level verification.
