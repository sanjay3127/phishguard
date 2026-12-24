# PhishGuard

**Detect. Warn. Protect.** PhishGuard is a Python 3.11+ Streamlit application for
locally analyzing URLs with a trained phishing classifier, managing accounts,
reviewing private scan history, and viewing evaluation and scan analytics.

> **Advisory only:** a model prediction is not a guarantee that a website is
> safe or malicious. Keep browser protections enabled. PhishGuard only parses
> submitted URL text; it never opens URLs or retrieves website content.

## What is included

- Streamlit UI with account registration/login, dashboard, URL scanner, history,
  analytics, and project information.
- SQLite persistence with PBKDF2-SHA256 password hashes, parameterized SQL,
  user-scoped history, and per-account delete/clear operations.
- Shared 12-feature URL extraction for training and prediction.
- Reproducible Random Forest and Decision Tree comparison using a stratified
  holdout and cross-validated sigmoid probability calibration.
- Held-out accuracy, precision, phishing recall, F1, confusion matrices, and
  JSON model evaluation results.
- Focused Pytest tests and GitHub Actions CI.

No datasets or model artifacts are included. A new clone starts in **feature
inspection mode**: URL characteristics can be inspected, but there is no
classifier and the app will not invent or record a Safe/Phishing result. Train a
model on real, licensed data to enable classification.

## Run locally

```bash
git clone https://github.com/sanjay3127/phishguard.git
cd phishguard
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local address printed by Streamlit, register an account, and sign in.
The default SQLite file is `data/phishguard.sqlite3`; override it with the
`PHISHGUARD_DB_PATH` environment variable. The SQLite database and raw dataset
files are ignored by Git.

## Train using PhishStorm and/or PhiUSIIL

Obtain the **PhishStorm** and/or **PhiUSIIL Phishing URL** dataset from its
publisher, review its license, and put the CSV file(s) in `data/`. The project
does not download datasets. The source CSVs must each have a URL column and a
binary label column. Determine label meaning from the dataset documentation;
the defaults are `0 = safe` and `1 = phishing`. Normalize the column names if
the two sources differ. The trainer deliberately ignores precomputed feature
columns and derives the same URL features used at prediction time.

For one CSV:

```bash
python -m src.model_training \
  --dataset data/phiusiil.csv \
  --url-column URL \
  --label-column label
```

To combine compatible CSV files, repeat `--dataset` (both files must use the
same selected column names):

```bash
python -m src.model_training \
  --dataset data/PhishStorm.csv \
  --dataset data/PhiUSIIL.csv \
  --url-column URL \
  --label-column label
```

If labels use other values, specify them, for example
`--safe-label legitimate --phishing-label phishing`. Review the printed report:
the held-out split and calibration scores are based on the provided data, not a
claim about all future URLs. The best model is selected by phishing recall,
then F1, then accuracy. This comparison uses the holdout results for model
selection, so the scores are not an independent final benchmark. Use a separate
external test set for publication-quality performance claims.

Training writes:

- `models/trained_model.joblib` — selected calibrated model and exact ordered
  feature schema.
- `models/model_metrics.json` — actual test split, comparison metrics, and
  confusion matrices used by the analytics page.

Both files are generated only by training; model artifacts are not in the
initial repository. `joblib` artifacts use Python pickle internally: only load
artifacts created by you or from a source you trust.

Run tests with:

```bash
python -m pytest -q
```

## GitHub upload commands

The public repository is already initialized at
`https://github.com/sanjay3127/phishguard`. To publish local changes:

```bash
cd phishguard
git add .
git commit -m "Build PhishGuard phishing URL detection app"
git push origin main
```

Do not add raw datasets, SQLite databases, secrets, or credentials. If deploying
classification, include the generated model and metrics artifacts only after
training on real data and confirming the dataset terms permit publishing the
resulting model.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from
   `sanjay3127/phishguard`, branch `main`, entry point `app.py`.
3. If you want classification, first train with real data, then commit and push
   `models/trained_model.joblib` and `models/model_metrics.json`. The model is
   ignored by default; use `git add -f models/trained_model.joblib` after
   training. Never upload the underlying dataset unless its license allows it.
4. Deploy and open the URL Streamlit assigns to verify the app. No deployed URL
   is claimed by this repository until deployment has actually succeeded.

The app requires no API keys or other sensitive configuration, so a Streamlit
Secrets file is not needed. `PHISHGUARD_DB_PATH` can be set as an environment
variable for a custom SQLite path. **Streamlit Community Cloud's local
filesystem is not durable storage**: a local SQLite database may be lost on
restart/redeploy, and local files are not a production multi-replica database.
Treat this deployment as a demonstration. For durable accounts and history,
replace SQLite storage with an appropriately secured managed database before
production use; do not put production credentials in source control.

## Feature schema

The model's fixed feature order is:

1. URL length
2. Host/domain length
3. Host dot count
4. Host hyphen count
5. Special-character count
6. IP-address host indicator
7. HTTPS indicator
8. Approximate subdomain count
9. Suspicious-keyword count
10. `@` symbol indicator
11. Redirect-pattern count
12. Suspicious top-level-domain indicator

All features are derived from the URL text. No DNS, WHOIS, HTTP requests,
redirect following, or external reputation lookups are performed.

## Provided dataset training status

The uploaded `dataset_full.csv` is a 112-column, precomputed PhiUSIIL-style
numeric feature table rather than a CSV of raw URL strings. It contains 88,647
rows with 58,000 safe and 30,647 phishing labels. Exact duplicate rows were
removed, leaving 87,209 rows for training.

The trainer maps available URL-derived columns into the app's 12 live URL
features. The source table does not contain raw URL text or HTTPS scheme values,
so no HTTPS or suspicious-TLD signal was available from the source for that
mapping. URL keyword and redirect fields use only the corresponding available
proxy columns. These limitations are recorded in the model metadata and mean
that the live URL classifier is not equivalent to training a model on raw URLs.

The held-out 21,803-row test split produced these actual results:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 89.06% | 95.36% | 72.24% | 82.20% |
| Decision Tree | 89.70% | 92.67% | 76.60% | 83.87% |

The Decision Tree was selected because it had the highest phishing recall,
then F1, then accuracy among the compared held-out results. Its confusion
matrix was 13,716 true safe / 462 false phishing / 1,784 false safe / 5,841
true phishing. These metrics describe this dataset and split, not a guarantee
of real-world performance. The calibrated model and metrics artifact are
included for deployment.
