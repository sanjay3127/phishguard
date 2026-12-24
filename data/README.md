# Training datasets

Place licensed CSV copies of the **PhishStorm** and/or **PhiUSIIL Phishing URL**
datasets in this directory for local training. The application does not download,
open, or execute dataset URLs, and no dataset is included in this repository.

The trainer uses raw URL strings and binary labels, then extracts the exact same
12 lexical features used at scan time. It does not use a dataset's precomputed
feature columns. Normalize both files to the same URL and label column names if
you want to combine them. Verify each dataset's label meaning first: defaults
are `0 = safe` and `1 = phishing`; use the command-line label options when a
source uses different values.

Review the dataset license and citation requirements before using or publishing
its trained model. Keep the original data files local; they are ignored by Git.
