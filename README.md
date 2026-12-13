# Data Mining Project

**Team:** Adham, Hamza, Abdo, Belal, Baraa, Jana, Seif, Tamer

Three tasks, one notebook each. Every notebook follows the letters of the task sheet (A–G), and
the code is written the way the labs taught it: same steps, same names (`dataset`, `X`, `y`,
`sc`, `classifier`, `regressor`, …).

| Notebook | Task | Dataset | Best result |
|---|---|---|---|
| `1_classification_spam.ipynb` | Is this e-mail spam? | SpamAssassin, 3,301 e-mails | Naive Bayes — F1 0.80, accuracy 0.93 |
| `2_regression_energy.ipynb` | How much energy will the appliances use? | UCI Appliances Energy, 19,735 readings | Random Forest — R² 0.57, RMSE 66 Wh |
| `3_association_market_basket.ipynb` | Which products are bought together? | UCI Online Retail, 541,909 invoice lines | 166 rules, strongest lift ≈ 18 |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook                   # open a notebook and press "Run All"
```

The datasets are already in `data/`. `python get_data.py` downloads them again if needed.
If you installed the libraries before, run `pip install -r requirements.txt` again: notebook 3
now uses `apyori`, the library from the lab.

That is the whole repo: 3 notebooks, `get_data.py`, the `data/` folder and this file.

---

## Explained simply (start here if you are lost)

### The three tasks in one sentence each

* **Classification** = sorting things into boxes. Here the boxes are *spam* and *ham* (normal mail).
* **Regression** = guessing a number. Here the number is the energy used, in Wh.
* **Association rules** = finding things that go together. Here: products in the same shopping basket.

### What every notebook does, in order

| Step | What it means in plain words |
|---|---|
| **A. Dataset** | Load the file and look at it. |
| **B. Preprocessing** | Clean the mess so the model does not learn garbage. |
| **C. Split** | Hide 20% of the data. The model learns from the other 80%, then we test it on the hidden part. Like studying from the book and then sitting an exam with new questions. |
| **Train** | Let a few models learn, compare them, keep the best. |
| **F. Metrics** | Give the model a grade. |
| **E. Predicted vs actual** | Put the model's answers next to the true answers and look at the difference. |
| **D. New values** | Give the model something it has never seen, that we made up ourselves. |
| **G. Visualizations** | The charts. |

### Where the labs are in the notebooks

| Lab | What it taught | Where we use it |
|---|---|---|
| Lab 2 & 3 — Preprocessing | `read_csv`, `iloc`, `SimpleImputer`, `OneHotEncoder` + `ColumnTransformer`, `LabelEncoder`, `train_test_split`, feature scaling | Steps A, B, C of every notebook. Imputer, OneHotEncoder and StandardScaler are in notebook 2; LabelEncoder and normalization are in notebook 1. |
| Lab 4 — Imbalanced dataset | Count the classes, over-sampling, SMOTE, F1 instead of accuracy | Notebook 1: A (count), B9, F |
| Lab 5 — Regression | `LinearRegression`, `fit`, `predict`, actual vs prediction | Notebook 2: Train, E, D |
| Lab 6 — Classification | `KNeighborsClassifier`, `GaussianNB`, confusion matrix + heatmap, predicting a new result | Notebook 1: Train, E, D |
| Association rules | `apyori`, the list of lists, `min_support` / `min_confidence` / `min_lift`, table sorted by lift | Notebook 3: B7, Train, F |

Not in the labs, but the task sheet asks for them: removing duplicates, outliers (IQR rule),
feature selection, precision / recall / F1 / ROC-AUC, RMSE and R². TF-IDF is also extra,
because the labs never had a free-text column like an e-mail. Decision Tree and Random Forest
(notebook 2) are only named in the lab slides; they are used the same way (`fit`, `predict`).

### The preprocessing words

* **Duplicates** — the same row twice. Delete the copy.
* **Missing values** — empty cells. Delete the row, or fill it with the mean of the column
  (`SimpleImputer`, notebook 2 — our data had no empty cells, so it changed nothing).
* **Outliers** — values far away from the rest. We find them with the **IQR rule** (anything
  much bigger than the "normal middle half" of the data). We do not always delete them: if they
  are real (a washing machine really uses a lot of energy), we keep them.
* **Encoding** — models only understand numbers, so text becomes numbers.
  `ham`/`spam` → 0/1 (`LabelEncoder`). `Monday` → a column `day_Monday` that is 1 or 0
  (`OneHotEncoder`). E-mail text → **TF-IDF** (one column per word; the number is big when the
  word is important in that e-mail). Baskets → a **list of lists** of product names, which is
  what Apriori reads.
* **Scaling** — putting columns on the same range, so a column in thousands does not drown a
  column below 10. Two kinds from the lab: **normalization** squeezes values into 0–1
  (`MinMaxScaler`, notebook 1); **standardization** makes the mean 0 and the standard deviation 1
  (`StandardScaler`, notebook 2). Always `fit_transform` on the training set and only
  `transform` on the test set.
* **Feature selection** — throwing away columns that do not help (5,004 word columns → the best 1,000).
* **Imbalance** — only 15% of the e-mails are spam, so a lazy model could say "ham" every time
  and still be 85% right. **SMOTE** creates extra fake spam examples for training so both classes are equal.

### The models

* **K-NN** — look at the 5 most similar training e-mails; the majority wins.
* **Naive Bayes** — for every feature, how likely is this value in spam and in ham? Combine them
  and pick the more probable class. "Naive" = it pretends the features are independent.
* **Linear Regression** — the best straight line: `y = A + B1·x1 + B2·x2 + …`.
* **Decision Tree** — a chain of yes/no questions ("is the hour after 17?").
* **Random Forest** — 200 decision trees; the prediction is the average of their answers.
* **Apriori** — counts which products appear together often enough, then makes rules from them.

### The metrics

**Classification**

* **Accuracy** — how many answers were right, out of all.
* **Precision** — when the model says "spam", how often is it really spam?
* **Recall** — out of all the real spam, how much did we catch?
* **F1** — precision and recall squeezed into one number.
* **Confusion matrix** — a 2×2 table of right and wrong answers. Ours: 36 normal e-mails wrongly
  called spam, 8 spam e-mails missed, out of 623.
* **ROC-AUC** — 1.0 is perfect, 0.5 is flipping a coin. Ours is 0.93.

**Regression**

* **MAE** — the average mistake. Ours: about 31 Wh.
* **MSE / RMSE** — like MAE but big mistakes count much more. RMSE is in Wh. Ours: 66 Wh.
* **R²** — 1 is perfect, 0 is "no better than always guessing the average". Ours: 0.57.

**Association rules** (rule: *green teacup → roses teacup*)

* **Support** — how many baskets have both. Is the rule common?
* **Confidence** — of the baskets with the green teacup, 76% also have the roses teacup. Is the rule reliable?
* **Lift** — that is about 14 times more than by chance. Lift above 1 = a real connection; like
  in the lab we only keep rules with a lift of at least 3.

### What we found

1. **Spam:** K-NN and Naive Bayes both get about 93% of the test e-mails right, with almost the
   same F1 (0.80). Naive Bayes is slightly ahead: it catches 92% of the spam, but it also calls
   36 normal e-mails spam. It labelled the 4 e-mails we wrote ourselves correctly.
2. **Energy:** Linear Regression is bad (R² 0.18) because energy does not follow a straight line.
   Random Forest is much better (R² 0.57). It is good on normal usage and too low on the big peaks.
3. **Baskets:** customers buy sets — different designs of the same teacup, lunch box or lunch bag.
   The rules give almost the same confidence on baskets they were not built from (average difference 0.03).

### Things the doctor may ask

* **Why not judge the spam model by accuracy?** Because of the imbalance (see above). We use F1.
* **Why split before TF-IDF, scaling and SMOTE?** So the model never sees the test data, not even
  indirectly. SMOTE on the test set would mean testing on fake e-mails.
* **Why `fit_transform` on the training set but only `transform` on the test set?** The scaler
  must learn its numbers (min/max or mean/std) from the training data only. The test set plays
  the role of new data.
* **Why normalization in notebook 1 and standardization in notebook 2?** The word columns are
  already between 0 and 1 and the chi-square test needs values that are not negative, so the
  number columns go to 0–1 too. The sensor readings have no natural range, so they are standardized.
* **Why is the precision only 0.71?** Naive Bayes assumes the features are independent of each
  other. Words in an e-mail are not, so the model becomes too sure of itself and calls some
  normal e-mails spam. K-NN has the opposite balance: fewer false alarms, more spam missed.
* **Why keep the energy outliers?** They are real peaks (cooking, washing), not errors.
* **Why drop `rv1` and `rv2`?** They are random numbers the dataset authors added on purpose.
* **Is the energy model a real forecast?** No, and the notebook says so. Readings are 10 minutes
  apart, so a random split is easy. Trained on the first 80% of the dates and tested on the last
  20%, R² drops to −4.6 (worse than guessing the average). This is at the end of notebook 2.
* **How do you "split" when there is nothing to predict (baskets)?** Find the rules on 80% of the
  baskets, then check that they still hold on the other 20%.
* **What do the three Apriori numbers mean?** `min_support = 0.02`: the products are together in
  at least 2% of the baskets. `min_confidence = 0.3`: the rule is right at least 30% of the time.
  `min_lift = 3`: at least 3 times more often than by chance.
* **Why remove cancellations and postage?** A cancelled order is not a purchase, and "POSTAGE" is
  on a huge number of invoices, so it would show up in every rule.

---

## Who does what

The notebooks are not equally hard, so the teams are not equally big.

| Notebook | Difficulty | Team |
|---|---|---|
| 1 — Spam | Hardest: most code and the most ideas to explain (TF-IDF, SMOTE, two models, five metrics) | Hamza, Abdo, Adham |
| 3 — Baskets | Easy: little code, three people | Belal, Baraa, Jana |
| 2 — Energy | Easiest: a standard regression, two people | Tamer, Seif |

Inside each team the notebook is cut in the order it runs, so everyone owns one continuous block.

| Member | Notebook | Owns | Letters |
|---|---|---|---|
| **Hamza** | 1 — Spam | Dataset, duplicates, new features, outliers, text cleaning, label encoding | A, B1–B5 |
| **Abdo** | 1 — Spam | Split, TF-IDF, scaling, feature selection, SMOTE, "Train the models" | C, B6–B9 |
| **Adham** | 1 — Spam | Metrics, confusion matrix, ROC, new e-mails, spam-word chart, conclusion | F, E, D, G |
| **Belal** | 3 — Baskets | Dataset, all the cleaning, the list of transactions, first chart | A, B1–B7 |
| **Baraa** | 3 — Baskets | Split, "Training the Apriori model", metrics, train-vs-test check | C, F, E |
| **Jana** | 3 — Baskets | Recommendations for a new basket, the rule charts, conclusion | D, G |
| **Tamer** | 2 — Energy | Dataset, first charts, missing values, date features, outliers, feature selection, encoding, split, scaling, "Train the models" | A, B1–B6, C |
| **Seif** | 2 — Energy | Metrics, predicted vs actual, new values, feature importance, conclusion, "One honest limit" | F, E, D, G |

`get_data.py`, this README and the GitHub repo: Adham.

What to study for the individual questions, from the "Explained simply" section above:

* **Hamza, Belal, Tamer** (data) — "The preprocessing words", and why each cleaning step was needed in your notebook.
* **Abdo, Baraa** (split and models) — step C in the steps table, "The models" and "The metrics".
* **Adham, Jana, Seif** (results) — "The metrics", "What we found", and the charts in your part.
* **Everyone** — "Where the labs are in the notebooks" and "Things the doctor may ask".
