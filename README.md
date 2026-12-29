# AI-Powered Smart IT Support Ticket Management System
Classifies IT tickets into Network, Hardware, Software, Account, Database or Server.

## Run it (Windows, beginner steps)
1. Install **Python 3.12** from python.org (tick "Add Python to PATH") and **VS Code**.
2. Right-click the ZIP, choose **Extract All**.
3. VS Code: **File > Open Folder**, pick the folder that contains `app.py`. Then **Terminal > New Terminal**.
4. Type these one at a time:

       python -m venv .venv
       .venv\Scripts\python -m pip install -r requirements.txt

5. Notebook: `.venv\Scripts\python -m notebook`, open `notebooks/model_training.ipynb`, choose **Run > Run All Cells**. Press Ctrl+C in the terminal when done.
6. App: `.venv\Scripts\python -m streamlit run app.py`, then open http://localhost:8501.

macOS/Linux: use `python3` and `.venv/bin/python`.

## Test with new tickets
Type a ticket, click **Predict Category**, then check the Analytics and History tabs. Try:
- Office Wi-Fi is refusing my connection (Network)
- My laptop screen is cracked (Hardware)
- The application crashes after installing the update (Software)
- I forgot the password for my login (Account)
- SQL query on the database is timing out (Database)
- The web server is showing a 504 error (Server)

## ML and rule-based features
| Feature | Type |
|---|---|
| Category, confidence | ML (TF-IDF + classifier) |
| Similar tickets | TF-IDF cosine similarity (not a trained classifier) |
| Priority | Rules: keywords in `utils.py`, else Medium |
| Team assignment | Rules: category to team lookup |

Priority checks Critical (e.g. outage, production, hacked), then High (e.g. urgent, unable, error), then Low (e.g. request, how do I).

## Approach and results
Clean text, remove duplicates, stratified 80/20 split (random_state=42), TF-IDF fitted on training data only, compare Naive Bayes and Logistic Regression.

| Model | Accuracy | Macro P | Macro R | Macro F1 | 5-fold CV F1 |
|---|---|---|---|---|---|
| Naive Bayes | 0.824 | 0.836 | 0.826 | 0.822 | 0.773 |
| Logistic Regression | 0.843 | 0.851 | 0.845 | 0.844 | 0.770 |

**Logistic Regression** was selected for the higher test Macro F1. The lead is small (about one test ticket) and Naive Bayes is marginally higher in cross-validation, so neither is clearly better. Confusion matrices are in the notebook.

## Limitations
- Data is small, fictional and hand-written. A first version with 156 tickets scored about 0.46 Macro F1, so more tickets were added. Real-world accuracy is unknown.
- Keyword priority ignores context and negation.
- The model always picks one of the six categories, even for unrelated text.
- "Unable to connect to office Wi-Fi" is in the dataset, so it is not an unseen test.

## Upload to GitHub (submission checklist)
Create an empty repository on github.com, choose **uploading an existing file**, and drag in the extracted files except `.venv` and `history.db`.
