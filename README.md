# FUTURE_ML_02: Support Ticket Classification using NLP

**Future Interns - Machine Learning Internship | Task 2**

An NLP system that reads a customer support ticket, classifies it into the right category and assigns a priority level (High / Medium / Low), so support teams can respond faster.

## Problem Statement

Support teams receive thousands of tickets every day. Sorting them by hand is slow and error-prone. This project automatically classifies each ticket and tags its priority, so urgent issues reach the right team first.

## Dataset

- **Source:** [Consumer Complaint Dataset (Kaggle)](https://www.kaggle.com/datasets/namigabbasov/consumer-complaint-dataset)
- **Size:** 2,023,066 rows, 11 columns
- **Text column:** `narrative` (the customer's complaint, treated as the support ticket)
- **Target column:** `product_5` (ticket category: Bank Accounts and Services, Credit Card Services, Credit Reporting, Debt Collection, Loans)
- The raw file is too large for GitHub, so it is not included. Download it from the Kaggle link above.

## Approach

1. **Data selection:** kept rows with a narrative, removed duplicates.
2. **Class balancing:** sampled a maximum of 10,000 tickets per category.
3. **Text cleaning and tokenization:** lowercasing, removal of masked tokens (`XXXX`), amounts, URLs, numbers and punctuation, stopword removal, lemmatization (NLTK).
4. **Feature extraction:** TF-IDF with unigrams and bigrams (30,000 features).
5. **Category classification:** Logistic Regression, Linear SVM and Multinomial Naive Bayes, with an 80/20 stratified train/test split.
6. **Priority tagging:** the dataset has no priority column, so keyword rules assign High, Medium or Low priority.
   - **High:** fraud, stolen, unauthorized, identity theft, scam, hacked, lawsuit, attorney, threat, foreclosure
   - **Medium:** incorrect, error, dispute, denied, refuse, fee, charged, late, harass, not received, wrong
   - **Low:** everything else
7. **Evaluation:** accuracy, macro-F1, classification report and confusion matrix.

## Results

| Model               | Accuracy | Macro F1 |
| Logistic Regression | 0.8444   | 0.8441   |
| Linear SVM          | 0.8386   | 0.8384   |
| Naive Bayes         | 0.8179   | 0.8167   |

**Best model:** Logistic Regression (accuracy: 0.8444, macro-F1: 0.8441)

![Model comparison](model_comparison.png)
![Confusion matrix](confusion_matrix.png)

## Priority Analysis

The table shows the share of tickets (%) at each priority level within every category.

| Category | High | Medium | Low |
|---|---|---|---|
| Bank Accounts and Services | 39.9 | 35.3 | 24.8 |
| Credit Card Services | 31.6 | 47.4 | 21.0 |
| Credit Reporting | 32.8 | 44.4 | 22.8 |
| Debt Collection | 32.3 | 34.8 | 32.9 |
| Loans | 25.5 | 47.2 | 27.3 |

![Priority by category](priority_by_category.png)

## Key Findings

- Logistic Regression performed best (accuracy 84.44%, macro-F1 0.8441), followed closely by Linear SVM (macro-F1 0.8384). Naive Bayes was the lowest (macro-F1 0.8167).
- Categories such as XXXX were predicted most accurately.
- Categories such as XXXX and XXXX were confused most often, likely because their complaint language overlaps.
- Bank Accounts and Services has the highest share of High priority tickets (39.9%), and Loans has the lowest (25.5%).
- Credit Card Services and Loans have the largest share of Medium priority tickets (about 47%).
- Debt Collection is the most evenly spread, with the highest share of Low priority tickets (32.9%).

## Example Usage

```python
triage("Someone stole my identity and opened a loan in my name")
# {'category': '...', 'priority': 'High'}
```

## Tech Stack

Python, pandas, NLTK, scikit-learn, matplotlib, seaborn, joblib, Jupyter Notebook

## Repository Structure

```
FUTURE_ML_02/
├── FI ML 02.ipynb
├──confusion_matrix.png
├── model_comparison.png
├── priority_by_category.png
├── README.md
```

## Limitations and Future Improvements

- Priority is keyword-based and approximate because the dataset has no priority labels. The High share is fairly large because complaint narratives often contain words such as "fraud" or "attorney". With labelled priority data, a model could predict priority instead.
- Try transformer models (BERT / DistilBERT) for higher accuracy.
- Deploy as a simple web app (Streamlit).

## Author

**Uma**, BSc Data Science, Manonmaniam Sundaranar University
GitHub: [umaselvi26](https://github.com/umaselvi26)
