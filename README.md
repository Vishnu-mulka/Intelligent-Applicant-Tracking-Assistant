# Intelligent Applicant Tracking Assistant

B.Tech final-year project (JNTUH, 2025). A Flask web app that screens resumes using TF-IDF features and a Logistic Regression model. Upload a PDF or DOCX resume and get a score, extracted skills, estimated years of experience, word count and a selected / not-selected label.

## Features 
- Upload PDF and DOCX resumes through a Flask interface
- Extract resume text with PDFPlumber and python-docx
- Extract skills from a predefined skills database
- Estimate years of experience and count words
- Convert resume text to TF-IDF features
- Predict a score using Logistic Regression
- Save/load the model with Joblib

## Technology stack
Python, Flask, PDFPlumber, python-docx, Pandas, NumPy, SciPy, scikit-learn, Joblib.

## Run locally
```bash
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

The model file `resume_model.joblib` is generated automatically the first time the app runs.

## Important
This is a reconstruction of the implementation printed in the report, not recovery of the missing original project folder. The sample training dataset in the report contains only four examples, so scores are demonstrations and are not reliable hiring decisions.

The report's design text mentions BERT embeddings, cosine similarity, database storage and a dashboard. These are not included in the single-file implementation shown in Appendix B, so this repository does not claim they are implemented.

Do not commit real candidate resumes or personal information to a public repository.
