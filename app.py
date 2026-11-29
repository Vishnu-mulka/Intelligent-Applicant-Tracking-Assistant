"""
AI RESUME SCREENER – SINGLE FILE VERSION
Flask + NLP + ML (TF-IDF + Logistic Regression)
Just run: python app.py
"""
import os
import re
from flask import Flask, request, render_template_string
import pdfplumber
import docx
import pandas as pd
import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------------------- SKILLS DB ----------------------------
SKILLS_DB = [
    "python", "java", "c++", "sql", "mongodb", "postgresql",
    "tensorflow", "pytorch", "scikit-learn", "pandas", "numpy",
    "flask", "django", "aws", "azure", "react", "rest api",
    "machine learning", "nlp", "computer vision", "keras"
]

# ------------------------- RESUME PARSER ----------------------------
def extract_text_from_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text

def extract_text_from_docx(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_text(file_stream, filename):
    ext = filename.lower().split(".")[-1]
    save_path = "uploaded." + ext
    with open(save_path, "wb") as f:
        f.write(file_stream.read())
    if ext == "pdf":
        return extract_text_from_pdf(save_path)
    if ext == "docx":
        return extract_text_from_docx(save_path)
    return ""

def extract_years(text):
    m = re.findall(r"(\d+)\s*(years|year|yrs)", text.lower())
    if m:
        return max([int(x[0]) for x in m])
    return 0

def extract_skills(text):
    t = text.lower()
    return [s for s in SKILLS_DB if s in t]

def parse_resume(text):
    skills = extract_skills(text)
    return {
        "raw_text": text,
        "skills": skills,
        "num_skills": len(skills),
        "years_experience": extract_years(text),
        "word_count": len(text.split())
    }

# ----------------------------- TRAIN MODEL ---------------------------
def train_if_not_exists():
    if not os.path.exists("resume_model.joblib"):
        # Sample dataset (can expand later)
        data = {
            "resume_text": [
                "Python developer with 5 years experience in Flask, Pandas and SQL",
                "Data scientist with ML and TensorFlow experience",
                "Java backend engineer with 6 years experience",
                "Fresher with basic Python and SQL knowledge"
            ],
            "label": [1, 0, 1, 0]
        }
        df = pd.DataFrame(data)
        parsed = df["resume_text"].apply(parse_resume)
        parsed_df = pd.json_normalize(parsed)
        df = pd.concat([df, parsed_df], axis=1)
        vectorizer = TfidfVectorizer(max_features=2000)
        X_text = vectorizer.fit_transform(df["raw_text"])
        numeric = df[["num_skills", "years_experience", "word_count"]].values
        X_final = hstack([X_text, csr_matrix(numeric)])
        y = df["label"]
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_final, y)
        joblib.dump({"vectorizer": vectorizer, "classifier": clf}, "resume_model.joblib")

train_if_not_exists()
model_data = joblib.load("resume_model.joblib")
VECTORIZER = model_data["vectorizer"]
CLASSIFIER = model_data["classifier"]

# ------------------------ PREDICTION FUNCTION ------------------------
def predict_score(parsed):
    text_vec = VECTORIZER.transform([parsed["raw_text"]])
    num = np.array([[
        parsed["num_skills"],
        parsed["years_experience"],
        parsed["word_count"]
    ]])
    X = hstack([text_vec, csr_matrix(num)])
    prob = CLASSIFIER.predict_proba(X)[0][1]
    return {
        "score": float(prob),
        "label": int(prob >= 0.5)
    }

# --------------------------- FLASK APP ------------------------------
app = Flask(__name__)

INDEX_HTML = """
<!DOCTYPE html>
<html>
<head>
<title>AI Resume Screener</title>
<style>
body { font-family: Arial; background: #f5f5f5; }
.container { width: 600px; margin: 40px auto; background: #fff;
  padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
button { padding: 10px 15px; margin-top: 10px; cursor: pointer; }
</style>
</head>
<body>
<div class="container">
<h2>AI Resume Screener</h2>
<form action="/screen" method="POST" enctype="multipart/form-data">
<label>Upload Resume (PDF or DOCX):</label><br>
<input type="file" name="resume" required><br><br>
<button type="submit">Analyze</button>
</form>
</div>
</body>
</html>
"""

RESULT_HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Result</title>
<style>
body { font-family: Arial; background: #f5f5f5; }
.container { width: 700px; margin: 40px auto; background: #fff;
  padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
pre { background: #eee; padding: 10px; border-radius: 5px; }
</style>
</head>
<body>
<div class="container">
<h2>Screening Result</h2>
<p><b>Score:</b> {{score}}</p>
<p><b>Label (1 = Selected):</b> {{label}}</p>
<p><b>Skills Found:</b> {{skills}}</p>
<p><b>Years of Experience:</b> {{years}}</p>
<p><b>Word Count:</b> {{words}}</p>
<h3>Extracted Resume Text:</h3>
<pre>{{text}}</pre>
<a href="/">Back</a>
</div>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(INDEX_HTML)

@app.route("/screen", methods=["POST"])
def screen():
    file = request.files["resume"]
    parsed_text = extract_text(file.stream, file.filename)
    parsed = parse_resume(parsed_text)
    result = predict_score(parsed)
    parsed.update(result)
    return render_template_string(
        RESULT_HTML,
        score=parsed["score"],
        label=parsed["label"],
        skills=parsed["skills"],
        years=parsed["years_experience"],
        words=parsed["word_count"],
        text=parsed["raw_text"]
    )

if __name__ == "__main__":
    app.run(debug=True)
