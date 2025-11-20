import pandas as pd
import matplotlib.pyplot as plt
import string
import re
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    confusion_matrix,
)

# Citim datele din fisierul excel
df = pd.read_excel('email_spam.xlsx')

# Eliminam coloanele inutile
df = df.drop(columns=["Unnamed: 2"])
df = df.drop(columns=["Unnamed: 3"])
df = df.drop(columns=["Unnamed: 4"])

# Eliminam duplicatele
df = df.drop_duplicates();

# Redenumim coloanele pentru claritate 
df.columns = ['label', 'message']

# Encodare  ham = 0, spam = 1
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Vizualizam distributia variabilei tinta
plt.figure(figsize=(6, 4))
df['label'].value_counts().plot(kind='bar')
plt.title('Distributia emailurilor')
plt.xlabel('Clasa')
plt.ylabel('Nr emailuri')
plt.xticks(ticks=[0, 1], labels=['Ham (0)', 'Spam (1)'], rotation=0)
plt.savefig('./img/DistributieEmail.png')
plt.show()

# Cutaram textul, transformand toate literele in lowercase si eliminand punctuatia 
def clean_text(text):
    text = text.lower()
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_message'] = df['message'].apply(clean_text)

# Vectorizam textul
vect = df['clean_message']
tfidf_vectorizer = TfidfVectorizer()
X_tfidf = tfidf_vectorizer.fit_transform(vect)

# Separam variabila tinta
X = X_tfidf
y = df["label"]

# Impartim setul de date in antrenament si test
X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )


# Regresie logica

# Spatiul hiperparametrilor pentru regresia logica
param_grid_logreg = {
    'C': [0.1, 1, 10], # Parametru de regularizare
    'solver': ['liblinear', 'saga'], # Algoritmi de optimizare
    'max_iter': [300] # nr max de iteratii
}

grid_search_logreg = GridSearchCV(
    LogisticRegression(random_state=42), 
    param_grid_logreg, 
    cv=5, #  5 fold-uri
    scoring='f1',
    n_jobs=-1,
    verbose=1
)
grid_search_logreg.fit(X_train, y_train)

# Extragem cel mai bun model
best_logreg = grid_search_logreg.best_estimator_
print("\nHiperparametri logic regression:", grid_search_logreg.best_params_)

logReg = LogisticRegression(C=10, max_iter=300, solver='liblinear')
logReg.fit(X_train, y_train)

y_predL = logReg.predict(X_test)
accL = accuracy_score(y_test, y_predL)
recL = recall_score(y_test, y_predL, zero_division=0)
precL = precision_score(y_test, y_predL, zero_division=0)
f1L = f1_score(y_test, y_predL, zero_division=0)

print("Logic regression: ")
print(f"Accuracy: {accL:.4f}")
print(f"Recall: {recL:.4f}")
print(f"Precision: {precL:.4f}")
print(f"F1-score: {f1L:.4f}")

# Matricea de confuzie pentru regresia logica
cmL = confusion_matrix(y_test, y_predL)
plt.figure(figsize=(5, 4))
sns.heatmap(cmL, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - Logic Regression')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('./img/LogicReg.png')
plt.show()

# SVC:

# Spatiul hiperparametrilor pentru SVC
param_grid_svc = {
    'C': [0.1, 1, 10], 
    'kernel': ['linear', 'rbf'], # Tipul de kernel
    'gamma': ['scale', 'auto'] # Coeficientul kernelului
}

grid_search_svc = GridSearchCV(
    SVC(random_state=42), 
    param_grid_svc, 
    cv=5, 
    scoring='f1', 
    n_jobs=-1,
    verbose=1
)
grid_search_svc.fit(X_train, y_train)

# Extragem cel mai bun model
best_svc = grid_search_svc.best_estimator_
print("Hiperparametri SVC:", grid_search_svc.best_params_)

svcReg = SVC(C=10, gamma='scale', kernel='linear', probability=True)
svcReg.fit(X_train,y_train)

y_predS = svcReg.predict(X_test)
accS = accuracy_score(y_test, y_predS)
recS = recall_score(y_test, y_predS, zero_division=0)
precS = precision_score(y_test, y_predS, zero_division=0)
f1S = f1_score(y_test, y_predS, zero_division=0)

print("SVC: ")
print(f"Accuracy: {accS:.4f}")
print(f"Recall: {recS:.4f}")
print(f"Precision: {precS:.4f}")
print(f"F1-score: {f1S:.4f}")

# Matricea de confuzie
cmS = confusion_matrix(y_test, y_predS)
plt.figure(figsize=(5, 4))
sns.heatmap(cmS, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - SVC')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('./img/SVC.png')
plt.show()


# Naive Bayes
# Spatiul hiperparametrilor pentru Naive Bayes
param_grid_nb = {
    'alpha': [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
}

grid_search_nb = GridSearchCV(
    MultinomialNB(), 
    param_grid_nb, 
    cv=5, 
    scoring='f1', 
    n_jobs=-1,
    verbose=1
)
grid_search_nb.fit(X_train, y_train)

# Extragem cel mai bun model Naive Bayes
best_nb = grid_search_nb.best_estimator_
print("\nHiperparametri Naive Bayes:", grid_search_nb.best_params_)

y_predNB = best_nb.predict(X_test)

accNB = accuracy_score(y_test, y_predNB)
recNB = recall_score(y_test, y_predNB, zero_division=0)
precNB = precision_score(y_test, y_predNB, zero_division=0)
f1NB = f1_score(y_test, y_predNB, zero_division=0)

print("Multinomial Naive Bayes: ")
print(f"Accuracy: {accNB:.4f}")
print(f"Recall: {recNB:.4f}")
print(f"Precision: {precNB:.4f}")
print(f"F1-score: {f1NB:.4f}")

# Matricea de confuzie
cmNB = confusion_matrix(y_test, y_predNB)
plt.figure(figsize=(5, 4))
sns.heatmap(cmNB, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - Naive Bayes')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('./img/NaiveBayes.png')
plt.show()