import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Cargar dataset
df = pd.read_csv("EJ1/spam.csv", encoding="latin-1")[['v1', 'v2']]
df.columns = ['label', 'message']

# Convertir etiquetas a binario
df['label'] = df['label'].map({'spam': 1, 'ham': 0})

# Preprocesamiento
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['message'])
y = df['label']

# Dividir datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Entrenar modelos
nb = MultinomialNB()
nb.fit(X_train, y_train)

log_reg = LogisticRegression(max_iter=1000)
log_reg.fit(X_train, y_train)

# Evaluar modelos
y_pred_nb = nb.predict(X_test)
y_pred_log = log_reg.predict(X_test)

print("=== Naïve Bayes ===")
print(classification_report(y_test, y_pred_nb))

print("\n=== Regresión Logística ===")
print(classification_report(y_test, y_pred_log))

import os
print(os.getcwd())
print(os.listdir())