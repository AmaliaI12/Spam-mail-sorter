# Clasificarea Email-urilor: Spam vs. Non-Spam

## 1. Preprocesarea Datelor

Am inceput cu curatarea si intelegerea setului de date brut pentru a asigura calitatea antrenarii.

### Citirea si curatarea initiala

Datele au fost incarcate din fisierul `email_spam.xlsx`. Imediat dupa incarcare, am efectuat urmatorii pasi pentru eliminarea zgomotului:

- **Eliminarea coloanelor inutile:** Coloanele `Unnamed: 2`, `3` si `4` au fost sterse deoarece nu contineau informatii relevante.
- **Eliminarea duplicatelor:** Am utilizat `drop_duplicates()` pentru a sterge email-urile identice, prevenind astfel ca modelul sa memoreze exemple repetate care sa distorsioneze rezultatele.
- **Redenumirea coloanelor:** Coloanele au fost redenumite in `label` si `message` pentru claritate in cod.

### Pregatirea Variabilei Tinta

- **Encodare:** Etichetele au fost transformate in valori binare (`ham` -> 0, `spam` -> 1) pentru a fi compatibile cu algoritmii de Machine Learning.
- **Vizualizarea distributiei:** Am generat histograma claselor pentru a verifica echilibrul setului de date. Este crucial sa stim daca o clasa este dominanta.

![Distributia Claselor](./img/DistributieEmail.png)

---

## 2. Procesarea limbajului natural (NLP)

Pentru a transforma textul brut in date numerice, am aplicat tehnici specifice NLP:

1.  **Curatarea Textului:** Functia `clean_text` a uniformizat mesajele prin:
    - Conversia la litere mici (lowercase).
    - Eliminarea punctuatiei si a numerelor.
    - Eliminarea spatiilor multiple.
2.  **Vectorizarea (TF-IDF):** Am utilizat `TfidfVectorizer` pentru a transforma textul in vectori numerici. Aceasta metoda este superioara simplei numarari a cuvintelor deoarece penalizeaza termenii foarte frecventi si irelevanti (precum "and", "the"), evidentiind cuvintele cheie care diferentiaza spam-ul.
3.  **Impartirea Datelor:** Dataset-ul a fost impartit in `80% antrenament` si `20% testare`, folosind stratificarea pentru a mentine proportia spam/ham constanta.

---

## 3. Optimizarea Hiperparametrilor (GridSearchCV)

Pentru a obtine performanta maxima, am aplicat **GridSearchCV** pentru a testa sistematic combinatii de hiperparametri pentru toate cele trei modele utilizate. Scopul a fost maximizarea scorului **F1**.

- **Logistic Regression:** Am cautat combinatia optima pentru:
  - `C` (intensitatea regularizarii).
  - `solver` (algoritmul de optimizare).
  - `max_iter` (numarul maxim de iteratii).
- **Support Vector Classifier (SVC):** Am testat parametrii:
  - `C` (penalizarea erorilor).
  - `kernel` (linear vs. rbf) - kernel-ul linear s-a dovedit foarte eficient pentru text.
  - `gamma` (coeficientul kernel-ului).
- **Multinomial Naive Bayes:** Am optimizat parametrul:
  - `alpha` (parametrul de netezire Laplace/Lidstone) pentru a gestiona cuvintele necunoscute.

---

## 4. Antrenarea si evaluarea modelelor

Dupa identificarea parametrilor optimi, am antrenat modelele finale si le-am evaluat pe setul de testare folosind metricile:

- **Accuracy:** Acuratetea generala.
- **Precision:** Cat de multe dintre mesajele marcate ca spam sunt chiar spam.
- **Recall:** Cat de multe spam-uri reale a reusit modelul sa detecteze (critic pentru filtrare).
- **F1-Score:** Media armonica intre Precision si Recall.

---

## 5. Concluzii si analiza performantei

Analizand matricile de confuzie de mai jos, putem observa capacitatea fiecarui model de a distinge corect intre email-urile legitime si cele spam.

### Matricele de confuzie

Logistic Regression:

![Confusion Matrix Logistic Regression](./img/LogicReg.png)

Support Vector Classifier (SVC) :

![Confusion Matrix SVC](./img/SVC.png)

Multinomial Naive Bayes :

![Confusion Matrix Naive Bayes](./img/NaiveBayes.png)

### Rezultatul Final

Comparand rezultatele vizuale si metricile obtinute, **modelul SVC (Support Vector Classifier) a fost cel mai bine antrenat**, oferind cel mai bun echilibru intre detectarea spam-ului si evitarea alarmelor false (F1-Score maxim). Desi Naive Bayes este foarte rapid, SVC cu kernel linear reuseste adesea sa captureze mai bine nuantele in spatii vectoriale de dimensiuni mari create de TF-IDF.
