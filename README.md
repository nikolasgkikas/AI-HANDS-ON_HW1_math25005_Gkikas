**1. Problem Description**

*Η παρούσα εργασία υλοποιεί ένα μοντέλο ταξινόμησης (Classification Model) για την πρόβλεψη επιστροφών σε ένα ηλεκτρονικό κατάστημα.*

Domain: Ηλεκτρονικό Εμπόριο (E-commerce).

Problem Type: Πρόκειται για πρόβλημα Classification (Ταξινόμησης), καθώς θέλουμε να προβλέψουμε μια κατηγορική τιμή (0 ή 1).

Target Variable: Η μεταβλητή Return (αν το προϊόν θα επιστραφεί ή όχι).

Utility: Είναι χρήσιμο για μια επιχείρηση ώστε να προβλέπει το κόστος επιστροφών και να διαχειρίζεται καλύτερα το απόθεμά της.


**2. Dataset Description**

Source: Το dataset δημιουργήθηκε με μέθοδο προσομοίωσης (Synthetic Generation) μέσω της βιβλιοθήκης NumPy.

Size: Περιλαμβάνει 10000 γραμμές και 9 στήλες (8 χαρακτηριστικά και 1 μεταβλητή target).

Features: Το αρχικό dataset αποτελείται από τις εξής 9 στήλες: customer_age, product_category, price, quantity, discount_pct, region, is_member, days_since_last_purchase και το target returned (μετά το Feature Engineering και το Encoding, το μοντέλο εκπαιδεύεται σε έναν μεγαλύτερο χώρο χαρακτηριστικών - πάνω από 10 features).

Class Distribution: Το target variable είναι imbalanced, με περίπου το 20% των περιπτώσεων να αφορά επιστροφές.


**3. Preprocessing Approach**

Encoding: Χρησιμοποιήθηκε One-Hot Encoding (Dummy Variables) για τις κατηγορικές μεταβλητές (product_category, region).

Outliers: Εφαρμόστηκε η μέθοδος Winsorize (clip) με βάση το Interquartile Range (IQR) στη στήλη price για τον περιορισμό των ακραίων τιμών.

Scaling: Εφαρμόστηκε StandardScaler στα αριθμητικά δεδομένα.

Data Integrity: Όλα τα στατιστικά για το scaling προέκυψαν αποκλειστικά από το training set για να αποφευχθεί το Data Leakage.


**4. Feature Engineering**

Δημιουργήθηκαν 2 νέα χαρακτηριστικά (features) για να βοηθήσουν τα μοντέλα να κατανοήσουν καταλληλότερα τη συμπεριφορά των πελατών:

*revenue: Το συνολικό έσοδο από την αγορά, υπολογισμένο ως price * quantity * (1 - discount_pct / 100).*

*engagement_score: Ένας δείκτης που δείχνει πόσο πρόσφατα αγόρασε ο πελάτης, υπολογισμένος ως 1 / (days_since_last_purchase + 1).*


**5. PCA Insights**

Scree Plot: Αποκαλύπτει ότι τα 3 πρώτα principal components εξηγούν το μεγαλύτερο μέρος της διακύμανσης.

Dominant Features: Τα χαρακτηριστικά που σχετίζονται με το κόστος και τις τιμές (price, revenue) κυριαρχούν στα πρώτα components.

2D Projection: Η προβολή δείχνει ότι οι δύο κλάσεις (Return/No Return) είναι αρκετά αλληλοκαλυπτόμενες στον χώρο των χαρακτηριστικών, γεγονός που εξηγεί τη δυσκολία της πρόβλεψης.

Έγινε σύγκριση δύο προσεγγίσεων: ένας αλγόριθμος Random Forest και ένα Τεχνητό Νευρωνικό Δίκτυο (PyTorch).


**6. Model Comparison**

Το κλασικό μοντέλο (Random Forest) πέτυχε υψηλότερο συνολικό Accuracy (περίπου 81%), αλλά απέτυχε στον εντοπισμό της μειοψηφικής κλάσης (έχει πολύ χαμηλό Recall 0.05 στις επιστροφές).

Το Νευρωνικό Δίκτυο (Neural Network), αν και με χαμηλότερο Accuracy (περίπου 46%), πέτυχε δραματικά υψηλότερο Recall (0.48) για την κλάση των επιστροφών. Το χαμηλότερο Accuracy του Νευρωνικού θεωρούμε πως είναι λογικό, διότι το μοντέλο χρησιμοποιεί class weights στη Loss Function  (BCEWithLogitsLoss). Θυσιάζεται, δηλαδή, η συνολική ευστοχία για να βρει όσους πελάτες όντως κάνουν επιστροφές.

Συνεπώς, εάν ο στόχος της επιχείρησης είναι η αυστηρή πρόβλεψη των επιστροφών με κάθε κόστος, το Νευρωνικό Δίκτυο συμπεριφέρεται πρακτικά καλύτερα. Και τα δύο μοντέλα έχουν ROC-AUC γύρω στο 0.45, γεγονός που υποδηλώνει την απουσία ισχυρού σήματος στα συνθετικά δεδομένα της εργασίας.


**7. Best Model Designation**

Το best_model.pkl (ή tuned_rf_model.pkl) είναι το Random Forest μετά από Hyperparameter Tuning.

Justification: Αν και το Νευρωνικό Δίκτυο έχει καλύτερο Recall, το Random Forest επιλέχθηκε ως "best_model" για την παραγωγική του σταθερότητα και τις βελτιωμένες παραμέτρους (max_depth: 10, n_estimators: 50, min_samples_split: 5, class_weight: 'balanced') που βρέθηκαν μέσω Grid Search


**8. Installation & Execution**

Bash
# Clone the repo
git clone [your_link]
# Install dependencies
pip install -r requirements.txt
# Run pipeline
python src/preprocessing.py
python src/train_classical.py
python src/train_neural.py
python src/evaluate.py

**Δομή Αρχείων**

*data/dataset.csv: Το σύνολο δεδομένων.*

*models/: Αποθηκευμένα μοντέλα (.pkl, .pth) και ο scaler.*

*src/preprocessing.py: Pipeline καθαρισμού και κανονικοποίησης.*

*src/train_classical.py & src/train_neural.py: Εκπαίδευση μοντέλων.*

*src/hyperparameter_tuning.py: Βελτιστοποίηση παραμέτρων (Grid Search).*

*src/evaluate.py: Τελική αξιολόγηση και παραγωγή μετρικών.*

*src/app.py: Web API (FastAPI) για real-time προβλέψεις.*

**Ανάλυση Tasks**

*Task 1: Προεπεξεργασία (Preprocessing)*
Έγινε χρήση One-Hot Encoding για τη μετατροπή των κατηγορικών δεδομένων (product_category, region) και StandardScaler για την κανονικοποίηση των χαρακτηριστικών (features). Τα δεδομένα χωρίστηκαν σε Training/Validation/Test sets (80%/10%/10%) όπως υποδεικνύεται στην εκφώνηση.

*Tasks 2, 3 & 6: Εκπαίδευση & Βελτιστοποίηση*
Εκπαιδεύτηκε ένα Random Forest και ένα Neural Network. Μέσω του Task 6 (Hyperparameter Tuning), εφαρμόστηκε Grid Search στο Random Forest, όπου διαπιστώθηκε ότι οι βέλτιστες παράμετροι είναι n_estimators=50, max_depth=10, min_samples_split=5 και class_weight='balanced'.

*Task 4: Αξιολόγηση (Classification Report & Confusion Matrix)*
Σύμφωνα με την εκφώνηση, η αξιολόγηση έγινε με βάση τις εξής μετρικές:

Accuracy: Συνολική ευστοχία.

Precision & Recall: Ικανότητα εντοπισμού των επιστροφών.

F1-score: Ισορροπία μεταξύ precision και recall.

ROC-AUC: Ικανότητα διαχωρισμού των κλάσεων.

Confusion Matrix: Οπτικοποίηση των True Positives, True Negatives, False Positives και False Negatives.

*Task 5: Υλοποίηση API*
Αναπτύχθηκε API με το framework FastAPI. Το API φορτώνει τα εκπαιδευμένα μοντέλα από το φάκελο models/ και παρέχει ένα endpoint (/predict) που δέχεται δεδομένα σε μορφή JSON και επιστρέφει την πρόβλεψη.

**Οδηγίες Εκτέλεσης**

*Εγκατάσταση*: pip install -r requirements.txt

*Αξιολόγηση*: python src/evaluate.py (Παράγει τα reports και τα γραφήματα των Confusion Matrices).

*Λειτουργία API*: python -m uvicorn src.app:app --reload (Πρόσβαση στο UI μέσω http://127.0.0.1:8000/docs).