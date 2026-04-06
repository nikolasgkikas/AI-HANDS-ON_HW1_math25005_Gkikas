import joblib
import os
import sys
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_split_data, preprocess_data

def train_classical():
    print("Έναρξη Εκπαίδευσης του Διορθωμένου Κλασικού Μοντέλου")
    
    # Φόρτωση δεδομένων
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data('data/dataset.csv')
    
    # Καθαρισμός δεδομένων
    X_train_s, X_val_s, X_test_s, feature_names = preprocess_data(X_train, X_val, X_test)
    
    # Δημιουργία του μοντέλου με τη διόρθωση (class_weight='balanced')
    model = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced', random_state=42)
    
    # Εκπαίδευση
    model.fit(X_train_s, y_train)
    
    # Αξιολόγηση
    val_preds = model.predict(X_val_s)
    acc = accuracy_score(y_val, val_preds)
    
    print(f"\n Συνολική Ακρίβεια (Accuracy) στο Validation Set: {acc:.2%}")
    print("\n Αναλυτικό Report (Γραμμή 1):")
    print(classification_report(y_val, val_preds))
    
    # 6. Αποθήκευση
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/classical_model.pkl')
    print("\n Το μοντέλο αποθηκεύτηκε επιτυχώς.")

if __name__ == "__main__":
    train_classical()