import joblib
import os
import sys
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# Βοηθάμε την Python να βρει το preprocessing
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_split_data, preprocess_data

def tune_random_forest():
    print("Έναρξη του Hyperparameter Tuning (Grid Search)")
    
    # Φόρτωση δεδομένων
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data('data/dataset.csv')
    X_train_s, X_val_s, _, _ = preprocess_data(X_train, X_val, X_test)
    
    # Ορισμός των κατάλληλων παραμέτρων 
    # Για διαφορετικό αριθμό δέντρων και σε διαφορετικά βάθη
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20],
        'min_samples_split': [2, 5],
        'class_weight': ['balanced'] 
    }
    
    rf = RandomForestClassifier(random_state=42)
    
    # Grid Search: Δοκιμή όλων των συνδυασμών
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, 
                               cv=3, n_jobs=-1, verbose=2, scoring='f1')
    
    grid_search.fit(X_train_s, y_train)
    
    print("\n" + "="*30)
    print("Καλύτερες Παράμετροι:", grid_search.best_params_)
    print(f"Καλύτερο F1 Score: {grid_search.best_score_:.4f}")
    print("="*30)
    
    # Αποθήκευση του βελτιωμένου μοντέλου
    best_model = grid_search.best_estimator_
    joblib.dump(best_model, 'models/tuned_rf_model.pkl')
    print("\nΤο βελτιωμένο μοντέλο αποθηκεύτηκε στο 'models/tuned_rf_model.pkl'")

if __name__ == "__main__":
    tune_random_forest()