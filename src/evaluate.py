import joblib
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import os
import sys

# Προσθήκη path για το preprocessing
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_split_data, preprocess_data

def plot_confusion_matrix(cm, title):
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
                xticklabels=['No Return', 'Return'], 
                yticklabels=['No Return', 'Return'])
    plt.title(f'Confusion Matrix: {title}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

def evaluate_all():
    # Φόρτωση δεδομένων
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data('data/dataset.csv')
    _, _, X_test_s, _ = preprocess_data(X_train, X_val, X_test)

    print("\n" + "="*40)
    print(" ΤΕΛΙΚΗ ΑΞΙΟΛΟΓΗΣΗ CLASSIFICATION REPORT ")
    print("="*40)

    # Αποτελέσματα Random Forest - Classical Model
    if os.path.exists('models/classical_model.pkl'):
        rf_model = joblib.load('models/classical_model.pkl')
        rf_preds = rf_model.predict(X_test_s)
        rf_probs = rf_model.predict_proba(X_test_s)[:, 1] # Για το ROC-AUC
        
        print("\n[RANDOM FOREST RESULTS]")
        print(classification_report(y_test, rf_preds))
        print(f"ROC-AUC Score: {roc_auc_score(y_test, rf_probs):.4f}")
        
        plot_confusion_matrix(confusion_matrix(y_test, rf_preds), "Random Forest")

    # Αποτελέσματα Νευρωνικού Δικτύου - Neural Network
    if os.path.exists('models/neural_model.pth'):
        from train_neural import SimpleNN
        input_size = X_test_s.shape[1]
        nn_model = SimpleNN(input_size)
        nn_model.load_state_dict(torch.load('models/neural_model.pth'))
        nn_model.eval()

        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test_s)
            nn_probs = torch.sigmoid(nn_model(X_test_tensor)).numpy().flatten()
            nn_preds = (nn_probs > 0.5).astype(int)

        print("\n[NEURAL NETWORK RESULTS]")
        print(classification_report(y_test, nn_preds))
        print(f"ROC-AUC Score: {roc_auc_score(y_test, nn_probs):.4f}")
        
        plot_confusion_matrix(confusion_matrix(y_test, nn_preds), "Neural Network")

if __name__ == "__main__":
    evaluate_all()