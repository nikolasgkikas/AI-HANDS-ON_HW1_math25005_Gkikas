import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

def load_and_split_data(filepath):
    """Φόρτωση Δεδομένων και Διαχωρισμός σε 80% Train, 10% Validation, 10% Test όπως υποδεικνύεται"""
    df = pd.read_csv(filepath)
    
    # Χωρισμός στηλών από το "returned" (στόχος) [cite: 27]
    X = df.drop(columns=['returned'])
    y = df['returned']
    
    # Λαμβάνεται 10% για το Test set [cite: 50]
    # Γίνεται χρήση stratify για να υπάρχει η ίδια αναλογία επιστροφών [cite: 51]
    X_train_temp, X_test, y_train_temp, y_test = train_test_split(
        X, y, test_size=0.10, random_state=42, stratify=y
    )
    
    # Από το 90% που έμεινε, λαμβάνεται περίπου το 1/9=11.11% για Validation (10% συνολικά) [cite: 50]
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_temp, y_train_temp, test_size=0.1111, random_state=42, stratify=y_train_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def preprocess_data(X_train, X_val, X_test):
    """Μορφοποιεί και κανονικοποιεί τα δεδομένα"""
    # Δημιουργία αντιγράφων
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    # 1. Αντιμετώπιση ακραίων τιμών (Outliers) με τη μέθοδο IQR στην τιμή (price) [cite: 67, 70]
    # Υπολογισμός ορίων μόνο πάνω στο Train set [cite: 68]
    Q1 = X_train['price'].quantile(0.25)
    Q3 = X_train['price'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Χρήση "Winsorize" για τις ακραίες τιμές και στα 3 σετ δεδομένων [cite: 75, 78]
    for df in [X_train, X_val, X_test]:
        df['price'] = df['price'].clip(lower=lower_bound, upper=upper_bound)

    # Feature Engineering: Δημιουργία 2 νέων στηλών [cite: 89, 94, 95]
    for df in [X_train, X_val, X_test]:
        # Πραγματικό Έσοδο (Revenue) [cite: 94]
        df['revenue'] = df['price'] * df['quantity'] * (1 - df['discount_pct'] / 100)
        # Σκορ αφοσίωσης πελάτη (Engagement Score) [cite: 95]
        df['engagement_score'] = 1 / (df['days_since_last_purchase'] + 1)

    # Μετατροπή κειμένων σε αριθμούς (One-Hot Encoding) [cite: 80, 82, 86]
    categorical_cols = ['product_category', 'region']
    X_train = pd.get_dummies(X_train, columns=categorical_cols, drop_first=True)
    X_val = pd.get_dummies(X_val, columns=categorical_cols, drop_first=True)
    X_test = pd.get_dummies(X_test, columns=categorical_cols, drop_first=True)

    # Feature Scaling (Κανονικοποίηση) ώστε όλοι οι αριθμοί να είναι σε παρόμοια κλίμακα [cite: 98, 105, 110]
    scaler = StandardScaler()
    
    # Εκπαίδευση scaler μόνο στο Train set [cite: 100, 110]
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Εφαρμογή της ίδιας κλίμακας σε Validation και Test [cite: 100, 110]
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Αποθήκευση scaler στον φάκελο models [cite: 101, 111]
    os.makedirs('models', exist_ok=True)
    joblib.dump(scaler, 'models/scaler.pkl')

    # Επιστροφή των καθαρών δεδομένων και τα ονομάτων των στηλών
    return X_train_scaled, X_val_scaled, X_test_scaled, X_train.columns