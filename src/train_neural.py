import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import sys

import torch
import numpy as np
import random

# Οριστικοποίηση της τυχαιότητας για σταθερά αποτελέσματα (για διακιότερη σύγκριση)
seed = 42
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed)
# Για την εύρεση του preprocessing.py
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_split_data, preprocess_data

# Ορισμός της δομής του Νευρωνικού Δικτύου
class SimpleNN(nn.Module):
    def __init__(self, input_size):
        super(SimpleNN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
            # Δεν απαιτείται Sigmoid εδώ, γιατί το αναλαμβάνει η Loss Function παρακάτω.
        )
        
    def forward(self, x):
        return self.net(x)

def train_neural():
    print("Έναρξη Εκπαίδευσης του Νευρωνικού Δικτύου.")
    
    # Φόρτωση και Καθαρισμός δεδομένων
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data('data/dataset.csv')
    X_train_s, X_val_s, X_test_s, _ = preprocess_data(X_train, X_val, X_test)
    
    # Μετατροπή σε PyTorch Tensors
    X_train_t = torch.FloatTensor(X_train_s)
    y_train_t = torch.FloatTensor(y_train.values).view(-1, 1)
    
    X_val_t = torch.FloatTensor(X_val_s)
    y_val_t = torch.FloatTensor(y_val.values).view(-1, 1)
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    
    # Υπολογισμός του "Βάρους" για να λύσουμε το Class Imbalance
    num_negatives = (y_train == 0).sum()
    num_positives = (y_train == 1).sum()
    pos_weight = torch.FloatTensor([num_negatives / num_positives])
    
    model = SimpleNN(X_train_s.shape[1])
    # Χρήση της BCEWithLogitsLoss για πιο συντηρητική ανάλυση 
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) 
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Loop Εκπαίδευσης
    epochs = 10
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(train_loader):.4f}")
        
    # Αξιολόγηση στο Validation Set
    model.eval()
    with torch.no_grad():
        val_outputs = model(X_val_t)
        # Μετατροπή των raw outputs σε πιθανότητες 
        probs = torch.sigmoid(val_outputs)
        preds = (probs > 0.5).float()
        correct = (preds == y_val_t).float().sum()
        acc = correct / y_val_t.shape[0]
        print(f"\nΣυνολική Ακρίβεια (Accuracy) στο Validation Set: {acc:.2%}")
        
    # Αποθήκευση
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/neural_model.pth')
    print("\n Το νευρωνικό μοντέλο αποθηκεύτηκε επιτυχώς στο 'models/neural_model.pth'")

if __name__ == "__main__":
    train_neural()