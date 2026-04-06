import pandas as pd
import numpy as np
import os

# Σταθερό seed
np.random.seed(42)

n_rows = 10000 

data = {
    "customer_age": np.random.randint(18, 75, n_rows),
    "product_category": np.random.choice(["Electronics", "Clothing", "Books"], n_rows),
    "price": np.random.lognormal(mean=3.5, sigma=0.8, size=n_rows).round(2),
    "quantity": np.random.poisson(lam=2, size=n_rows) + 1,
    "discount_pct": np.random.choice([0, 5, 10, 15, 20], n_rows),
    "region": np.random.choice(["North", "South", "East", "West"], n_rows),
    "is_member": np.random.choice([0, 1], n_rows),
    "days_since_last_purchase": np.random.exponential(scale=30, size=n_rows).astype(int)
}

df = pd.DataFrame(data)
# Επιστροφή προϊόντος (1=Ναι, 0=Όχι)
df["returned"] = np.random.choice([0, 1], size=n_rows, p=[0.85, 0.15])

# Δημιουργία του αρχείου μέσα στον φάκελο data
df.to_csv("data/dataset.csv", index=False)

print("Το αρχείο dataset.csv δημιουργήθηκε μέσα στον φάκελο data.")