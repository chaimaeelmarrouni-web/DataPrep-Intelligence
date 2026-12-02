"""Generate Dataset_Fraude_Bancaire_complete.csv benchmark dataset."""
import os
import pandas as pd
import numpy as np

def generate_fraud_dataset(n_samples=500, random_seed=42):
    np.random.seed(random_seed)
    
    # 1. Identifiers
    transaction_ids = [f"TXN_{100000 + i}" for i in range(n_samples)]
    client_ids = [f"CLI_{np.random.randint(1000, 1200):04d}" for _ in range(n_samples)]
    
    # 2. Dates & Times (March - April 2024)
    start_date = pd.Timestamp("2024-03-01")
    random_days = np.random.randint(0, 60, size=n_samples)
    dates = [(start_date + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in random_days]
    hours = [f"{np.random.randint(0, 24):02d}:{np.random.randint(0, 60):02d}:{np.random.randint(0, 60):02d}" for _ in range(n_samples)]
    
    # 3. Categoricals
    devises = np.random.choice(["EUR", "USD", "GBP"], size=n_samples, p=[0.85, 0.10, 0.05])
    types_trans = np.random.choice(["PAIEMENT_CARTE", "VIREMENT", "RETRAIT_DAB", "PRELEVEMENT"], size=n_samples, p=[0.55, 0.25, 0.12, 0.08])
    lieux = np.random.choice(["Paris", "Lyon", "Marseille", "Bordeaux", "Lille", "En ligne", "Londres", "New York"], size=n_samples, p=[0.25, 0.15, 0.10, 0.10, 0.05, 0.25, 0.05, 0.05])
    canaux = np.random.choice(["WEB", "MOBILE", "TERMINAL_MAGASIN", "DAB"], size=n_samples, p=[0.40, 0.35, 0.15, 0.10])
    moyens = np.random.choice(["CB_VISA", "CB_MASTERCARD", "VIREMENT_SEPA", "SANS_CONTACT"], size=n_samples, p=[0.45, 0.35, 0.12, 0.08])
    categories = np.random.choice(["ALIMENTATION", "HIGH_TECH", "VOYAGE", "LUXE", "RESTAURATION", "SERVICES"], size=n_samples, p=[0.30, 0.20, 0.15, 0.10, 0.15, 0.10])
    devices = np.random.choice(["iPhone 15", "Samsung Galaxy S23", "Chrome Mac", "Chrome Windows", "Safari iOS"], size=n_samples, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    
    # 4. Continuous variables & Target
    # Generate risk score (0 to 100)
    risk_scores = np.random.beta(a=2, b=5, size=n_samples) * 100
    
    # Base amounts (log-normal distribution)
    montants = np.random.lognormal(mean=3.8, sigma=1.2, size=n_samples).round(2)
    
    # Determine fraud with imbalanced ratio (~6% fraud)
    # Higher risk score + higher amount -> much higher fraud probability
    fraud_logits = -3.5 + 0.035 * risk_scores + 0.0005 * montants
    fraud_probs = 1 / (1 + np.exp(-fraud_logits))
    is_fraud = (np.random.rand(n_samples) < fraud_probs).astype(int)
    
    # Make sure at least 25 fraud cases exist (5% of 500)
    if is_fraud.sum() < 25:
        top_risk_idx = np.argsort(risk_scores)[-28:]
        is_fraud[top_risk_idx] = 1
    
    # Boost amounts for some fraud cases to create realistic financial outliers
    fraud_indices = np.where(is_fraud == 1)[0]
    montants[fraud_indices[:5]] = np.array([4850.00, 7200.00, 12500.00, 9300.00, 15000.00])
    
    df = pd.DataFrame({
        "transaction_id": transaction_ids,
        "client_id": client_ids,
        "date": dates,
        "heure": hours,
        "montant": montants,
        "devise": devises,
        "type_transaction": types_trans,
        "lieu": lieux,
        "canal": canaux,
        "moyen_paiement": moyens,
        "categorie_commerce": categories,
        "device_utilise": devices,
        "score_risque_client": risk_scores.round(1),
        "is_fraud": is_fraud
    })
    
    # 5. Inject realistic missingness (MCAR & MAR)
    # Some clients have missing risk score
    missing_risk_idx = np.random.choice(n_samples, size=18, replace=False)
    df.loc[missing_risk_idx, "score_risque_client"] = np.nan
    
    # Some transactions have unknown device (e.g. in-store DAB or physical POS)
    dab_idx = df[df["canal"] == "DAB"].index
    df.loc[dab_idx[:8], "device_utilise"] = np.nan
    
    return df

if __name__ == "__main__":
    df = generate_fraud_dataset(500)
    out_dir = "/Users/mac/.gemini/antigravity/scratch/data-cleaning-assistant/backend/storage"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "Dataset_Fraude_Bancaire_complete.csv")
    df.to_csv(out_path, index=False)
    print(f"Dataset generated: {out_path} ({df.shape[0]} rows, {df.shape[1]} columns)")
    print(f"Class distribution: {df['is_fraud'].value_counts().to_dict()}")

