# real_data.py
# Prepara il dataset reale UCI Online Retail: dalle transazioni ricava una riga per cliente
# con R, F, M e anzianità, nello stesso formato usato per i dati sintetici

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_PATH = DATA_DIR / "raw" / "Online Retail.xlsx"
REAL_CUSTOMERS_PATH = DATA_DIR / "real_customers.csv"

# Fonte: Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.
# https://doi.org/10.24432/C5BW33 (licenza CC BY 4.0). Il file non è nel repository:
# va scaricato e messo in data/raw/ (vedi README).
DATASET_URL = "https://archive.ics.uci.edu/dataset/352/online-retail"


def load_transactions() -> pd.DataFrame:
    """Legge il file Excel con le transazioni e restituisce un DataFrame (una riga per prodotto acquistato)."""
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"File non trovato: {RAW_PATH}. Scaricalo da {DATASET_URL} e mettilo in data/raw/."
        )
    df = pd.read_excel(RAW_PATH)
    return df


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Pulisce le transazioni e stampa quante righe elimina a ogni passaggio.

    Elimina le righe senza identificativo del cliente (non attribuibili a nessuno),
    i resi (fatture che iniziano con "C"), le righe con quantità o prezzo non positivi
    e le righe duplicate. Aggiunge l'importo di ogni riga (quantità × prezzo).
    Restituisce il DataFrame pulito.
    """
    print(f"Righe iniziali: {len(df)}")
    df = df.dropna(subset=["CustomerID"])
    print(f"Senza CustomerID mancante: {len(df)}")
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    print(f"Senza resi: {len(df)}")
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    print(f"Con quantità e prezzo positivi: {len(df)}")
    df = df.drop_duplicates()
    print(f"Senza duplicati: {len(df)}")
    df = df.assign(amount=df["Quantity"] * df["UnitPrice"])
    return df


def build_customer_table(df: pd.DataFrame) -> pd.DataFrame:
    """Raggruppa le transazioni per cliente e calcola le variabili del clustering.

    La data di riferimento è il giorno dopo l'ultima transazione del dataset.
    Per ogni cliente calcola: giorni dall'ultimo ordine (R), numero di ordini
    distinti (F), spesa totale, spesa media per ordine (M), giorni dal primo ordine
    (anzianità), data del primo ordine e paese prevalente. Restituisce una riga per cliente.
    """
    reference_date = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
    grouped = df.groupby("CustomerID")
    customers = pd.DataFrame({
        "last_purchase": grouped["InvoiceDate"].max(),
        "first_purchase": grouped["InvoiceDate"].min(),
        "orders": grouped["InvoiceNo"].nunique(),
        "total_spent": grouped["amount"].sum().round(2),
        "country": grouped["Country"].agg(lambda s: s.mode()[0]),
    })
    customers["days_since_last"] = (reference_date - customers["last_purchase"]).dt.days
    customers["days_since_first"] = (reference_date - customers["first_purchase"]).dt.days
    customers["first_purchase"] = customers["first_purchase"].dt.date
    customers["avg_spent"] = (customers["total_spent"] / customers["orders"]).round(2)
    customers = customers.reset_index().rename(columns={"CustomerID": "customer_id"})
    customers["customer_id"] = customers["customer_id"].astype(int)
    columns = ["customer_id", "country", "first_purchase", "days_since_last", "orders",
               "total_spent", "avg_spent", "days_since_first"]
    return customers[columns]


def main() -> None:
    """Prepara il dataset reale e lo salva in data/real_customers.csv."""
    transactions = clean_transactions(load_transactions())
    customers = build_customer_table(transactions)
    customers.to_csv(REAL_CUSTOMERS_PATH, index=False)
    print(f"Salvati {len(customers)} clienti in {REAL_CUSTOMERS_PATH}")
    print(customers.drop(columns="customer_id").describe().round(1))


if __name__ == "__main__":
    main()
