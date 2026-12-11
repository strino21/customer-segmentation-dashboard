# experiments.py
# Esperimenti richiesti dalla revisione: dataset reale, confronto tra algoritmi di
# clustering, effetto dell'anzianità del cliente e valore economico dei segmenti

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from analysis import (CUSTOMERS_PATH, IMAGES_DIR, N_INIT, PROFILES_PATH, RANDOM_STATE,
                      load_data, prepare_data)
from generate_data import EXTRACTION_DATE
from real_data import REAL_CUSTOMERS_PATH

RESULTS_DIR = Path(__file__).parent.parent / "risultati"

# Variabili R, F, M di ciascun dataset e variabile di anzianità (giorni dall'iscrizione
# o dal primo ordine). Nel dataset reale F è il numero di ordini, nel sintetico le ricariche.
SYNTHETIC_FEATURES = ["days_since_last", "recharges", "avg_spent"]
SYNTHETIC_TENURE = "days_since_signup"
REAL_FEATURES = ["days_since_last", "orders", "avg_spent"]
REAL_TENURE = "days_since_first"

# Valori di k confrontati (la traccia chiede da 3 a 5 gruppi) e valori per gomito e silhouette
COMPARED_K_VALUES = [3, 4, 5]
ELBOW_K_VALUES = range(1, 11)
SILHOUETTE_K_VALUES = range(2, 11)

# Nomi degli algoritmi confrontati, usati nelle tabelle dei risultati
KMEANS = "K-Means"
WARD = "Gerarchico (Ward)"
GMM = "Gaussian Mixture"
ALGORITHMS = [KMEANS, WARD, GMM]


def load_synthetic() -> pd.DataFrame:
    """Legge i dati sintetici preparati e aggiunge l'anzianità e il profilo di generazione.

    L'anzianità è il numero di giorni tra la data di iscrizione e la data di
    riferimento dei dati. Il profilo serve solo per la verifica (indice di Rand),
    mai per il clustering. Restituisce il DataFrame.
    """
    df = prepare_data(load_data())
    df[SYNTHETIC_TENURE] = (pd.Timestamp(EXTRACTION_DATE) - df["signup_date"]).dt.days
    profiles = pd.read_csv(PROFILES_PATH)
    df = df.merge(profiles, on="customer_id")
    return df


def load_real() -> pd.DataFrame:
    """Legge il dataset reale preparato da real_data.py (una riga per cliente)."""
    if not REAL_CUSTOMERS_PATH.exists():
        raise FileNotFoundError(f"{REAL_CUSTOMERS_PATH} non trovato: esegui prima src/real_data.py")
    return pd.read_csv(REAL_CUSTOMERS_PATH)


def build_matrix(df: pd.DataFrame, features: list[str], use_log: bool) -> np.ndarray:
    """Prepara la matrice per il clustering.

    Se use_log è vero applica prima il logaritmo log(1 + x), che riduce l'effetto
    dei valori estremi nelle distribuzioni molto asimmetriche (come la spesa nei
    dati reali); poi standardizza ogni variabile con lo z-score.
    Restituisce la matrice standardizzata.
    """
    values = df[features].to_numpy(dtype=float)
    if use_log:
        values = np.log1p(values)
    return StandardScaler().fit_transform(values)


def cluster_with(algorithm: str, X: np.ndarray, k: int) -> np.ndarray:
    """Esegue l'algoritmo indicato con k gruppi e restituisce il gruppo di ogni cliente.

    K-Means e Gaussian Mixture usano parametri fissi per essere riproducibili;
    il clustering gerarchico con il criterio di Ward è deterministico.
    """
    if algorithm == KMEANS:
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)
        return model.fit_predict(X)
    if algorithm == WARD:
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        return model.fit_predict(X)
    if algorithm == GMM:
        model = GaussianMixture(n_components=k, n_init=5, random_state=RANDOM_STATE)
        return model.fit(X).predict(X)
    raise ValueError(f"Algoritmo sconosciuto: {algorithm}")


def evaluate(X: np.ndarray, labels: np.ndarray, truth: pd.Series | None = None) -> dict:
    """Calcola le metriche di qualità di un raggruppamento.

    Silhouette (più alta è meglio, da -1 a 1), Davies-Bouldin (più basso è meglio),
    Calinski-Harabasz (più alto è meglio), dimensione del gruppo più piccolo e,
    se sono noti i gruppi veri (solo nei dati sintetici), l'indice di Rand corretto
    (ARI, 1 = coincidenza perfetta, circa 0 = come il caso).
    Restituisce un dizionario con le metriche.
    """
    sizes = np.bincount(labels)
    metrics = {
        "silhouette": round(silhouette_score(X, labels), 3),
        "davies_bouldin": round(davies_bouldin_score(X, labels), 2),
        "calinski_harabasz": round(calinski_harabasz_score(X, labels), 0),
        "gruppo_piu_piccolo": int(sizes.min()),
        "dimensioni": "/".join(str(n) for n in sorted(sizes, reverse=True)),
    }
    if truth is not None:
        metrics["ari"] = round(adjusted_rand_score(truth, labels), 3)
    return metrics


def compare_algorithms(X: np.ndarray, k_values: list[int], truth: pd.Series | None = None) -> pd.DataFrame:
    """Confronta gli algoritmi per ogni k e restituisce una tabella con una riga per combinazione."""
    rows = []
    for k in k_values:
        for algorithm in ALGORITHMS:
            labels = cluster_with(algorithm, X, k)
            rows.append({"k": k, "algoritmo": algorithm, **evaluate(X, labels, truth)})
    return pd.DataFrame(rows)


def elbow_and_silhouette(X: np.ndarray) -> pd.DataFrame:
    """Calcola inertia e silhouette di K-Means per k da 1 a 10 e restituisce la tabella."""
    rows = []
    for k in ELBOW_K_VALUES:
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE).fit(X)
        silhouette = silhouette_score(X, model.labels_) if k in SILHOUETTE_K_VALUES else np.nan
        rows.append({"k": k, "inertia": round(model.inertia_, 1), "silhouette": round(silhouette, 3)})
    return pd.DataFrame(rows)


def plot_k_choice(table: pd.DataFrame, prefix: str) -> None:
    """Salva in immagini/ i grafici del gomito e della silhouette per un dataset."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(table["k"], table["inertia"], marker="o")
    ax.set_xticks(table["k"])
    ax.set_xlabel("Numero di gruppi (k)")
    ax.set_ylabel("Inertia")
    ax.set_title("Metodo del gomito – dataset reale")
    ax.grid(alpha=0.3)
    fig.savefig(IMAGES_DIR / f"{prefix}_gomito.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    with_silhouette = table.dropna(subset=["silhouette"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(with_silhouette["k"], with_silhouette["silhouette"], marker="o")
    ax.set_xticks(with_silhouette["k"])
    ax.set_xlabel("Numero di gruppi (k)")
    ax.set_ylabel("Silhouette media")
    ax.set_title("Silhouette media per numero di gruppi – dataset reale")
    ax.grid(alpha=0.3)
    fig.savefig(IMAGES_DIR / f"{prefix}_silhouette.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def segment_value(df: pd.DataFrame, labels: np.ndarray, features: list[str]) -> pd.DataFrame:
    """Descrive ogni gruppo con le mediane delle variabili e il suo peso economico.

    Per ogni gruppo riporta numero e quota di clienti, mediane delle variabili,
    quota del fatturato totale e fatturato medio per cliente. Serve a valutare se
    anche un gruppo piccolo ha un valore economico rilevante.
    Restituisce una tabella ordinata per quota di fatturato.
    """
    data = df.assign(gruppo=labels)
    table = data.groupby("gruppo").agg(
        clienti=("gruppo", "size"),
        **{f"mediana_{column}": (column, "median") for column in features},
        fatturato=("total_spent", "sum"),
    )
    table["quota_clienti_%"] = (100 * table["clienti"] / table["clienti"].sum()).round(1)
    table["quota_fatturato_%"] = (100 * table["fatturato"] / table["fatturato"].sum()).round(1)
    table["fatturato_per_cliente"] = (table["fatturato"] / table["clienti"]).round(0)
    table["fatturato"] = table["fatturato"].round(0)
    return table.sort_values("quota_fatturato_%", ascending=False).round(1)


def tenure_experiment(df: pd.DataFrame, features: list[str], tenure: str, use_log: bool,
                      truth: pd.Series | None = None) -> pd.DataFrame:
    """Confronta K-Means con e senza la variabile di anzianità, per k da 3 a 5.

    Restituisce una tabella con le metriche delle due configurazioni.
    Attenzione: la silhouette di configurazioni con un numero diverso di variabili
    non è del tutto confrontabile, perché le distanze sono calcolate in spazi diversi.
    """
    rows = []
    for name, columns in [("R, F, M", features), ("R, F, M + anzianità", features + [tenure])]:
        X = build_matrix(df, columns, use_log)
        for k in COMPARED_K_VALUES:
            labels = cluster_with(KMEANS, X, k)
            rows.append({"variabili": name, "k": k, **evaluate(X, labels, truth)})
    return pd.DataFrame(rows)


def save_table(table: pd.DataFrame, name: str) -> None:
    """Salva una tabella dei risultati in risultati/<name>.csv e la stampa."""
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=True)
    print(f"\n=== {name} ===")
    print(table.to_string())


def main() -> None:
    """Esegue tutti gli esperimenti sui due dataset e salva tabelle e grafici."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    synthetic = load_synthetic()
    real = load_real()
    truth = synthetic["profile"]

    # 1. Confronto tra algoritmi su entrambi i dataset
    X_synthetic = build_matrix(synthetic, SYNTHETIC_FEATURES, use_log=False)
    X_real = build_matrix(real, REAL_FEATURES, use_log=True)
    save_table(compare_algorithms(X_synthetic, COMPARED_K_VALUES, truth), "confronto_algoritmi_sintetico")
    save_table(compare_algorithms(X_real, COMPARED_K_VALUES), "confronto_algoritmi_reale")

    # 2. Dati reali: effetto della trasformazione logaritmica e scelta di k
    X_real_no_log = build_matrix(real, REAL_FEATURES, use_log=False)
    save_table(compare_algorithms(X_real_no_log, [3, 4]), "reale_senza_logaritmo")
    k_table = elbow_and_silhouette(X_real)
    save_table(k_table.set_index("k"), "reale_gomito_silhouette")
    plot_k_choice(k_table, "reale")

    # 3. Effetto dell'anzianità
    save_table(tenure_experiment(synthetic, SYNTHETIC_FEATURES, SYNTHETIC_TENURE, False, truth),
               "anzianita_sintetico")
    save_table(tenure_experiment(real, REAL_FEATURES, REAL_TENURE, True), "anzianita_reale")
    X_tenure = build_matrix(synthetic, SYNTHETIC_FEATURES + [SYNTHETIC_TENURE], use_log=False)
    for k in [4, 5]:
        labels = cluster_with(KMEANS, X_tenure, k)
        save_table(pd.crosstab(synthetic["profile"], labels), f"anzianita_sintetico_profili_k{k}")

    # 4. Valore economico dei gruppi, anche di quelli piccoli
    for k in [3, 4]:
        labels = cluster_with(KMEANS, X_synthetic, k)
        save_table(segment_value(synthetic, labels, SYNTHETIC_FEATURES), f"valore_gruppi_sintetico_k{k}")
    for k in COMPARED_K_VALUES:
        labels = cluster_with(KMEANS, X_real, k)
        save_table(segment_value(real, labels, REAL_FEATURES), f"valore_gruppi_reale_k{k}")

    print(f"\nTabelle salvate in {RESULTS_DIR}, grafici in {IMAGES_DIR}")


if __name__ == "__main__":
    main()
