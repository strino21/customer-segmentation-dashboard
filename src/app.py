# app.py
# Dashboard Streamlit per la segmentazione dei clienti: si può scegliere il dataset
# (sintetico di AlveareAPI o reale UCI Online Retail), l'algoritmo di clustering e k
# Avvio (dalla cartella del progetto): streamlit run src/app.py

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from analysis import N_INIT, RANDOM_STATE, cluster_profiles, name_segments
from experiments import (ALGORITHMS, KMEANS, REAL_FEATURES, SYNTHETIC_FEATURES, WARD,
                         cluster_with, evaluate, load_real, load_synthetic)

PAGE_TITLE = "Segmentazione della clientela"

# Configurazione dei due dataset: variabili R, F, M, trasformazione logaritmica,
# k proposto e nomi in italiano delle colonne mostrate
SYNTHETIC = "AlveareAPI (dati sintetici)"
REAL = "UCI Online Retail (dati reali)"
DATASETS = {
    SYNTHETIC: {
        "features": SYNTHETIC_FEATURES,
        "use_log": False,
        "default_k": 3,
        "statistic": "mean",
        "labels": {
            "days_since_last": "Giorni dall'ultima ricarica",
            "recharges": "Ricariche",
            "avg_spent": "Spesa media per ricarica (€)",
            "total_spent": "Spesa totale (€)",
        },
        "description": "400 clienti generati per la startup immaginaria AlveareAPI.",
    },
    REAL: {
        "features": REAL_FEATURES,
        "use_log": True,
        "default_k": 4,
        "statistic": "median",
        "labels": {
            "days_since_last": "Giorni dall'ultimo ordine",
            "orders": "Ordini",
            "avg_spent": "Spesa media per ordine (£)",
            "total_spent": "Spesa totale (£)",
        },
        "description": ("4.338 clienti di un e-commerce britannico (2010–2011), dal dataset "
                        "pubblico UCI Online Retail. Variabili trasformate con log(1 + x) "
                        "prima dello z-score, perché molto asimmetriche."),
    },
}
K_VALUES = [3, 4, 5]          # la traccia chiede da 3 a 5 gruppi

# Regole per il nuovo cliente (la ricarica minima è quella del generatore dei dati)
MIN_RECHARGE_EUR = 10
MAX_DAYS = 400               # nei dati reali si arriva a 373 giorni


@st.cache_data
def load_dataset(dataset: str) -> pd.DataFrame:
    """Legge il dataset scelto, già preparato (una riga per cliente)."""
    return load_synthetic() if dataset == SYNTHETIC else load_real()


@st.cache_resource
def fit_scaler(dataset: str) -> StandardScaler:
    """Addestra lo scaler sul dataset scelto (dopo il logaritmo, se previsto) e lo restituisce."""
    config = DATASETS[dataset]
    values = load_dataset(dataset)[config["features"]].to_numpy(dtype=float)
    if config["use_log"]:
        values = np.log1p(values)
    return StandardScaler().fit(values)


def to_matrix(dataset: str, data: pd.DataFrame) -> np.ndarray:
    """Trasforma i clienti nella matrice usata dal clustering (logaritmo se previsto, poi z-score)."""
    config = DATASETS[dataset]
    values = data[config["features"]].to_numpy(dtype=float)
    if config["use_log"]:
        values = np.log1p(values)
    return fit_scaler(dataset).transform(values)


@st.cache_data
def run_clustering(dataset: str, algorithm: str, k: int) -> tuple[np.ndarray, dict, dict]:
    """Esegue il clustering scelto su tutti i clienti del dataset.

    Restituisce i gruppi di ogni cliente, le metriche di qualità (calcolate su tutto
    il dataset, non sui clienti filtrati) e i nomi da mostrare per ogni gruppo.
    """
    df = load_dataset(dataset)
    X = to_matrix(dataset, df)
    labels = cluster_with(algorithm, X, k)
    truth = df["profile"] if dataset == SYNTHETIC else None
    metrics = evaluate(X, labels, truth)
    return labels, metrics, group_names(dataset, algorithm, k, df, labels)


def group_names(dataset: str, algorithm: str, k: int, df: pd.DataFrame,
                labels: np.ndarray) -> dict:
    """Assegna un nome a ogni gruppo.

    Per la configurazione principale del progetto (dati sintetici, K-Means, k = 3) usa
    i nomi dei segmenti di analysis.py. Negli altri casi i gruppi sono numerati in
    ordine di fatturato: «Gruppo 1» è quello che genera più fatturato.
    """
    if dataset == SYNTHETIC and algorithm == KMEANS and k == 3:
        return name_segments(cluster_profiles(df, labels))
    revenue = df.assign(group=labels).groupby("group")["total_spent"].sum()
    ranking = revenue.sort_values(ascending=False).index
    return {int(group): f"Gruppo {position}" for position, group in enumerate(ranking, start=1)}


def sidebar_choices() -> tuple[str, str, int]:
    """Mostra nella barra laterale le scelte di dataset, algoritmo e numero di gruppi."""
    st.sidebar.header("Impostazioni")
    dataset = st.sidebar.radio("Dataset", list(DATASETS))
    algorithm = st.sidebar.selectbox("Algoritmo di clustering", ALGORITHMS)
    default_k = DATASETS[dataset]["default_k"]
    k = st.sidebar.select_slider("Numero di gruppi (k)", options=K_VALUES, value=default_k)
    return dataset, algorithm, k


def sidebar_filters(dataset: str, df: pd.DataFrame) -> pd.DataFrame:
    """Mostra i filtri adatti al dataset e restituisce solo i clienti che li rispettano.

    Dati sintetici: zona, categoria di servizio preferita e periodo di iscrizione
    (i filtri richiesti dalla traccia). Dati reali: paese e periodo del primo ordine.
    I filtri non rifanno il clustering: mostrano un sottoinsieme dei clienti con i
    gruppi già assegnati.
    """
    st.sidebar.header("Filtri")
    if dataset == SYNTHETIC:
        zones = sorted(df["zone"].unique())
        categories = sorted(df["category"].unique())
        mask = df["zone"].isin(st.sidebar.multiselect("Zona", zones, default=zones))
        mask &= df["category"].isin(
            st.sidebar.multiselect("Categoria di servizio preferita", categories, default=categories)
        )
        dates = df["signup_date"]
        date_label = "Periodo di iscrizione"
    else:
        countries = df["country"].value_counts().index.tolist()   # dal paese con più clienti
        mask = df["country"].isin(st.sidebar.multiselect("Paese", countries, default=countries))
        dates = pd.to_datetime(df["first_purchase"])
        date_label = "Periodo del primo ordine"

    first_day, last_day = dates.min().date(), dates.max().date()
    period = st.sidebar.date_input(date_label, value=(first_day, last_day),
                                   min_value=first_day, max_value=last_day)
    if len(period) == 2:            # mentre si sceglie la seconda data ne arriva una sola
        start, end = period
        mask &= dates.between(pd.Timestamp(start), pd.Timestamp(end))
    return df[mask]


def show_metrics(metrics: dict) -> None:
    """Mostra le metriche di qualità del raggruppamento scelto."""
    st.subheader("Qualità dei gruppi")
    columns = st.columns(4 if "ari" in metrics else 3)
    columns[0].metric("Silhouette (più alta è meglio)", f"{metrics['silhouette']:.3f}")
    columns[1].metric("Davies-Bouldin (più basso è meglio)", f"{metrics['davies_bouldin']:.2f}")
    columns[2].metric("Calinski-Harabasz (più alto è meglio)", f"{metrics['calinski_harabasz']:.0f}")
    if "ari" in metrics:
        columns[3].metric("ARI rispetto ai profili veri", f"{metrics['ari']:.3f}")
    st.caption("Metriche calcolate su tutti i clienti del dataset. L'ARI esiste solo per i dati "
               "sintetici, di cui si conosce il profilo con cui è stato generato ogni cliente.")


def show_scatter(dataset: str, df: pd.DataFrame) -> None:
    """Grafico a dispersione: giorni dall'ultimo acquisto e spesa media, colorati per gruppo.

    Per i dati reali l'asse della spesa è in scala logaritmica, altrimenti pochi
    clienti con spese altissime schiaccerebbero tutti gli altri.
    """
    st.subheader("I gruppi di clienti")
    labels = DATASETS[dataset]["labels"]
    scale = alt.Scale(type="log") if DATASETS[dataset]["use_log"] else alt.Scale()
    chart = alt.Chart(df).mark_circle(size=40, opacity=0.6).encode(
        x=alt.X("days_since_last", title=labels["days_since_last"]),
        y=alt.Y("avg_spent", title=labels["avg_spent"], scale=scale),
        color=alt.Color("segment", title="Gruppo", scale=alt.Scale(scheme="category10")),
        tooltip=["customer_id", "segment", "days_since_last", "avg_spent"],
    )
    st.altair_chart(chart, width="stretch")


def show_profiles(dataset: str, df: pd.DataFrame) -> None:
    """Mostra numerosità, profilo (media o mediana) e quota di fatturato di ogni gruppo."""
    st.subheader("Profilo dei gruppi")
    config = DATASETS[dataset]
    columns = list(config["labels"])
    groups = df.groupby("segment")
    profiles = groups[columns].agg(config["statistic"])
    profiles["Clienti"] = groups.size()
    profiles["Quota clienti (%)"] = profiles["Clienti"] / len(df) * 100
    profiles["Quota fatturato (%)"] = groups["total_spent"].sum() / df["total_spent"].sum() * 100
    profiles = profiles.sort_values("Quota fatturato (%)", ascending=False)

    boxes = st.columns(len(profiles))
    for box, (segment, row) in zip(boxes, profiles.iterrows()):
        box.metric(segment, f"{row['Clienti']:.0f} clienti")
        box.caption(f"{row['Quota clienti (%)']:.0f}% dei clienti · "
                    f"{row['Quota fatturato (%)']:.0f}% del fatturato")

    table = profiles.rename(columns=config["labels"]).round(1)
    table.index.name = "Gruppo"
    st.dataframe(table)
    statistic = "medi" if config["statistic"] == "mean" else "mediani"
    st.caption(f"Valori {statistic} dei clienti selezionati, sui dati originali (non normalizzati).")


def classify_new_customer(dataset: str, algorithm: str, k: int, df: pd.DataFrame,
                          labels: np.ndarray, names: dict) -> None:
    """Modulo per inserire un nuovo cliente e ottenere il gruppo di appartenenza.

    Il cliente è trasformato con lo stesso scaler del dataset (transform, mai fit).
    Il clustering gerarchico non ha un metodo per assegnare clienti nuovi: in quel
    caso il cliente va al gruppo con il centro (media dei clienti) più vicino.
    K-Means e Gaussian Mixture usano invece il metodo predict del modello.
    """
    st.subheader("Classifica un nuovo cliente")
    labels_text = DATASETS[dataset]["labels"]
    frequency = SYNTHETIC_FEATURES[1] if dataset == SYNTHETIC else REAL_FEATURES[1]

    with st.form("new_customer"):
        days_since_last = st.number_input(labels_text["days_since_last"], min_value=0,
                                          max_value=MAX_DAYS, value=30, step=1)
        frequency_value = st.number_input(labels_text[frequency], min_value=1,
                                          max_value=300, value=3, step=1)
        total_spent = st.number_input(labels_text["total_spent"], min_value=1.0,
                                      value=100.0, step=10.0)
        submitted = st.form_submit_button("Assegna al gruppo")
    if not submitted:
        return

    # Regola di coerenza dei dati sintetici: almeno 10 € per ogni ricarica
    if dataset == SYNTHETIC and total_spent < MIN_RECHARGE_EUR * frequency_value:
        st.error(f"Con {frequency_value} ricariche la spesa totale deve essere almeno "
                 f"{MIN_RECHARGE_EUR * frequency_value} € (ricarica minima {MIN_RECHARGE_EUR} €).")
        return

    new_customer = pd.DataFrame([{
        "days_since_last": days_since_last,
        frequency: frequency_value,
        "avg_spent": total_spent / frequency_value,
    }])
    x_new = to_matrix(dataset, new_customer)
    X = to_matrix(dataset, df)
    if algorithm == WARD:
        centers = np.array([X[labels == group].mean(axis=0) for group in range(k)])
        group = int(np.argmin(((centers - x_new) ** 2).sum(axis=1)))
    else:
        group = int(fit_model(dataset, algorithm, k).predict(x_new)[0])
    st.success(f"Il nuovo cliente appartiene a: **{names[group]}**")
    if algorithm == WARD:
        st.caption("Con il clustering gerarchico il cliente è assegnato al gruppo con il centro più vicino.")


@st.cache_resource
def fit_model(dataset: str, algorithm: str, k: int):
    """Addestra il modello scelto (K-Means o Gaussian Mixture) e lo restituisce per il predict.

    Usa gli stessi parametri di experiments.py, quindi i gruppi coincidono con quelli
    di run_clustering.
    """
    X = to_matrix(dataset, load_dataset(dataset))
    if algorithm == KMEANS:
        return KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE).fit(X)
    return GaussianMixture(n_components=k, n_init=5, random_state=RANDOM_STATE).fit(X)


def main() -> None:
    """Costruisce la dashboard: scelte, filtri, metriche, grafico, profili e nuovo cliente."""
    st.set_page_config(page_title="Segmentazione clienti", layout="wide")
    st.title(PAGE_TITLE)

    dataset, algorithm, k = sidebar_choices()
    st.write(DATASETS[dataset]["description"])

    try:
        df = load_dataset(dataset)
    except FileNotFoundError as error:
        st.error(str(error))
        st.stop()

    labels, metrics, names = run_clustering(dataset, algorithm, k)
    df = df.assign(cluster=labels, segment=pd.Series(labels).map(names).values)

    filtered = sidebar_filters(dataset, df)
    st.write(f"**{algorithm}**, k = {k} · clienti selezionati: **{len(filtered)}** su {len(df)}")

    show_metrics(metrics)
    if filtered.empty:
        st.warning("Nessun cliente corrisponde ai filtri scelti.")
    else:
        show_scatter(dataset, filtered)
        show_profiles(dataset, filtered)

    classify_new_customer(dataset, algorithm, k, df, labels, names)


if __name__ == "__main__":
    main()
