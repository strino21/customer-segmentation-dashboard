# AlveareAPI – Segmentazione della clientela con K-Means

Prototipo del Project Work **PW 28** (Università Pegaso, corso di laurea L-31):
segmentazione automatica dei clienti di una startup digitale di servizi con
apprendimento automatico non supervisionato (K-Means) e dashboard interattiva.

**AlveareAPI** è una startup immaginaria: una piattaforma italiana di API a consumo
(email, OCR, geolocalizzazione, traduzione) con crediti prepagati. I dati di AlveareAPI sono
**sintetici**, generati per l'occasione, e non contengono informazioni personali.

Per verificare il metodo su dati reali, la stessa analisi è applicata anche al dataset
pubblico **UCI Online Retail** (transazioni di un e-commerce britannico, 2010–2011).

![Dashboard: dati sintetici, K-Means con k = 3](immagini/dashboard_sintetico.png)

## Cosa fa

1. **Genera** 400 clienti realistici in 4 profili (molto attivi, occasionali, recenti, inattivi).
2. **Analizza** i dati: gestione dei valori mancanti, normalizzazione, scelta del numero di
   gruppi con metodo del gomito e silhouette, K-Means con k = 3.
3. **Mostra** i risultati in una dashboard Streamlit: grafico dei gruppi, profilo di ogni
   gruppo con la quota di fatturato, filtri (zona, periodo e categoria per i dati sintetici;
   paese e periodo per quelli reali), classificazione di un nuovo cliente. Dalla barra
   laterale si sceglie il **dataset** (sintetico o reale), l'**algoritmo** (K-Means,
   gerarchico di Ward, Gaussian Mixture) e il **numero di gruppi** (da 3 a 5); grafico,
   profili e metriche di qualità si aggiornano di conseguenza.
4. **Sperimenta** su entrambi i dataset (sintetico e reale): confronto di K-Means con il
   clustering gerarchico (Ward) e con Gaussian Mixture, effetto dell'anzianità del cliente
   e valore economico di ogni gruppo.

## Requisiti

- Python 3.11 o successivo
- Le librerie in `requirements.txt` (pandas, numpy, scikit-learn, matplotlib, streamlit, joblib,
  openpyxl per leggere il file Excel del dataset reale)

## Installazione

Dalla cartella del progetto:

```bash
python -m venv .venv
```

Attivazione dell'ambiente virtuale:

- macOS / Linux: `source .venv/bin/activate`
- Windows (PowerShell): `.venv\Scripts\Activate.ps1`

Installazione delle librerie:

```bash
pip install -r requirements.txt
```

## Esecuzione

Tutti i comandi vanno lanciati dalla cartella principale del progetto
(`cd customer-segmentation-dashboard`), con l'ambiente virtuale attivo.

I dati preparati sono già inclusi nel repository, quindi la dashboard si può avviare subito
(ogni clustering scelto nella barra laterale viene calcolato la prima volta che lo si
sceglie, in pochi secondi, e poi resta in memoria):

```bash
streamlit run src/app.py
```

Per rifare tutto da zero, nell'ordine:

```bash
python src/generate_data.py   # crea data/customers.csv e data/profiles.csv
python src/analysis.py        # crea data/clusters.csv, models/, immagini/
streamlit run src/app.py      # apre la dashboard nel browser (http://localhost:8501)
```

Con gli stessi parametri i file generati sono **identici** a ogni esecuzione.

### Dataset reale ed esperimenti

1. Scarica il dataset da https://archive.ics.uci.edu/dataset/352/online-retail
   (pulsante *Download*), estrai lo zip e metti `Online Retail.xlsx` in `data/raw/`.
   Il file non è nel repository (circa 23 MB).
2. Esegui:

```bash
python src/real_data.py       # crea data/real_customers.csv (una riga per cliente)
python src/experiments.py     # crea le tabelle in risultati/ e i grafici reale_*.png
```

`data/real_customers.csv` è già incluso, quindi `experiments.py` si può eseguire anche
senza scaricare il file originale.

## Parametri di riproducibilità

| Parametro | Valore | Dove |
|---|---|---|
| Seed del generatore | 42 | `src/generate_data.py` (`SEED`) |
| Data di riferimento dei dati | 31/10/2026 | `src/generate_data.py` (`EXTRACTION_DATE`) |
| Numero di clienti | 400 | `src/generate_data.py` (`TOTAL_CUSTOMERS`) |
| Variabili del clustering | giorni dall'ultima ricarica, numero di ricariche, spesa media per ricarica | `src/analysis.py` (`CLUSTERING_FEATURES`) |
| Normalizzazione | z-score (`StandardScaler`) | `src/analysis.py` |
| K-Means | `n_init = 10`, `random_state = 42` | `src/analysis.py` |
| Numero di gruppi | k = 3 (confrontato con k = 4) | `src/analysis.py` (`CHOSEN_K`) |

## Risultati

| Segmento | Clienti | Giorni dall'ultima ricarica | Ricariche | Spesa media per ricarica |
|---|---|---|---|---|
| Clienti di valore | 60 | 10,8 | 25,4 | 192,0 € |
| Occasionali e nuovi | 229 | 59,1 | 3,5 | 40,5 € |
| Inattivi | 111 | 178,9 | 5,6 | 167,9 € |

Silhouette media con k = 3: 0,500. I grafici del gomito e della silhouette sono in `immagini/`.

Verifica con i profili usati per generare i dati (`profiles.csv`, non usato dal clustering):
K-Means ritrova tutti i clienti molto attivi; i clienti recenti finiscono con gli occasionali,
perché nei comportamenti di acquisto (R, F, M) sono simili.

## Esperimenti (sintesi)

I risultati completi sono in `risultati/` (un file CSV per tabella).

- **Pulizia del dataset reale:** da 541.909 righe a 392.692 (tolte righe senza cliente,
  resi, quantità o prezzi non positivi, duplicati) → **4.338 clienti**.
- **Trasformazione logaritmica:** sui dati reali, molto asimmetrici, senza logaritmo
  K-Means isola gruppi di 2 clienti (silhouette alta ma gruppi inutili); con log(1 + x)
  i gruppi sono equilibrati.
- **Confronto tra algoritmi:** sui dati reali K-Means ottiene le metriche migliori per
  k = 3, 4 e 5; sui dati sintetici è il migliore con k = 3 (ARI 0,664), mentre con k = 4 e 5
  Ward o Gaussian Mixture lo superano su alcune metriche. Con k = 3 Gaussian Mixture ha la
  silhouette più alta (0,535) ma ricostruisce molto peggio i profili veri (ARI 0,293).
- **Anzianità:** sui dati sintetici con k = 5 separa i clienti recenti (60 su 60 in un
  gruppo dei nuovi iscritti); sui dati reali migliora la silhouette con k = 3 (0,324 contro 0,284).
- **Valore dei gruppi piccoli:** nei dati reali con k = 4 il gruppo dei clienti migliori
  è il 17% dei clienti ma vale il 64% del fatturato.

| Parametro (esperimenti) | Valore | Dove |
|---|---|---|
| Algoritmi | K-Means, gerarchico (Ward), Gaussian Mixture | `src/experiments.py` |
| Metriche | silhouette, Davies-Bouldin, Calinski-Harabasz, ARI (solo sintetico) | `src/experiments.py` |
| Variabili dataset reale | giorni dall'ultimo ordine, numero di ordini, spesa media per ordine (+ giorni dal primo ordine) | `src/experiments.py` |
| Trasformazione dati reali | log(1 + x), poi z-score | `src/experiments.py` |

Fonte del dataset reale: Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5BW33 (licenza CC BY 4.0).

## Struttura del progetto

```
├── data/
│   ├── customers.csv      # dati sintetici dei clienti (una riga per cliente)
│   ├── profiles.csv       # profilo con cui è stato generato ogni cliente (verifica finale in analysis.py)
│   ├── clusters.csv       # risultati: ogni cliente con il suo gruppo e segmento
│   ├── real_customers.csv # dataset reale preparato: una riga per cliente
│   └── raw/               # file originale UCI (non incluso, vedi sopra)
├── immagini/              # grafici del gomito e della silhouette, screenshot della dashboard
├── models/                # modello K-Means e scaler della configurazione principale (salvati da analysis.py)
├── risultati/             # tabelle CSV degli esperimenti
├── src/
│   ├── generate_data.py   # generatore dei dati sintetici
│   ├── analysis.py        # preparazione, scelta di k, clustering, salvataggio
│   ├── real_data.py       # preparazione del dataset reale UCI Online Retail
│   ├── experiments.py     # confronto tra algoritmi, anzianità, valore dei gruppi
│   └── app.py             # dashboard Streamlit
├── requirements.txt
├── LICENSE
└── README.md
```

## Colonne di `customers.csv`

| Colonna | Significato |
|---|---|
| `customer_id` | identificativo del cliente |
| `zone` | ripartizione geografica ISTAT (Nord-Ovest, Nord-Est, Centro, Sud, Isole) |
| `category` | categoria di servizio preferita (Email, OCR, Geolocalizzazione, Traduzione) |
| `signup_date` | data di iscrizione |
| `days_since_last` | giorni dall'ultima ricarica di crediti |
| `recharges` | numero di ricariche nei 12 mesi |
| `total_spent` | spesa totale in euro |

Zona e categoria contengono alcuni valori mancanti voluti (2% e 3%), gestiti nell'analisi.

## Colonne di `clusters.csv`

Contiene le stesse colonne di `customers.csv`, con i valori mancanti già sostituiti
(zona → "Non indicata", categoria → "Nessuna prevalente"), più tre colonne:

| Colonna | Significato |
|---|---|
| `avg_spent` | spesa media per ricarica in euro (`total_spent / recharges`), usata da K-Means come M |
| `cluster` | numero del gruppo assegnato da K-Means (0, 1, 2) |
| `segment` | nome del segmento (Clienti di valore, Occasionali e nuovi, Inattivi) |

## Licenza

Distribuito con licenza MIT: vedi il file `LICENSE`.
