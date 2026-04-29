#  GRAIN-DIRECT CAMEROUN — Package MLOps Complet

**Thème** : « Innover sobrement : IA et ingéniosité locale au service de la résilience alimentaire »

##  Contenu du package

| Fichier | Description |
|---------|-------------|
| `grain_direct_cameroun_mlops.py` | Pipeline MLOps complet (code source) |
| `grain_direct_rapport.txt` | Rapport lisible pour les coopératives |
| `alertes_grain_direct.csv` | Alertes stockage/vente (SMS/USSD ready) |
| `resultats_modeles.csv` | Benchmark des 4 modèles ML |
| `01_historique_prix.png` | Évolution des prix par produit |
| `02_comparaison_modeles.png` | Benchmark visuel des modèles |
| `03_importance_features.png` | Top features importantes |
| `04_predictions_vs_reel.png` | Prédictions vs réel |

##  Utilisation rapide

```python
pip install pandas numpy scikit-learn matplotlib seaborn joblib

from grain_direct_cameroun_mlops import run_grain_direct_pipeline

results = run_grain_direct_pipeline(
    prices_file="wfp_market_food_prices.csv",   # Données WFP Cameroun
    crop_file="crop_production.csv",             # Données OCDE/FAO
    output_dir="grain_direct_outputs"
)
```

##  Données WFP supportées

Le pipeline accepte le format brut WFP (18 colonnes sans en-tête) :
```
adm0_id, adm0_name, adm1_id, adm1_name, mkt_id, mkt_name,
cm_id, cm_name, cur_id, cur_name, pt_id, pt_name,
um_id, um_name, mp_month, mp_year, mp_price, mp_source
```

Les prix en **"90 KG"** sont automatiquement convertis en **FCFA/kg**.

##  Logique d'alerte Grain-Direct

| Signal | Condition | Conseil |
|--------|-----------|---------|
| 🔴 ROUGE | Prix prédit +15% dans 3 mois | **STOCKEZ MAINTENANT** |
| 🟡 JAUNE | Variation entre -15% et +15% | **ATTENDEZ ET OBSERVEZ** |
| 🟢 VERT | Prix prédit -15% dans 3 mois | **VENDEZ MAINTENANT** |

##  Marchés WFP couverts

**Région Nord** : Garoua, Pitoa, Adoumri, Pintchoumba, Gode, Poli, Guider, Figuil, Mayo Oulo, Mbaiboum, Rey Bouba, Madingring
**Région Extrême-Nord** : Kousseri, Logone-Birni, Mada
**Région Nord-Ouest** : Ngong

##  Produits suivis (noms WFP exacts)

Maize • Rice (local) • Sorghum (white) • Sorghum (red) •
Groundnuts (shelled) • Beans (niebe) • Cassava (cossette) •
Sesame • Onions • Peas (yellow) • Soybeans

---
*Grain-Direct Intelligence Unit — 2024*
