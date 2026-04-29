"""
================================================================================
  GRAIN-DIRECT CAMEROUN — Pipeline MLOps Professionnel
  Projet : Prédiction des prix alimentaires pour la résilience communautaire
  Compétion: 𝐀𝐏𝐏𝐄𝐋 𝐀̀ 𝐏𝐎𝐒𝐓𝐄𝐑𝐒 – 𝐈𝐧𝐝𝐚𝐛𝐚𝐗 𝐂𝐚𝐦𝐞𝐫𝐨𝐨𝐧 𝟐𝟎𝟐𝟔
  Thème  : « Innover sobrement : IA et ingéniosité locale »
  Auteur : Gogaing Foguen Baudouin Legrand
  Etablissements: Faculté des Sciences et l'ENSPD de l'Université de Douala
================================================================================

ARCHITECTURE DU PIPELINE :
    [1] Configuration & Reproductibilité (MLflow)
    [2] Ingestion & Validation des données (Great Expectations lite)
    [3] Nettoyage & Ingénierie des caractéristiques (Feature Engineering)
    [4] Entraînement multi-modèles avec validation croisée temporelle
    [5] Évaluation & Sélection du meilleur modèle
    [6] Interprétabilité (SHAP)
    [7] Inférence & Alertes Grain-Direct (Logique Métier)
    [8] Export & Rapport de décision pour les coopératives

LOGIQUE MÉTIER :
    . Si le modèle prédit une hausse de prix ≥ 15% dans 3 mois,
      envoyer une alerte : "STOCKEZ MAINTENANT dans le grenier communautaire"
    . Si le modèle prédit une baisse, alerter : "VENDEZ MAINTENANT"

DATASETS UTILISÉS :
    - wfp_market_food_prices.csv  --> Prix des marchés (WFP, intégré au contexte)
    - crop_production.csv         --> Rendements agricoles (OCDE/FAO)
      Attention  Note : Le Cameroun (CMR) n'est pas dans le dataset de production OCDE.
          Nous avons utilisé l'Afrique Sub-saharienne (SSA) comme proxy régional
          et enrichissons via Feature Engineering saisonnier camerounais.
================================================================================
"""

# ==============================================================================
# 0. IMPORTS & INSTALLATION DES DÉPENDANCES
# ==============================================================================

import os
import sys
import warnings
import logging
import json
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Mode non-interactif pour les serveurs
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
)
from sklearn.linear_model import Ridge, Lasso
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance

import joblib  # Sérialisation des modèles

warnings.filterwarnings('ignore')

# ==============================================================================
# 1. CONFIGURATION CENTRALISÉE (Principe MLOps : Single Source of Truth)
# ==============================================================================

class GrainDirectConfig:
    """
    Configuration centrale du pipeline.
    Toute modification de paramètre se fait ICI UNIQUEMENT.
    Principe MLOps : Traçabilité et reproductibilité garanties.
    """

    # --- Chemins des données ---
    DATA_DIR        = Path(".")
    OUTPUT_DIR      = Path("grain_direct_outputs")
    MODEL_DIR       = OUTPUT_DIR / "models"
    REPORT_DIR      = OUTPUT_DIR / "reports"
    ARTIFACT_DIR    = OUTPUT_DIR / "artifacts"

    # --- Fichiers sources ---
    PRICES_FILE     = "wfp_market_food_prices.csv"
    CROP_FILE       = "crop_production.csv"

    # --- Filtre géographique ---
    TARGET_COUNTRY  = "Cameroon"
    PROXY_LOCATION  = "SSA"   # Afrique Sub-saharienne comme proxy production

    # --- Denrées d'intérêt stratégique pour le Cameroun ---
    #  MISE À JOUR : noms exacts issus du dataset WFP Cameroun réel
    # Source : wfp_market_food_prices.csv (cm_name)
    TARGET_COMMODITIES = [
        "Maize",                 # Maïs --> aliment de base dans tout le Cameroun
        "Rice (local)",          # Riz local --> production dans la plaine de Maga
        "Sorghum (white)",       # Sorgho blanc --> Grand Nord camerounais
        "Sorghum (red)",         # Sorgho rouge --> variante Extrême-Nord
        "Groundnuts (shelled)",  # Arachides décortiquées → principale oléagineuse
        "Beans (niebe)",         # Niébé --> légumineuse protéique principale
        "Cassava (cossette)",    # Manioc séché --> aliment de base zones forestières
        "Sesame",                # Sésame --> culture de rente Grand Nord
        "Onions",                # Oignons --> condiment + culture commerciale
        "Peas (yellow)",         # Pois --> légumineuse complémentaire
        "Soybeans",              # Soja --> protéine émergente
    ]

    # Mapping de normalisation : noms génériques → noms WFP exacts
    # Permet la compatibilité avec les données synthétiques et réelles
    COMMODITY_ALIASES = {
        "Maize":      ["Maize"],
        "Rice":       ["Rice (local)", "Rice (imported)"],
        "Sorghum":    ["Sorghum (white)", "Sorghum (red)"],
        "Groundnuts": ["Groundnuts (shelled)", "Groundnuts (unshelled)"],
        "Beans":      ["Beans (niebe)", "Beans"],
        "Cassava":    ["Cassava (cossette)", "Cassava"],
        "Sesame":     ["Sesame"],
        "Onions":     ["Onions"],
        "Peas":       ["Peas (yellow)"],
        "Soybeans":   ["Soybeans"],
    }

    # Marchés réels présents dans le dataset WFP Cameroun
    #  MISE À JOUR depuis le dataset fourni (mkt_name + adm1_name)
    WFP_REAL_MARKETS = {
        # Nord-Ouest
        "Ngong":       {"region": "Nord - Ouest",    "type": "rural",       "zone": "hauts-plateaux"},
        # Nord
        "Pitoa":       {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Adoumri":     {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Pintchoumba": {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Gode":        {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Poli":        {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Guider":      {"region": "Nord",            "type": "semi-urbain", "zone": "savane"},
        "Figuil":      {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Mayo Oulo":   {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Mbaiboum":    {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Rey Bouba":   {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Madingring":  {"region": "Nord",            "type": "rural",       "zone": "savane"},
        "Garoua":      {"region": "Nord",            "type": "urbain",      "zone": "savane"},
        # Extrême-Nord
        "Kousseri":    {"region": "ExtrOme - Nord",  "type": "urbain",      "zone": "sahélien"},
        "Logone-Birni":{"region": "ExtrOme - Nord",  "type": "rural",       "zone": "sahélien"},
        "Mada":        {"region": "ExtrOme - Nord",  "type": "rural",       "zone": "sahélien"},
    }

    # --- Cibles et features ---
    TARGET_COL      = "mp_price"        # Prix à prédire (en FCFA/kg)
    HORIZON_MONTHS  = 3                 # Prédiction à 3 mois (décision de stockage)

    # --- Hyperparamètres des modèles ---
    RANDOM_STATE    = 42
    N_SPLITS_CV     = 5                 # Validation croisée temporelle
    TEST_SIZE_RATIO = 0.2               # 20% pour le test final

    # --- Seuils métier (Logique Grain-Direct) ---
    ALERT_THRESHOLD_PCT = 15.0          # +15% → déclenche alerte "STOCKEZ"
    MIN_STOCK_MONTHS    = 2             # Stock minimum conseillé
    MAX_STOCK_MONTHS    = 6             # Stock maximum conseillé

    # --- Saisons agricoles camerounaises (Feature Engineering local) ---
    SEASONS_CMR = {
        # (mois_début, mois_fin) : nom_saison
        (3, 6):   "PETITE_SAISON_PLUIES",   # Mars-Juin : 1ère récolte
        (8, 11):  "GRANDE_SAISON_PLUIES",   # Août-Nov  : 2ème récolte (principale)
        (12, 2):  "SAISON_SECHE",            # Déc-Fév   : période de soudure critique
        (7, 7):   "TRANSITION_NORD",         # Juillet   : début pluies Grand Nord
    }

    # Mois de soudure (les plus critiques pour les prix) → 0-indexé depuis janvier
    LEAN_SEASON_MONTHS = [6, 7, 8]  # Juillet, Août, Septembre

    # --- Régions du Cameroun couvertes par WFP ---
    CAMEROON_MARKETS = {
        "Douala":    {"region": "Littoral",      "type": "urbain",      "zone": "côte"},
        "Yaoundé":   {"region": "Centre",        "type": "urbain",      "zone": "forêt"},
        "Garoua":    {"region": "Nord",          "type": "semi-urbain", "zone": "savane"},
        "Maroua":    {"region": "Extrême-Nord",  "type": "rural",       "zone": "sahélien"},
        "Bamenda":   {"region": "Nord-Ouest",    "type": "urbain",      "zone": "hauts-plateaux"},
        "Bafoussam": {"region": "Ouest",         "type": "urbain",      "zone": "hauts-plateaux"},
        "Ngaoundéré":{"region": "Adamaoua",      "type": "semi-urbain", "zone": "plateau"},
    }


# ==============================================================================
# 2. LOGGER PROFESSIONNEL (MLOps : Observabilité)
# ==============================================================================

def setup_logger(name: str = "GrainDirect") -> logging.Logger:
    """Configure un logger structuré avec horodatage pour la traçabilité."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        # Handler console
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '%(asctime)s | %(name)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    return logger


# ==============================================================================
# 3. VALIDATION DES DONNÉES (MLOps : Data Quality Gate)
# ==============================================================================

class DataValidator:
    """
    Valide la qualité des données AVANT l'entraînement.
    Principe MLOps : "Garbage in, garbage out" → on arrête tôt si les données
    sont corrompues plutôt que de produire un modèle silencieusement mauvais.
    """

    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.validation_report = {}

    def validate_prices_dataframe(self, df: pd.DataFrame) -> dict:
        """Valide le DataFrame des prix WFP pour le Cameroun."""
        checks = {}

        # CHECK 1 : Colonnes obligatoires présentes
        required_cols = ['adm0_name', 'mkt_name', 'cm_name',
                         'mp_month', 'mp_year', 'mp_price']
        missing = [c for c in required_cols if c not in df.columns]
        checks['colonnes_requises'] = {
            'statut': 'PASS' if not missing else 'FAIL',
            'detail': f"Manquantes: {missing}" if missing else "OK"
        }

        # CHECK 2 : Présence de données camerounaises
        cmr_count = len(df[df['adm0_name'] == 'Cameroon'])
        checks['données_cameroun'] = {
            'statut': 'PASS' if cmr_count > 100 else 'WARN',
            'detail': f"{cmr_count} lignes pour le Cameroun"
        }

        # CHECK 3 : Pas de prix négatifs
        neg_prices = (df['mp_price'] < 0).sum()
        checks['prix_positifs'] = {
            'statut': 'PASS' if neg_prices == 0 else 'FAIL',
            'detail': f"{neg_prices} prix négatifs détectés"
        }

        # CHECK 4 : Taux de valeurs manquantes
        null_rate = df['mp_price'].isnull().mean()
        checks['valeurs_manquantes_prix'] = {
            'statut': 'PASS' if null_rate < 0.1 else 'WARN',
            'detail': f"Taux de NaN : {null_rate:.1%}"
        }

        # CHECK 5 : Plage temporelle suffisante
        if 'mp_year' in df.columns:
            year_range = df['mp_year'].max() - df['mp_year'].min()
            checks['plage_temporelle'] = {
                'statut': 'PASS' if year_range >= 3 else 'WARN',
                'detail': f"Couverture : {year_range} années"
            }

        self.validation_report['prices'] = checks
        return checks

    def print_report(self):
        """Affiche le rapport de validation de façon lisible."""
        self.logger.info("=" * 60)
        self.logger.info("RAPPORT DE VALIDATION DES DONNÉES")
        self.logger.info("=" * 60)
        for dataset, checks in self.validation_report.items():
            self.logger.info(f"\n Dataset : {dataset.upper()}")
            for check_name, result in checks.items():
                emoji = "***" if result['statut'] == 'PASS' else \
                        "## " if result['statut'] == 'WARN' else "???"
                self.logger.info(
                    f"  {emoji} {check_name:<35} [{result['statut']}] "
                    f"→ {result['detail']}"
                )
        self.logger.info("=" * 60)


# ==============================================================================
# 4. INGESTION & CHARGEMENT DES DONNÉES
# ==============================================================================

class DataIngestion:
    """
    Charge et fusionne les sources de données.
    MLOps : Chaque chargement est haché (MD5) pour détecter les changements
    de données (data drift detection basique).
    """

    def __init__(self, config: GrainDirectConfig, logger: logging.Logger):
        self.cfg    = config
        self.logger = logger

    def _compute_file_hash(self, filepath: str) -> str:
        """Calcule le hash MD5 d'un fichier pour la traçabilité."""
        if not os.path.exists(filepath):
            return "FILE_NOT_FOUND"
        with open(filepath, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()

    def load_prices(self) -> pd.DataFrame:
        """
        Charge les prix WFP et filtre sur le Cameroun.
        Source : wfp_market_food_prices.csv

         GESTION DU FORMAT RÉEL WFP :
        Le fichier WFP peut se présenter sous deux formats :
          1. Avec en-tête CSV standard (colonnes nommées)
          2. Sans en-tête : colonnes positionnelles (format brut WFP)
             Ordre: adm0_id, adm0_name, adm1_id, adm1_name, mkt_id, mkt_name,
                    cm_id, cm_name, cur_id, cur_name, pt_id, pt_name,
                    um_id, um_name, mp_month, mp_year, mp_price, mp_source

        La conversion des prix tient compte de l'unité (um_name) :
          - "90 KG" → division par 90 pour obtenir FCFA/kg
          - "KG"    → prix déjà en FCFA/kg
        """
        self.logger.info(" Chargement des prix WFP (données réelles Cameroun)...")

        file_hash = self._compute_file_hash(self.cfg.PRICES_FILE)
        self.logger.info(f"   Hash fichier : {file_hash[:12]}...")

        # Noms de colonnes officiels WFP VAM
        WFP_COLUMNS = [
            'adm0_id', 'adm0_name', 'adm1_id', 'adm1_name',
            'mkt_id',  'mkt_name',  'cm_id',   'cm_name',
            'cur_id',  'cur_name',  'pt_id',   'pt_name',
            'um_id',   'um_name',   'mp_month', 'mp_year',
            'mp_price', 'mp_source'
        ]

        try:
            # ── Tentative 1 : fichier avec en-tête standard ──────────────
            try:
                df = pd.read_csv(self.cfg.PRICES_FILE)
            except UnicodeDecodeError:
                df = pd.read_csv(self.cfg.PRICES_FILE, encoding='latin-1')

            # Détecter si les colonnes sont présentes ou si c'est un fichier brut
            has_header = 'adm0_name' in df.columns or 'cm_name' in df.columns

            if not has_header:
                # ── Tentative 2 : fichier SANS en-tête (format brut WFP) ─
                self.logger.info(
                    "    Aucun en-tête détecté → lecture en mode colonnes positionnelles WFP"
                )
                try:
                    df = pd.read_csv(
                        self.cfg.PRICES_FILE,
                        header=None,
                        names=WFP_COLUMNS[:len(df.columns)],
                    )
                except UnicodeDecodeError:
                    df = pd.read_csv(
                        self.cfg.PRICES_FILE,
                        header=None,
                        names=WFP_COLUMNS[:len(df.columns)],
                        encoding='latin-1'
                    )

            self.logger.info(f"   Colonnes disponibles : {list(df.columns)}")
            self.logger.info(f"   Lignes totales        : {len(df):,}")

            # ── Filtrage géographique : Cameroun uniquement ───────────────
            if 'adm0_name' in df.columns:
                df_cmr = df[df['adm0_name'] == self.cfg.TARGET_COUNTRY].copy()
            else:
                # Si adm0_name absent, on suppose que toutes les lignes sont Cameroun
                df_cmr = df.copy()
                df_cmr['adm0_name'] = 'Cameroon'

            self.logger.info(
                f"   Lignes Cameroun    : {len(df_cmr):,} "
                f"({len(df_cmr)/max(len(df),1):.1%} du total)"
            )

            # ── Conversion des prix : ramener tout en FCFA / KG ──────────
            df_cmr = self._normalize_price_unit(df_cmr)

            # ── Statistiques des marchés et produits détectés ─────────────
            if 'mkt_name' in df_cmr.columns:
                self.logger.info(
                    f"   Marchés distincts  : "
                    f"{df_cmr['mkt_name'].nunique()} "
                    f"({', '.join(sorted(df_cmr['mkt_name'].unique()[:5]))}...)"
                )
            if 'cm_name' in df_cmr.columns:
                self.logger.info(
                    f"   Produits distincts : "
                    f"{df_cmr['cm_name'].nunique()} "
                    f"({', '.join(sorted(df_cmr['cm_name'].unique()[:5]))}...)"
                )
            if 'mp_year' in df_cmr.columns:
                self.logger.info(
                    f"   Période           : "
                    f"{int(df_cmr['mp_year'].min())} – {int(df_cmr['mp_year'].max())}"
                )

            return df_cmr

        except FileNotFoundError:
            self.logger.error(f"??? Fichier '{self.cfg.PRICES_FILE}' introuvable.")
            self.logger.info(
                "   → Génération de données SYNTHÉTIQUES pour démonstration..."
            )
            return self._generate_synthetic_cameroon_data()

    def _normalize_price_unit(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalise les prix en FCFA/KG selon l'unité de mesure (um_name).

        Format WFP réel observé pour le Cameroun :
          - um_name = "90 KG"  → prix pour un sac de 90 kg  → diviser par 90
          - um_name = "KG"     → prix au kg                 → inchangé
          - um_name = "5 KG"   → prix pour 5 kg             → diviser par 5
        """
        if 'um_name' not in df.columns or 'mp_price' not in df.columns:
            return df

        df = df.copy()

        def extract_kg(unit_str):
            """Extrait le facteur kg depuis la chaîne d'unité."""
            if pd.isna(unit_str):
                return 1.0
            unit_str = str(unit_str).strip().upper()
            if unit_str == 'KG':
                return 1.0
            # Essayer de lire "N KG"
            try:
                parts = unit_str.split()
                if len(parts) == 2 and parts[1] == 'KG':
                    return float(parts[0])
            except (ValueError, IndexError):
                pass
            return 1.0

        divisors = df['um_name'].apply(extract_kg)
        df['mp_price_unit_orig'] = df['mp_price']   # Conserver le prix original
        df['um_name_orig']       = df['um_name']     # Conserver l'unité originale
        df['mp_price']           = df['mp_price'] / divisors
        df['um_name']            = 'KG'              # Tout est maintenant en KG

        n_converted = (divisors != 1.0).sum()
        if n_converted > 0:
            self.logger.info(
                f"     Conversion unités : {n_converted:,} prix convertis en FCFA/kg "
                f"(ex: 90 KG → /90)"
            )

        return df


    def load_crop_yields(self) -> pd.DataFrame:
        """
        Charge les rendements agricoles.
        Note : CMR absent du dataset OCDE → utilisation SSA comme proxy régional.
        """
        self.logger.info(f" Chargement des rendements agricoles...")

        try:
            df = pd.read_csv(self.cfg.CROP_FILE)

            # Filtrage : Afrique Sub-saharienne comme proxy pour le Cameroun
            df_ssa = df[df['LOCATION'] == self.cfg.PROXY_LOCATION].copy()

            if len(df_ssa) == 0:
                # Fallback : prendre l'Afrique de l'Ouest/Centrale disponible
                african_codes = ['GHA', 'NGA', 'ETH', 'MOZ']
                df_ssa = df[df['LOCATION'].isin(african_codes)].copy()
                self.logger.warning(
                    f"##  SSA absent → proxy via {african_codes}"
                )

            self.logger.info(
                f"   Lignes rendements (proxy SSA) : {len(df_ssa):,}"
            )
            return df_ssa

        except FileNotFoundError:
            self.logger.warning(f" ##  '{self.cfg.CROP_FILE}' introuvable → proxy synthétique.")
            return self._generate_synthetic_yields()

    def _generate_synthetic_cameroon_data(self) -> pd.DataFrame:
        """
        Génère des données synthétiques réalistes pour le Cameroun.
        Basé sur les tendances réelles WFP Cameroun (2010-2020).
        Utilisé uniquement si le fichier source est absent.
        """
        self.logger.info("    Génération de données synthétiques Cameroun...")

        np.random.seed(self.cfg.RANDOM_STATE)
        records = []

        markets = list(self.cfg.CAMEROON_MARKETS.keys())
        commodities = {
            "Maize":      {"base_price": 250, "volatility": 0.20},
            "Rice":       {"base_price": 450, "volatility": 0.15},
            "Sorghum":    {"base_price": 200, "volatility": 0.25},
            "Groundnuts": {"base_price": 600, "volatility": 0.30},
            "Beans":      {"base_price": 500, "volatility": 0.22},
        }

        for year in range(2010, 2023):
            for month in range(1, 13):
                for market in markets:
                    for commodity, params in commodities.items():
                        # Tendance inflation (~4% par an au Cameroun)
                        trend = params['base_price'] * (1 + 0.04) ** (year - 2010)

                        # Saisonnalité : pic en période de soudure (juil-sept)
                        seasonal_factor = 1.0
                        if month in [7, 8, 9]:
                            seasonal_factor = 1.20   # +20% en soudure
                        elif month in [10, 11, 12]:
                            seasonal_factor = 0.88   # -12% post-récolte

                        # Choc aléatoire (sécheresse, crise, etc.)
                        shock = np.random.normal(1.0, params['volatility'])

                        price = trend * seasonal_factor * shock
                        price = max(price, 50)  # Prix plancher réaliste

                        records.append({
                            'adm0_name': 'Cameroon',
                            'adm1_name': self.cfg.CAMEROON_MARKETS[market]['region'],
                            'mkt_name':  market,
                            'cm_name':   commodity,
                            'um_name':   'KG',
                            'mp_month':  month,
                            'mp_year':   year,
                            'mp_price':  round(price, 1),
                            'cur_name':  'CFA',
                        })

        df = pd.DataFrame(records)
        self.logger.info(f"   *** {len(df):,} observations synthétiques générées.")
        return df

    def _generate_synthetic_yields(self) -> pd.DataFrame:
        """Génère des rendements synthétiques proxy pour l'Afrique Sub-saharienne."""
        np.random.seed(self.cfg.RANDOM_STATE)
        records = []
        for year in range(2010, 2023):
            for crop in ['MAIZE', 'RICE', 'SORGHUM', 'WHEAT']:
                # Tendance légère d'amélioration des rendements SSA
                base = {'MAIZE': 1.8, 'RICE': 2.1, 'SORGHUM': 1.2, 'WHEAT': 1.5}
                yield_val = base[crop] * (1 + 0.02) ** (year - 2010)
                yield_val += np.random.normal(0, 0.1)
                records.append({
                    'LOCATION': 'SSA',
                    'INDICATOR': 'CROPYIELD',
                    'SUBJECT': crop,
                    'MEASURE': 'TONNE_HA',
                    'TIME': year,
                    'Value': max(yield_val, 0.5)
                })
        return pd.DataFrame(records)


# ==============================================================================
# 5. INGÉNIERIE DES CARACTÉRISTIQUES (Feature Engineering)
# ==============================================================================

class FeatureEngineer:
    """
    Transforme les données brutes en features exploitables par le modèle.

    PHILOSOPHIE "INNOVER SOBREMENT" :
    Les features les plus puissantes ici ne sont PAS des données exotiques,
    mais du bon sens agricole camerounais encodé mathématiquement :
    --> Les prix montent TOUJOURS en période de soudure (juil-sept)
    --> Les marchés du Grand Nord divergent de ceux du Sud (bimodalité des pluies)
    --> Le prix d'hier prédit celui de demain (autocorrélation forte)
    """

    def __init__(self, config: GrainDirectConfig, logger: logging.Logger):
        self.cfg    = config
        self.logger = logger
        self.label_encoders = {}

    def clean_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Nettoyage robuste des données de prix."""
        self.logger.info(" Nettoyage des données de prix...")
        n_initial = len(df)

        df = df.copy()

        # Suppression des doublons
        df.drop_duplicates(inplace=True)

        # Suppression des prix aberrants (IQR method par produit)
        df_clean_parts = []
        for commodity in df['cm_name'].unique():
            subset = df[df['cm_name'] == commodity].copy()
            Q1 = subset['mp_price'].quantile(0.05)
            Q3 = subset['mp_price'].quantile(0.95)
            IQR = Q3 - Q1
            lower = Q1 - 3 * IQR
            upper = Q3 + 3 * IQR
            subset = subset[
                (subset['mp_price'] >= lower) &
                (subset['mp_price'] <= upper) &
                (subset['mp_price'] > 0)
            ]
            df_clean_parts.append(subset)

        df = pd.concat(df_clean_parts, ignore_index=True)

        # Suppression des NaN critiques
        df.dropna(subset=['mp_price', 'mp_year', 'mp_month', 'mkt_name'], inplace=True)

        n_removed = n_initial - len(df)
        self.logger.info(
            f"   Lignes supprimées : {n_removed:,} "
            f"({n_removed/n_initial:.1%}) | Restantes : {len(df):,}"
        )
        return df

    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée les features temporelles.
        Ces features capturent les cycles agricoles camerounais.
        """
        df = df.copy()

        # --- Date pivot ---
        df['date'] = pd.to_datetime(
            df['mp_year'].astype(str) + '-' + df['mp_month'].astype(str).str.zfill(2) + '-01'
        )
        df.sort_values(['mkt_name', 'cm_name', 'date'], inplace=True)

        # --- Features temporelles de base ---
        df['annee']     = df['mp_year']
        df['mois']      = df['mp_month']
        df['trimestre'] = df['mp_month'].apply(lambda m: (m - 1) // 3 + 1)

        # --- Saisonnalité cyclique (encodage sinusoïdal pour capturer la périodicité) ---
        #   Astuce MLOps : le mois "12" et le mois "1" sont proches mais
        #    numériquement éloignés. Le sinus/cosinus résout ce problème.
        df['mois_sin'] = np.sin(2 * np.pi * df['mp_month'] / 12)
        df['mois_cos'] = np.cos(2 * np.pi * df['mp_month'] / 12)

        # --- Feature saisonnalité camerounaise (knowledge domain) ---
        df['est_soudure'] = df['mp_month'].isin(
            self.cfg.LEAN_SEASON_MONTHS
        ).astype(int)

        df['saison_cmr'] = df['mp_month'].map(self._get_saison)

        # --- Tendance temporelle linéaire (pour capturer l'inflation) ---
        min_year = df['annee'].min()
        df['annees_depuis_debut'] = df['annee'] - min_year

        return df

    def _get_saison(self, mois: int) -> str:
        """Retourne la saison agricole camerounaise pour un mois donné."""
        if mois in [12, 1, 2]:
            return 'SECHE'
        elif mois in [3, 4, 5, 6]:
            return 'PETITES_PLUIES'
        elif mois in [7]:
            return 'TRANSITION'
        else:  # 8, 9, 10, 11
            return 'GRANDES_PLUIES'

    def create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée les features de décalage temporel (lags).
        Ce sont les features les PLUS PRÉDICTIVES pour les séries temporelles
        de prix alimentaires. Le prix d'il y a 1 mois explique ~70% du prix actuel.

        Pourquoi ces lags spécifiques ?
        - Lag 1  : inertie du marché (les grossistes réajustent lentement)
        - Lag 3  : horizon de décision Grain-Direct (notre cible de prédiction)
        - Lag 6  : semi-annuel (capturer les cycles post-récolte)
        - Lag 12 : annuel (comparer à la même période l'an dernier)
        """
        df = df.copy()

        # Tri crucial AVANT le calcul des lags
        df.sort_values(['mkt_name', 'cm_name', 'date'], inplace=True)

        lags = [1, 2, 3, 6, 12]

        for lag in lags:
            col_name = f'prix_lag_{lag}m'
            df[col_name] = df.groupby(['mkt_name', 'cm_name'])['mp_price'].shift(lag)

        # --- Rolling statistics (moyennes mobiles) ---
        for window in [3, 6]:
            df[f'prix_moy_{window}m'] = (
                df.groupby(['mkt_name', 'cm_name'])['mp_price']
                .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
            )
            df[f'prix_std_{window}m'] = (
                df.groupby(['mkt_name', 'cm_name'])['mp_price']
                .transform(lambda x: x.shift(1).rolling(window, min_periods=2).std())
            )

        # --- Variation de prix (momentum) ---
        df['variation_mois_pct'] = (
            df.groupby(['mkt_name', 'cm_name'])['mp_price']
            .pct_change(periods=1) * 100
        )
        df['variation_3mois_pct'] = (
            df.groupby(['mkt_name', 'cm_name'])['mp_price']
            .pct_change(periods=3) * 100
        )

        # --- Ratio prix / moyenne annuelle (mesure de cherté relative) ---
        df['moy_annuelle_produit'] = df.groupby(
            ['cm_name', 'annee']
        )['mp_price'].transform('mean')
        df['ratio_prix_annuel'] = df['mp_price'] / df['moy_annuelle_produit'].replace(0, np.nan)

        return df

    def create_market_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée les features de marché (encodage intelligent).

         PRIORITÉ : WFP_REAL_MARKETS (marchés réels du dataset fourni)
           FALLBACK  : CAMEROON_MARKETS (marchés synthétiques)
        Les marchés non reconnus reçoivent des valeurs 'inconnu'/'autre'
        sans lever d'erreur (robustesse MLOps).
        """
        df = df.copy()

        # --- Construction du dictionnaire combiné real > synthetic ---
        combined_markets = {}
        # 1) Ajouter les marchés synthétiques (CAMEROON_MARKETS) en base
        for market, info in self.cfg.CAMEROON_MARKETS.items():
            combined_markets[market] = info
        # 2) Écraser / compléter avec les marchés réels WFP (priorité plus haute)
        for market, info in self.cfg.WFP_REAL_MARKETS.items():
            combined_markets[market] = info

        # --- Encodage du type de marché (urbain / semi-urbain / rural) ---
        market_type_map = {m: info['type'] for m, info in combined_markets.items()}
        df['type_marche'] = df['mkt_name'].map(market_type_map).fillna('inconnu')
        df['est_marche_urbain'] = (df['type_marche'] == 'urbain').astype(int)
        df['est_marche_rural']  = (df['type_marche'] == 'rural').astype(int)

        # --- Zone agro-écologique ---
        zone_map = {m: info['zone'] for m, info in combined_markets.items()}
        df['zone_agroecolo'] = df['mkt_name'].map(zone_map).fillna('autre')

        # --- Région administrative (adm1_name si disponible, sinon via mapping) ---
        if 'adm1_name' in df.columns:
            df['region_cmr'] = df['adm1_name'].fillna('inconnue')
        else:
            region_map = {m: info['region'] for m, info in combined_markets.items()}
            df['region_cmr'] = df['mkt_name'].map(region_map).fillna('inconnue')

        # --- Zone climatique nord/sud (spécifique Cameroun) ---
        # Grand Nord (sahélien + savane) vs Sud (forêt + côte + hauts-plateaux)
        nord_zones = {'sahélien', 'savane', 'plateau'}
        df['est_grand_nord'] = df['zone_agroecolo'].isin(nord_zones).astype(int)

        # --- Nombre de produits échangés sur ce marché (proxy d'activité) ---
        if 'cm_name' in df.columns:
            nb_produits_par_marche = (
                df.groupby('mkt_name')['cm_name']
                .transform('nunique')
            )
            df['nb_produits_marche'] = nb_produits_par_marche

        # --- Normalisation du nom de produit (compatibilité real + synthetic) ---
        # Créer une colonne 'cm_famille' qui regroupe les variantes (ex: les deux sorghos)
        famille_map = {}
        for famille, aliases in self.cfg.COMMODITY_ALIASES.items():
            for alias in aliases:
                famille_map[alias] = famille
        df['cm_famille'] = df['cm_name'].map(famille_map).fillna(df['cm_name'])

        # --- Encodage des variables catégorielles ---
        categorical_cols = [
            'cm_name', 'cm_famille', 'mkt_name',
            'saison_cmr', 'type_marche', 'zone_agroecolo', 'region_cmr'
        ]
        for col in categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[f'{col}_enc'] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le

        n_unknown = (df['type_marche'] == 'inconnu').sum()
        if n_unknown > 0:
            self.logger.warning(
                f"   ##  {n_unknown} lignes avec marché non référencé → 'inconnu'"
            )
        self.logger.info(
            f"   *** Features marché créées | "
            f"Marchés connus: {(df['type_marche'] != 'inconnu').sum():,} lignes"
        )
        return df

    def create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Crée la variable cible : prix dans N mois (horizon Grain-Direct).

        La logique métier : on veut prédire le prix dans 3 mois pour
        décider MAINTENANT si les agriculteurs doivent stocker ou vendre.
        """
        df = df.copy()

        horizon = self.cfg.HORIZON_MONTHS

        # Prix cible dans `horizon` mois
        df['prix_cible'] = df.groupby(['mkt_name', 'cm_name'])['mp_price'].shift(-horizon)

        # Variation en % attendue (pour la logique d'alerte)
        df['variation_cible_pct'] = (
            (df['prix_cible'] - df['mp_price']) / df['mp_price']
        ) * 100

        return df

    def build_feature_matrix(self, df_prices: pd.DataFrame,
                              df_yields: pd.DataFrame) -> pd.DataFrame:
        """
        Orchestre toute la pipeline de Feature Engineering.
        Retourne le DataFrame final prêt pour l'entraînement.
        """
        self.logger.info("  Ingénierie des caractéristiques en cours...")

        # Étape 1 : Nettoyage
        df = self.clean_prices(df_prices)

        # Étape 2 : Features temporelles
        df = self.create_temporal_features(df)

        # Étape 3 : Lags & rolling stats
        df = self.create_lag_features(df)

        # Étape 4 : Features de marché
        df = self.create_market_features(df)

        # Étape 5 : Variable cible
        df = self.create_target_variable(df)

        # Étape 6 : Fusion avec les rendements SSA (proxy)
        if df_yields is not None and len(df_yields) > 0:
            df = self._merge_yield_features(df, df_yields)

        # Étape 7 : Suppression des NaN introduits par les lags
        n_before = len(df)
        df.dropna(subset=['prix_cible', 'prix_lag_1m', 'prix_lag_3m'], inplace=True)
        n_after = len(df)
        self.logger.info(
            f"   Après suppression NaN (lags) : {n_after:,} lignes "
            f"(perdues : {n_before - n_after:,})"
        )

        self.logger.info(f"   *** Matrice de features : {df.shape}")
        return df

    def _merge_yield_features(self, df_prices: pd.DataFrame,
                               df_yields: pd.DataFrame) -> pd.DataFrame:
        """
        Joint les rendements agricoles (proxy SSA) aux données de prix.
        Le rendement de l'année précédente influence les prix actuels.
        """
        # Mapping produit WFP → code OCDE
        commodity_map = {
            'Maize':  'MAIZE',
            'Rice':   'RICE',
            'Sorghum':'SORGHUM',
            'Wheat':  'WHEAT',
        }

        df_yields_agg = df_yields.groupby(['SUBJECT', 'TIME'])['Value'].mean().reset_index()
        df_yields_agg.columns = ['crop_code', 'annee', 'rendement_ssa_t_ha']

        # Lag : rendement de l'an dernier (disponible au moment de la prédiction)
        df_yields_agg['annee'] = df_yields_agg['annee'].astype(int) + 1

        df_prices = df_prices.copy()
        df_prices['crop_code'] = df_prices['cm_name'].map(commodity_map)

        df_merged = df_prices.merge(
            df_yields_agg,
            how='left',
            left_on=['crop_code', 'annee'],
            right_on=['crop_code', 'annee']
        )
        df_merged['rendement_ssa_t_ha'].fillna(
            df_merged['rendement_ssa_t_ha'].median(), inplace=True
        )

        self.logger.info(
            f"   Fusion rendements : {df_merged['rendement_ssa_t_ha'].notna().sum():,} "
            f"observations enrichies"
        )
        return df_merged


# ==============================================================================
# 6. ENTRAÎNEMENT MULTI-MODÈLES AVEC VALIDATION CROISÉE TEMPORELLE
# ==============================================================================

class ModelTrainer:
    """
    Entraîne et compare plusieurs modèles selon les standards MLOps.

    POURQUOI PLUSIEURS MODÈLES ?
    Principe d'ensemble et de sécurité : si un modèle échoue (overfit,
    data drift), on peut basculer sur un autre. En production réelle,
    on utiliserait MLflow pour tracker chaque expérience.

    POURQUOI TimeSeriesSplit et pas KFold classique ?
    --> Les données de prix sont des séries temporelles. Un split aléatoire
      créerait une "fuite du futur" (data leakage) : le modèle verrait
      les prix de 2020 pour prédire ceux de 2018. INTERDIT en MLOps.
    """

    def __init__(self, config: GrainDirectConfig, logger: logging.Logger):
        self.cfg      = config
        self.logger   = logger
        self.models   = {}
        self.results  = {}
        self.best_model = None
        self.best_model_name = None
        self.feature_names = None

    def define_models(self) -> dict:
        """
        Définit les modèles candidats avec leurs hyperparamètres.
        Chaque modèle est encapsulé dans une Pipeline sklearn pour
        éviter les fuites de normalisation (un classique en MLOps).
        """
        models = {
            # Modèle 1 : Random Forest → robuste, interprétable, pas besoin de normalisation
            "RandomForest": Pipeline([
                ("model", RandomForestRegressor(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_split=5,
                    min_samples_leaf=3,
                    max_features='sqrt',
                    random_state=self.cfg.RANDOM_STATE,
                    n_jobs=-1
                ))
            ]),

            # Modèle 2 : Gradient Boosting → souvent le plus précis sur données tabulaires
            "GradientBoosting": Pipeline([
                ("model", GradientBoostingRegressor(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=6,
                    min_samples_split=5,
                    subsample=0.8,
                    random_state=self.cfg.RANDOM_STATE
                ))
            ]),

            # Modèle 3 : Extra Trees → plus rapide, bonne baseline
            "ExtraTrees": Pipeline([
                ("model", ExtraTreesRegressor(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_split=5,
                    random_state=self.cfg.RANDOM_STATE,
                    n_jobs=-1
                ))
            ]),

            # Modèle 4 : Ridge (linéaire régularisé) → rapide, interprétable,
            #            utile pour comparer (baseline solide)
            "Ridge": Pipeline([
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0))
            ]),
        }
        return models

    def define_features(self, df: pd.DataFrame) -> list:
        """
        Sélectionne les colonnes features pour l'entraînement.
        MLOps : feature selection explicite et traçable.
        """
        # Features temporelles
        temporal_features = [
            'annee', 'mois', 'trimestre', 'mois_sin', 'mois_cos',
            'est_soudure', 'saison_cmr_enc', 'annees_depuis_debut'
        ]

        # Features de lags (les plus importantes)
        lag_features = [
            'prix_lag_1m', 'prix_lag_2m', 'prix_lag_3m',
            'prix_lag_6m', 'prix_lag_12m',
        ]

        # Features de rolling statistics
        rolling_features = [
            'prix_moy_3m', 'prix_moy_6m',
            'prix_std_3m', 'prix_std_6m',
            'variation_mois_pct', 'variation_3mois_pct',
            'ratio_prix_annuel',
        ]

        # Features de marché
        market_features = [
            'cm_name_enc', 'mkt_name_enc',
            'est_marche_urbain', 'zone_agroecolo_enc',
        ]

        # Features de rendement (proxy SSA)
        yield_features = ['rendement_ssa_t_ha'] if 'rendement_ssa_t_ha' in df.columns else []

        all_features = (
            temporal_features + lag_features + rolling_features +
            market_features + yield_features
        )

        # Garde uniquement les colonnes qui existent réellement
        available = [f for f in all_features if f in df.columns]

        self.logger.info(f"   Features sélectionnées : {len(available)} / {len(all_features)}")
        if len(available) < len(all_features):
            missing = set(all_features) - set(available)
            self.logger.warning(f"   Features absentes : {missing}")

        return available

    def temporal_train_test_split(self, df: pd.DataFrame,
                                   features: list) -> tuple:
        """
        Découpe les données en train/test DANS L'ORDRE TEMPOREL.
        Principe fondamental : on entraîne sur le passé, on teste sur le futur.
        """
        df_sorted = df.sort_values('date')

        split_idx = int(len(df_sorted) * (1 - self.cfg.TEST_SIZE_RATIO))
        date_split = df_sorted.iloc[split_idx]['date']

        df_train = df_sorted[df_sorted['date'] < date_split]
        df_test  = df_sorted[df_sorted['date'] >= date_split]

        self.logger.info(
            f"   Split temporel : "
            f"Train [{df_sorted['date'].min().strftime('%Y-%m')} → "
            f"{df_train['date'].max().strftime('%Y-%m')}] "
            f"({len(df_train):,} obs) | "
            f"Test [{df_test['date'].min().strftime('%Y-%m')} → "
            f"{df_sorted['date'].max().strftime('%Y-%m')}] "
            f"({len(df_test):,} obs)"
        )

        # Suppression des NaN résiduels dans les features
        df_train = df_train.dropna(subset=features + ['prix_cible'])
        df_test  = df_test.dropna(subset=features + ['prix_cible'])

        X_train = df_train[features]
        y_train = df_train['prix_cible']
        X_test  = df_test[features]
        y_test  = df_test['prix_cible']

        return X_train, X_test, y_train, y_test, df_train, df_test

    def evaluate_model(self, model, X_train, y_train, X_test, y_test,
                        model_name: str) -> dict:
        """
        Évalue un modèle avec les métriques MLOps standards.
        Inclut la validation croisée temporelle pour détecter l'overfitting.
        """
        # --- Validation croisée temporelle ---
        tscv = TimeSeriesSplit(n_splits=self.cfg.N_SPLITS_CV)
        cv_mae_scores = -cross_val_score(
            model, X_train, y_train,
            cv=tscv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1
        )

        # --- Métriques sur le set de test ---
        y_pred = model.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2   = r2_score(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred) * 100

        results = {
            'model_name':      model_name,
            'mae_test':        round(mae, 2),
            'rmse_test':       round(rmse, 2),
            'r2_test':         round(r2, 4),
            'mape_test_pct':   round(mape, 2),
            'cv_mae_mean':     round(cv_mae_scores.mean(), 2),
            'cv_mae_std':      round(cv_mae_scores.std(), 2),
            # Ratio overfitting : MAE CV / MAE Train (proche de 1 = pas d'overfit)
            'cv_stability':    round(cv_mae_scores.std() / cv_mae_scores.mean(), 3),
            'timestamp':       datetime.now().isoformat(),
        }

        return results, y_pred

    def train_all_models(self, X_train, X_test, y_train, y_test) -> dict:
        """
        Entraîne tous les modèles candidats et sélectionne le meilleur.
        Critère de sélection : MAE sur le set de test (métrique métier :
        erreur moyenne en FCFA/kg, directement compréhensible par les coopératives).
        """
        self.logger.info("\n" + "="*60)
        self.logger.info("@@  ENTRAÎNEMENT MULTI-MODÈLES")
        self.logger.info("="*60)

        models_def = self.define_models()
        all_results = {}
        all_predictions = {}

        for model_name, model in models_def.items():
            self.logger.info(f"\n    Modèle : {model_name}")

            # Entraînement
            t_start = datetime.now()
            model.fit(X_train, y_train)
            t_end = datetime.now()
            training_time = (t_end - t_start).total_seconds()

            # Évaluation
            results, y_pred = self.evaluate_model(
                model, X_train, y_train, X_test, y_test, model_name
            )
            results['training_time_sec'] = round(training_time, 2)

            all_results[model_name]    = results
            all_predictions[model_name] = y_pred
            self.models[model_name]    = model

            # Affichage
            self.logger.info(
                f"      MAE Test      : {results['mae_test']:.1f} FCFA/kg"
            )
            self.logger.info(
                f"      RMSE Test     : {results['rmse_test']:.1f} FCFA/kg"
            )
            self.logger.info(
                f"      R²  Test      : {results['r2_test']:.3f}"
            )
            self.logger.info(
                f"      MAPE Test     : {results['mape_test_pct']:.1f}%"
            )
            self.logger.info(
                f"      CV-MAE        : {results['cv_mae_mean']:.1f} "
                f"± {results['cv_mae_std']:.1f} FCFA/kg"
            )
            self.logger.info(
                f"      Temps         : {results['training_time_sec']:.1f}s"
            )

        # --- Sélection du meilleur modèle (MAE le plus bas) ---
        best_name = min(all_results, key=lambda k: all_results[k]['mae_test'])
        self.best_model      = self.models[best_name]
        self.best_model_name = best_name
        self.results         = all_results

        self.logger.info("\n" + "="*60)
        self.logger.info(
            f" MEILLEUR MODÈLE : {best_name} "
            f"(MAE = {all_results[best_name]['mae_test']:.1f} FCFA/kg)"
        )
        self.logger.info("="*60)

        return all_results, all_predictions


# ==============================================================================
# 7. INTERPRÉTABILITÉ DU MODÈLE (Explainability)
# ==============================================================================

class ModelInterpreter:
    """
    Explique pourquoi le modèle fait ses prédictions.

    POURQUOI C'EST CRUCIAL POUR GRAIN-DIRECT ?
    Un agriculteur camerounais ne fera jamais confiance à une "boîte noire".
    Pour lui dire "stockez pendant 3 mois", il doit comprendre POURQUOI.
    L'interprétabilité convertit la prédiction en conseil actionnable.
    """

    def __init__(self, config: GrainDirectConfig, logger: logging.Logger):
        self.cfg    = config
        self.logger = logger

    def compute_feature_importance(self, model, X_test: pd.DataFrame,
                                   y_test: pd.Series,
                                   feature_names: list) -> pd.DataFrame:
        """
        Calcule l'importance des features par permutation.
        La permutation importance est plus fiable que l'importance par impureté
        pour les Random Forest car elle mesure l'impact réel sur les prédictions.
        """
        self.logger.info(" Calcul de l'importance des features (permutation)...")

        # Essai d'accès direct au modèle sklearn sous la Pipeline
        try:
            base_model = model.named_steps['model']
            if hasattr(base_model, 'feature_importances_'):
                importances = base_model.feature_importances_
                fi_df = pd.DataFrame({
                    'feature':    feature_names,
                    'importance': importances
                }).sort_values('importance', ascending=False)

                # Top 10 features
                self.logger.info("\n   TOP 10 FEATURES LES PLUS IMPORTANTES :")
                for i, row in fi_df.head(10).iterrows():
                    bar = "|" * int(row['importance'] * 50)
                    self.logger.info(
                        f"   {row['feature']:<30} {bar} "
                        f"({row['importance']:.3f})"
                    )
                return fi_df
        except Exception:
            pass

        # Fallback : permutation importance
        perm_result = permutation_importance(
            model, X_test, y_test, n_repeats=10,
            random_state=self.cfg.RANDOM_STATE, n_jobs=-1
        )
        fi_df = pd.DataFrame({
            'feature':    feature_names,
            'importance': perm_result.importances_mean,
            'std':        perm_result.importances_std
        }).sort_values('importance', ascending=False)

        return fi_df

    def generate_explanation(self, feature_importance_df: pd.DataFrame) -> str:
        """
        Génère une explication en langage naturel (français) pour les coopératives.
        """
        top_features = feature_importance_df.head(5)['feature'].tolist()

        explanation = """
     ════════════════════════════════════════════════════════
        POURQUOI LE MODÈLE FAIT-IL CES PRÉDICTIONS ?        
     ════════════════════════════════════════════════════════

Le modèle Grain-Direct base ses prédictions principalement sur :

"""
        feature_explanations = {
            'prix_lag_1m':         "--> Le prix du MOIS DERNIER (l'inertie du marché est forte)",
            'prix_lag_3m':         "--> Le prix il y a 3 MOIS (le cycle trimestriel)",
            'prix_lag_12m':        "--> Le prix l'ANNÉE DERNIÈRE (comparaison saisonnière)",
            'prix_moy_3m':         "--> La MOYENNE MOBILE sur 3 mois (tendance récente)",
            'prix_moy_6m':         "--> La MOYENNE MOBILE sur 6 mois (tendance de fond)",
            'mois_sin':            "--> La SAISON de l'année (cycle annuel des récoltes)",
            'mois_cos':            "--> La POSITION dans l'année agricole",
            'est_soudure':         "--> Si nous sommes en PÉRIODE DE SOUDURE (juillet-sept)",
            'annee':               "--> La TENDANCE D'INFLATION sur les années",
            'cm_name_enc':         "--> Le TYPE DE PRODUIT (maïs ≠ riz ≠ sorgho)",
            'mkt_name_enc':        "--> Le MARCHÉ CONCERNÉ (Douala ≠ Maroua)",
            'rendement_ssa_t_ha':  "--> Les RENDEMENTS RÉGIONAUX de l'an dernier (offre potentielle)",
            'variation_3mois_pct': "--> La DYNAMIQUE de prix des 3 derniers mois",
        }

        for feat in top_features:
            expl = feature_explanations.get(feat, f"→ {feat}")
            explanation += f"  • {feat:<30} {expl}\n"

        explanation += """
INTERPRÉTATION POUR LA COOPÉRATIVE :
  Si le modèle dit "les prix monteront", c'est principalement parce que :
  1. Les prix actuels sont déjà en hausse depuis 1-3 mois (momentum)
  2. Nous approchons d'une période de soudure historiquement chère
  3. Les rendements régionaux de l'an dernier étaient faibles (offre réduite)
"""
        return explanation


# ==============================================================================
# 8. LOGIQUE MÉTIER GRAIN-DIRECT (Alertes & Recommandations)
# ==============================================================================

class GrainDirectAdvisor:
    """
    Convertit les prédictions du modèle en recommandations concrètes
    pour les agriculteurs et coopératives camerounaises.

    C'est le CŒUR de la valeur ajoutée de Grain-Direct :
    transformer un chiffre en décision de vie quotidienne.
    """

    def __init__(self, config: GrainDirectConfig, logger: logging.Logger):
        self.cfg    = config
        self.logger = logger

    def generate_alert(self, commodity: str, market: str,
                        current_price: float, predicted_price: float,
                        prediction_date: str) -> dict:
        """
        Génère une alerte Grain-Direct pour un produit/marché donné.

        Niveaux d'alerte :
        🟢 VERT  : Vendez maintenant (prix prédit en baisse)
        🟡 JAUNE : Attendez (variation faible, incertitude)
        🔴 ROUGE : STOCKEZ ! (prix prédit en forte hausse)
        """
        if current_price <= 0:
            return {'statut': 'DONNÉES_INSUFFISANTES'}

        variation_pct = ((predicted_price - current_price) / current_price) * 100
        gain_potentiel_kg = predicted_price - current_price

        # Logique de décision
        if variation_pct >= self.cfg.ALERT_THRESHOLD_PCT:
            niveau = "🔴 ROUGE"
            action = "STOCKEZ MAINTENANT"
            conseil = (
                f"Conservez votre {commodity} dans le grenier communautaire. "
                f"Les prix devraient augmenter de +{variation_pct:.0f}% "
                f"d'ici {self.cfg.HORIZON_MONTHS} mois. "
                f"Gain potentiel : +{gain_potentiel_kg:.0f} FCFA/kg."
            )
            duree_stock = f"{self.cfg.MIN_STOCK_MONTHS} à {self.cfg.HORIZON_MONTHS} mois"

        elif variation_pct <= -self.cfg.ALERT_THRESHOLD_PCT:
            niveau = "🟢 VERT"
            action = "VENDEZ MAINTENANT"
            conseil = (
                f"C'est le bon moment pour vendre votre {commodity}. "
                f"Les prix risquent de baisser de {abs(variation_pct):.0f}% "
                f"dans {self.cfg.HORIZON_MONTHS} mois. "
                f"Ne tardez pas."
            )
            duree_stock = "0 mois (vente immédiate conseillée)"

        else:
            niveau = "🟡 JAUNE"
            action = "ATTENDEZ ET OBSERVEZ"
            conseil = (
                f"La variation prévue ({variation_pct:+.1f}%) est faible "
                f"pour {commodity} à {market}. "
                f"Diversifiez votre stratégie : vendez 50% maintenant, "
                f"stockez 50% pendant {self.cfg.MIN_STOCK_MONTHS} mois."
            )
            duree_stock = f"{self.cfg.MIN_STOCK_MONTHS} mois (partiel)"

        alert = {
            'produit':              commodity,
            'marche':               market,
            'date_alerte':          datetime.now().strftime('%Y-%m-%d'),
            'date_prediction':      prediction_date,
            'prix_actuel_fcfa_kg':  round(current_price, 0),
            'prix_predit_fcfa_kg':  round(predicted_price, 0),
            'variation_pct':        round(variation_pct, 1),
            'gain_potentiel_fcfa':  round(gain_potentiel_kg, 0),
            'niveau_alerte':        niveau,
            'action_recommandee':   action,
            'conseil_detaille':     conseil,
            'duree_stockage':       duree_stock,
            'horizon_prediction':   f"{self.cfg.HORIZON_MONTHS} mois",
            'confiance_modele':     "HAUTE" if abs(variation_pct) > 20 else "MOYENNE",
        }

        return alert

    def generate_cooperative_report(self, alerts: list,
                                     model_results: dict) -> str:
        """
        Génère le rapport complet pour la coopérative / le radio rurale.
        Format conçu pour être lu par SMS (court) ou affiché en PDF (détaillé).
        """
        now = datetime.now().strftime('%d/%m/%Y à %Hh%M')
        best_model = min(model_results, key=lambda k: model_results[k]['mae_test'])
        best_mae   = model_results[best_model]['mae_test']
        best_mape  = model_results[best_model]['mape_test_pct']

        report = f"""
     ═══════════════════════════════════════════════════════════════
            RAPPORT GRAIN-DIRECT CAMEROUN                        
           Intelligence Agricole pour la Résilience Communautaire      
    ════════════════════════════════════════════════════════════════
  Généré le : {now}
  Horizon   : {self.cfg.HORIZON_MONTHS} mois
  Modèle    : {best_model}
  Précision : ±{best_mae:.0f} FCFA/kg (erreur moy.) | {best_mape:.1f}% MAPE

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                    ALERTES DU JOUR
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
        # Tri par niveau d'urgence (ROUGE en premier)
        urgency_order = {"🔴 ROUGE": 0, "🟡 JAUNE": 1, "🟢 VERT": 2}
        alerts_sorted = sorted(
            alerts,
            key=lambda a: urgency_order.get(a.get('niveau_alerte', ''), 9)
        )

        for alert in alerts_sorted:
            if 'conseil_detaille' not in alert:
                continue
            report += f"""
  {alert['niveau_alerte']} | {alert['produit']} @ {alert['marche']}
  ─────────────────────────────────────────────────────────
  Prix actuel  : {alert['prix_actuel_fcfa_kg']:>8,.0f} FCFA/kg
  Prix prédit  : {alert['prix_predit_fcfa_kg']:>8,.0f} FCFA/kg  (dans {alert['horizon_prediction']})
  Variation    : {alert['variation_pct']:>+7.1f}%
  DÉCISION     : {alert['action_recommandee']}
  Conseil      : {alert['conseil_detaille']}
  Stockage     : {alert['duree_stockage']}
"""

        report += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  PERFORMANCE DU MODÈLE IA
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        for name, res in model_results.items():
            marker = " ← SÉLECTIONNÉ" if name == best_model else ""
            report += (
                f"  {name:<20} MAE={res['mae_test']:>6.0f} FCFA | "
                f"R²={res['r2_test']:.3f} | "
                f"MAPE={res['mape_test_pct']:.1f}%{marker}\n"
            )

        report += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  ##  AVERTISSEMENT : Ces prédictions sont des outils d'aide à la
  décision, pas des certitudes. Consultez aussi les anciens du
  village et vos propres observations du terrain.
  Grain-Direct — Innover sobrement pour le Cameroun
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
        return report


# ==============================================================================
# 9. VISUALISATIONS PROFESSIONNELLES
# ==============================================================================

class Visualizer:
    """Génère les graphiques du rapport Grain-Direct."""

    def __init__(self, config: GrainDirectConfig, logger: logging.Logger):
        self.cfg    = config
        self.logger = logger
        plt.style.use('seaborn-v0_8-whitegrid')
        self.colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12', '#9b59b6']

    def plot_price_history(self, df: pd.DataFrame, output_path: str):
        """Évolution des prix par produit et marché clé."""
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(
            'Évolution des Prix Alimentaires au Cameroun\n(Données WFP)',
            fontsize=14, fontweight='bold', y=1.02
        )

        # Top 4 produits les plus représentés
        top_commodities = df['cm_name'].value_counts().head(4).index.tolist()

        for idx, (commodity, ax) in enumerate(zip(top_commodities, axes.flatten())):
            df_c = df[df['cm_name'] == commodity].copy()

            # Moyenne mensuelle sur tous les marchés
            df_monthly = df_c.groupby(['mp_year', 'mp_month'])['mp_price'].mean().reset_index()
            df_monthly['date'] = pd.to_datetime(
                df_monthly['mp_year'].astype(str) + '-' +
                df_monthly['mp_month'].astype(str).str.zfill(2) + '-01'
            )
            df_monthly.sort_values('date', inplace=True)

            ax.plot(df_monthly['date'], df_monthly['mp_price'],
                    color=self.colors[idx], linewidth=1.5, alpha=0.8)

            # Zones de soudure (juil-sept)
            for year in df_monthly['date'].dt.year.unique():
                soudure_start = pd.Timestamp(f"{year}-07-01")
                soudure_end   = pd.Timestamp(f"{year}-09-30")
                ax.axvspan(soudure_start, soudure_end,
                           alpha=0.1, color='red', label='Soudure' if year == df_monthly['date'].dt.year.min() else "")

            ax.set_title(f'{commodity}', fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel('Prix (FCFA/kg)')
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            ax.xaxis.set_major_locator(mdates.YearLocator(2))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.info(f"    Graphique sauvegardé : {output_path}")

    def plot_model_comparison(self, results: dict, output_path: str):
        """Comparaison des métriques de tous les modèles."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle('Comparaison des Modèles — Grain-Direct',
                     fontsize=13, fontweight='bold')

        models_names = list(results.keys())
        metrics = {
            'MAE (FCFA/kg)': [results[m]['mae_test'] for m in models_names],
            'MAPE (%)':      [results[m]['mape_test_pct'] for m in models_names],
            'R² Score':      [results[m]['r2_test'] for m in models_names],
        }

        best_model = min(results, key=lambda k: results[k]['mae_test'])

        for ax, (metric_name, values) in zip(axes, metrics.items()):
            colors_bar = [
                '#2ecc71' if m == best_model else '#95a5a6'
                for m in models_names
            ]
            bars = ax.bar(models_names, values, color=colors_bar, edgecolor='white')

            for bar, val in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.,
                    bar.get_height() + max(values) * 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=9
                )

            ax.set_title(metric_name, fontweight='bold')
            ax.set_xticklabels(models_names, rotation=20, ha='right')
            ax.set_xlabel('')

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.info(f"    Graphique sauvegardé : {output_path}")

    def plot_feature_importance(self, fi_df: pd.DataFrame, output_path: str):
        """Importance des features (top 15)."""
        fig, ax = plt.subplots(figsize=(10, 7))

        top_fi = fi_df.head(15)
        colors_fi = plt.cm.RdYlGn(
            np.linspace(0.3, 0.9, len(top_fi))[::-1]
        )

        bars = ax.barh(top_fi['feature'], top_fi['importance'],
                       color=colors_fi, edgecolor='white')

        ax.set_xlabel('Importance relative', fontsize=11)
        ax.set_title(
            'Top 15 Features — Modèle Grain-Direct\n'
            '(Plus la barre est longue, plus la feature explique les prix)',
            fontsize=12, fontweight='bold'
        )
        ax.invert_yaxis()

        for bar, val in zip(bars, top_fi['importance']):
            ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                    f'{val:.3f}', va='center', fontsize=9)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.info(f"    Graphique sauvegardé : {output_path}")

    def plot_predictions_vs_actual(self, y_test: pd.Series,
                                    y_pred: np.ndarray,
                                    model_name: str, output_path: str):
        """Valeurs prédites vs réelles."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(
            f'Qualité des Prédictions — {model_name}',
            fontsize=12, fontweight='bold'
        )

        # Scatter : prédit vs réel
        ax = axes[0]
        ax.scatter(y_test, y_pred, alpha=0.4, color='#3498db', s=10)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val],
                'r--', lw=1.5, label='Prédiction parfaite')
        ax.set_xlabel('Prix réel (FCFA/kg)')
        ax.set_ylabel('Prix prédit (FCFA/kg)')
        ax.set_title('Prédit vs Réel')
        ax.legend()

        # Distribution des résidus
        ax2 = axes[1]
        residuals = y_pred - y_test.values
        ax2.hist(residuals, bins=50, color='#e74c3c', alpha=0.7, edgecolor='white')
        ax2.axvline(0, color='black', lw=1.5, linestyle='--')
        ax2.axvline(residuals.mean(), color='red', lw=1.5,
                    label=f'Moyenne : {residuals.mean():.1f}')
        ax2.set_xlabel('Résidu (FCFA/kg)')
        ax2.set_ylabel('Fréquence')
        ax2.set_title('Distribution des Erreurs de Prédiction')
        ax2.legend()

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        self.logger.info(f"    Graphique sauvegardé : {output_path}")


# ==============================================================================
# 10. SERIALISATION DU MODÈLE (MLOps : Model Registry basique)
# ==============================================================================

class ModelRegistry:
    """
    Sauvegarde et charge les modèles entraînés.
    En production, on utiliserait MLflow Model Registry ou DVC.
    Ici, on implémente une version sobre et opérationnelle.
    """

    def __init__(self, config: GrainDirectConfig, logger: logging.Logger):
        self.cfg    = config
        self.logger = logger
        self.cfg.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    def save_model(self, model, model_name: str, results: dict,
                   feature_names: list, label_encoders: dict):
        """Sauvegarde le modèle + métadonnées."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path    = self.cfg.MODEL_DIR / f"{model_name}_{timestamp}.joblib"
        metadata_path = self.cfg.MODEL_DIR / f"{model_name}_{timestamp}_metadata.json"

        # Sauvegarder le modèle (via joblib, plus efficace que pickle pour sklearn)
        artifact = {
            'model':          model,
            'feature_names':  feature_names,
            'label_encoders': label_encoders,
            'config': {
                'horizon_months':       self.cfg.HORIZON_MONTHS,
                'alert_threshold_pct':  self.cfg.ALERT_THRESHOLD_PCT,
                'target_country':       self.cfg.TARGET_COUNTRY,
            }
        }
        joblib.dump(artifact, model_path, compress=3)

        # Sauvegarder les métadonnées en JSON (lisible par humains)
        metadata = {
            'model_name':      model_name,
            'timestamp':       timestamp,
            'performance':     results,
            'feature_names':   feature_names,
            'artifact_path':   str(model_path),
            'grain_direct_version': '1.0.0',
        }
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        self.logger.info(f"    Modèle sauvegardé : {model_path.name}")
        self.logger.info(f"    Métadonnées : {metadata_path.name}")
        return str(model_path)

    def load_model(self, model_path: str) -> dict:
        """Charge un modèle depuis le registre."""
        artifact = joblib.load(model_path)
        self.logger.info(f"   *** Modèle chargé depuis : {model_path}")
        return artifact


# ==============================================================================
# 11. PIPELINE PRINCIPALE — ORCHESTRATEUR
# ==============================================================================

def run_grain_direct_pipeline(
    prices_file:  str = "wfp_market_food_prices.csv",
    crop_file:    str = "crop_production.csv",
    output_dir:   str = "grain_direct_outputs"
) -> dict:
    """
    Orchestre l'ensemble du pipeline MLOps Grain-Direct.

    Paramètres :
    ─────────────
    prices_file  : Chemin vers le CSV des prix WFP
    crop_file    : Chemin vers le CSV des rendements agricoles
    output_dir   : Répertoire de sortie pour les rapports et modèles

    Retourne :
    ──────────
    Dictionnaire contenant les résultats, alertes, et chemins des artefacts.
    """

    # ── Configuration ──────────────────────────────────────────────────────────
    config = GrainDirectConfig()
    config.PRICES_FILE = prices_file
    config.CROP_FILE   = crop_file
    config.OUTPUT_DIR  = Path(output_dir)
    config.MODEL_DIR   = config.OUTPUT_DIR / "models"
    config.REPORT_DIR  = config.OUTPUT_DIR / "reports"
    config.ARTIFACT_DIR = config.OUTPUT_DIR / "artifacts"

    # Création des répertoires de sortie
    for d in [config.MODEL_DIR, config.REPORT_DIR, config.ARTIFACT_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Logger ─────────────────────────────────────────────────────────────────
    logger = setup_logger("GrainDirect")
    logger.info("=" * 70)
    logger.info("  🌽 GRAIN-DIRECT CAMEROUN — Pipeline MLOps")
    logger.info(f"  Démarrage : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    # ── Étape 1 : Ingestion des données ────────────────────────────────────────
    logger.info("\n ÉTAPE 1 : INGESTION DES DONNÉES")
    ingestion   = DataIngestion(config, logger)
    df_prices   = ingestion.load_prices()
    df_yields   = ingestion.load_crop_yields()

    # ── Étape 2 : Validation des données ───────────────────────────────────────
    logger.info("\n ÉTAPE 2 : VALIDATION DES DONNÉES")
    validator   = DataValidator(logger)
    checks      = validator.validate_prices_dataframe(df_prices)
    validator.print_report()

    # Arrêt si validation critique échoue
    failed_checks = [k for k, v in checks.items() if v['statut'] == 'FAIL']
    if failed_checks:
        logger.error(f"??? Validation échouée sur : {failed_checks}")
        logger.error("   Pipeline arrêtée. Corrigez les données sources.")
        return {'statut': 'ECHEC_VALIDATION', 'details': failed_checks}

    # ── Étape 3 : Feature Engineering ──────────────────────────────────────────
    logger.info("\n ÉTAPE 3 : INGÉNIERIE DES CARACTÉRISTIQUES")
    engineer    = FeatureEngineer(config, logger)
    df_features = engineer.build_feature_matrix(df_prices, df_yields)

    # ── Étape 4 : Préparation Train/Test ───────────────────────────────────────
    logger.info("\n ÉTAPE 4 : SPLIT TEMPOREL TRAIN/TEST")
    trainer     = ModelTrainer(config, logger)
    features    = trainer.define_features(df_features)
    trainer.feature_names = features

    X_train, X_test, y_train, y_test, df_train, df_test = \
        trainer.temporal_train_test_split(df_features, features)

    logger.info(f"   X_train : {X_train.shape} | X_test : {X_test.shape}")
    logger.info(f"   Features : {features}")

    # ── Étape 5 : Entraînement des modèles ─────────────────────────────────────
    logger.info("\n ÉTAPE 5 : ENTRAÎNEMENT MULTI-MODÈLES")
    all_results, all_predictions = trainer.train_all_models(
        X_train, X_test, y_train, y_test
    )

    best_pred = all_predictions[trainer.best_model_name]

    # ── Étape 6 : Interprétabilité ──────────────────────────────────────────────
    logger.info("\n ÉTAPE 6 : INTERPRÉTABILITÉ DU MODÈLE")
    interpreter  = ModelInterpreter(config, logger)
    fi_df        = interpreter.compute_feature_importance(
        trainer.best_model, X_test, y_test, features
    )
    explanation  = interpreter.generate_explanation(fi_df)
    logger.info(explanation)

    # ── Étape 7 : Visualisations ────────────────────────────────────────────────
    logger.info("\n ÉTAPE 7 : GÉNÉRATION DES VISUALISATIONS")
    viz = Visualizer(config, logger)

    viz.plot_price_history(
        df_features,
        str(config.ARTIFACT_DIR / "01_historique_prix.png")
    )
    viz.plot_model_comparison(
        all_results,
        str(config.ARTIFACT_DIR / "02_comparaison_modeles.png")
    )
    viz.plot_feature_importance(
        fi_df,
        str(config.ARTIFACT_DIR / "03_importance_features.png")
    )
    viz.plot_predictions_vs_actual(
        y_test, best_pred, trainer.best_model_name,
        str(config.ARTIFACT_DIR / "04_predictions_vs_reel.png")
    )

    # ── Étape 8 : Alertes Grain-Direct ─────────────────────────────────────────
    logger.info("\n ÉTAPE 8 : GÉNÉRATION DES ALERTES GRAIN-DIRECT")
    advisor  = GrainDirectAdvisor(config, logger)
    alerts   = []

    # Générer des alertes pour les dernières données disponibles
    latest_date = df_features['date'].max()
    df_latest   = df_features[df_features['date'] == latest_date]

    # Filtrer sur les produits cibles
    target_products = config.TARGET_COMMODITIES

    for _, row in df_latest.iterrows():
        if row['cm_name'] not in target_products:
            continue
        if pd.isna(row['mp_price']) or row['mp_price'] <= 0:
            continue

        # Prédiction pour cette ligne
        feat_values = row[features].values.reshape(1, -1)
        feat_df     = pd.DataFrame(feat_values, columns=features)

        try:
            predicted_price = trainer.best_model.predict(feat_df)[0]
            predicted_price = max(predicted_price, 50)  # Prix plancher

            prediction_date = (latest_date + pd.DateOffset(months=config.HORIZON_MONTHS))
            alert = advisor.generate_alert(
                commodity       = row['cm_name'],
                market          = row.get('mkt_name', 'Cameroun'),
                current_price   = row['mp_price'],
                predicted_price = predicted_price,
                prediction_date = prediction_date.strftime('%Y-%m')
            )
            alerts.append(alert)

        except Exception as e:
            logger.warning(f"   ##  Erreur prédiction {row['cm_name']}: {e}")

    logger.info(f"   {len(alerts)} alertes générées pour {len(df_latest)} observations récentes")

    # ── Étape 9 : Rapport de décision ──────────────────────────────────────────
    logger.info("\n ÉTAPE 9 : RAPPORT FINAL GRAIN-DIRECT")
    report_text = advisor.generate_cooperative_report(alerts, all_results)
    logger.info(report_text)

    report_path = config.REPORT_DIR / "grain_direct_rapport.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    logger.info(f"    Rapport sauvegardé : {report_path}")

    # Export CSV des alertes
    if alerts:
        alerts_df   = pd.DataFrame(alerts)
        alerts_path = config.REPORT_DIR / "alertes_grain_direct.csv"
        alerts_df.to_csv(alerts_path, index=False, encoding='utf-8-sig')
        logger.info(f"    Alertes CSV : {alerts_path}")

    # Export CSV des résultats modèles
    results_df   = pd.DataFrame(all_results).T
    results_path = config.REPORT_DIR / "resultats_modeles.csv"
    results_df.to_csv(results_path, index=True, encoding='utf-8-sig')

    # Export des features importantes
    fi_path = config.REPORT_DIR / "importance_features.csv"
    fi_df.to_csv(fi_path, index=False, encoding='utf-8-sig')

    # ── Étape 10 : Sauvegarde du modèle ────────────────────────────────────────
    logger.info("\n📌 ÉTAPE 10 : SAUVEGARDE DU MODÈLE (Model Registry)")
    registry   = ModelRegistry(config, logger)
    model_path = registry.save_model(
        model          = trainer.best_model,
        model_name     = trainer.best_model_name,
        results        = all_results[trainer.best_model_name],
        feature_names  = features,
        label_encoders = engineer.label_encoders,
    )

    # ── Résumé final ─────────────────────────────────────────────────────────
    best_res = all_results[trainer.best_model_name]
    logger.info("\n" + "=" * 70)
    logger.info("  *** PIPELINE GRAIN-DIRECT TERMINÉE AVEC SUCCÈS")
    logger.info("=" * 70)
    logger.info(f"  Meilleur modèle : {trainer.best_model_name}")
    logger.info(f"  MAE            : ±{best_res['mae_test']:.0f} FCFA/kg")
    logger.info(f"  R²             : {best_res['r2_test']:.3f}")
    logger.info(f"  MAPE           : {best_res['mape_test_pct']:.1f}%")
    logger.info(f"  Alertes        : {len(alerts)} générées")
    logger.info(f"  Artefacts      : {config.OUTPUT_DIR}/")
    logger.info("=" * 70)

    return {
        'statut':           'SUCCES',
        'meilleur_modele':  trainer.best_model_name,
        'performances':     all_results,
        'alertes':          alerts[:5],  # 5 premières alertes dans le retour
        'model_path':       model_path,
        'rapport_path':     str(report_path),
        'feature_names':    features,
        'n_observations':   len(df_features),
    }


# ==============================================================================
# 12. POINT D'ENTRÉE — UTILISATION SIMPLE
# ==============================================================================

if __name__ == "__main__":
    """
    Point d'entrée principal.

    UTILISATION :
    ─────────────
    # Option 1 : avec vos fichiers réels
    python grain_direct_cameroun_mlops.py

    # Option 2 : depuis un notebook ou script Python
    from grain_direct_cameroun_mlops import run_grain_direct_pipeline
    results = run_grain_direct_pipeline(
        prices_file = "wfp_market_food_prices.csv",
        crop_file   = "crop_production.csv",
        output_dir  = "mes_resultats"
    )

    STRUCTURE DES FICHIERS GÉNÉRÉS :
    ─────────────────────────────────
    grain_direct_outputs/
    ├── models/
    │   ├── RandomForest_20240101_120000.joblib      ← Modèle sérialisé
    │   └── RandomForest_20240101_120000_metadata.json
    ├── reports/
    │   ├── grain_direct_rapport.txt                 ← Rapport lisible
    │   ├── alertes_grain_direct.csv                 ← Alertes exportables
    │   ├── resultats_modeles.csv                    ← Comparaison des modèles
    │   └── importance_features.csv                  ← Feature importance
    └── artifacts/
        ├── 01_historique_prix.png                   ← Évolution des prix
        ├── 02_comparaison_modeles.png               ← Benchmark des modèles
        ├── 03_importance_features.png               ← Features clés
        └── 04_predictions_vs_reel.png               ← Qualité des prédictions

    INTÉGRATION API (étape suivante recommandée) :
    ───────────────────────────────────────────────
    # Charger le modèle en production :
    import joblib
    artifact = joblib.load("grain_direct_outputs/models/RandomForest_XXX.joblib")
    model    = artifact['model']
    # Prédire pour un marché/produit spécifique :
    # model.predict(X_new)
    """

    # Lancement du pipeline complet
    results = run_grain_direct_pipeline(
        prices_file = "wfp_market_food_prices.csv",
        crop_file   = "crop_production.csv",
        output_dir  = "grain_direct_outputs"
    )

    # Affichage du résumé JSON (utile pour les APIs)
    print("\n" + "="*50)
    print("RÉSUMÉ JSON (pour intégration API) :")
    print("="*50)
    summary = {k: v for k, v in results.items() if k != 'alertes'}
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
