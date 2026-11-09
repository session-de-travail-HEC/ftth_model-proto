#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
modele1_cinetique_bunching_proxy95.py
=====================================
MODÈLE 1 — Cinétique de Déploiement par Tranches de Couverture et « Bunching »
au Seuil Réglementaire de 95 % (Évaluation du Remède Tarifaire Zone B — Orange OI vs Autres OI).

Architecture & Garde-fous Anti-OOM :
------------------------------------
1. Exploite directement les fichiers Parquet générés par `reconstruct_proxy95.py` dans
   `data/processed_parquet/step_proxy95/` :
   - `communes_proxy95_vitesse_orange.parquet` (~34 919 communes, panel officiel 2025_T2 -> 2026_T1)
   - `zapm_proxy95_abc.parquet` (~98 272 ZAPM)
   - `batiments_proxy95_abc.parquet` (~26,11 M de bâtiments, utilisé uniquement via un GROUP BY
     léger `(code_insee, t_raccordable)` produisant ~350 000 lignes en < 25 Mo de RAM).
2. Aucun `COUNT(DISTINCT)` en mémoire sur les 26 M de bâtiments ; connexion DuckDB adossée
   au disque (`duckdb_tmp/modele1_work.duckdb`) avec `threads=2` et `preserve_insertion_order=false`.
3. Calcule les 4 familles d'indicateurs du Modèle 1 :
   - Indicateur 1 : Cinétique par tranches fines de raccordabilité ([0;80%[, [80;85%[, [85;90%[,
     [90;92.5%[, [92.5;95%[, [95;97.5%[, [97.5;100%]) — Vitesse brute (pts/trimestre) et
     Vitesse relative de résorption du solde (taux de hasard sur les locaux restants).
   - Indicateur 2 : Ratio de Rupture de Vitesse Post-95 % (RRV_95) chez Orange OI vs Autres OI
     (groupe de contrôle ne percevant pas la rente cuivre de Zone B).
   - Indicateur 3 : Estimateur de « Bunching » de Kleven (2016) au seuil de 95 % (polynôme
     contrefactuel de degré 5 + contrefactuel empirique Autres OI, masse excédentaire dans
     [95,0 % ; 96,5 %], erreur-type et p-value par Bootstrap à 500 réplications).
   - Indicateur 4 : Modèle économétrique de Doubles Différences (DiD) et Régression avec
     Rupture de Pente (RKD) autour du seuil de 95 % + Matrice de stagnation trimestrielle.
4. Génère :
   - Un classeur Excel multi-onglets : `data/outputs_excel/Modele1_Cinetique_Bunching_Proxy95_Orange.xlsx`
   - 4 graphiques haute résolution dans `data/outputs_excel/figures_modele1/`
   - Les tables Parquet intermédiaires dans `data/processed_parquet/step_modele1_proxy95/`
"""

from __future__ import annotations

import argparse
import gc
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Optional

import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf


# =============================================================================
# 1. UTILITAIRES DE CHEMINS ET CONNEXION DUCKDB ANTI-OOM
# =============================================================================

def trouver_racine(start: Optional[Path] = None) -> Path:
    """Retrouve automatiquement la racine du dépôt ftth_model."""
    ici = (start or Path.cwd()).resolve()
    for candidat in [ici, *ici.parents]:
        if (candidat / "requirements.txt").is_file() and (candidat / "src" / "ftth").is_dir():
            return candidat
        if (candidat / "data" / "processed_parquet").is_dir():
            return candidat
    return ici


def _ouvrir_duckdb_securise(base_dir: Path, memory: str = "6GB", threads: int = 2) -> tuple[duckdb.DuckDBPyConnection, Path]:
    """Ouvre une connexion DuckDB sur disque avec verrous anti-OOM."""
    tmp_dir = base_dir / "duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    db_file = tmp_dir / "modele1_work.duckdb"
    for suffix in ("", ".wal", ".tmp"):
        p = Path(str(db_file) + suffix)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass

    safe_threads = max(1, min(int(threads), 2))
    con = duckdb.connect(database=str(db_file))
    con.execute(f"PRAGMA memory_limit='{memory}';")
    con.execute(f"PRAGMA threads={safe_threads};")
    con.execute(f"PRAGMA temp_directory='{tmp_dir.as_posix()}';")
    con.execute("PRAGMA preserve_insertion_order=false;")
    try:
        con.execute("SET max_temp_directory_size='150GB';")
    except Exception:
        pass
    return con, db_file


def _fermer_duckdb_securise(con: duckdb.DuckDBPyConnection, db_file: Path) -> None:
    """Ferme DuckDB et nettoie les fichiers temporaires."""
    try:
        con.close()
    except Exception:
        pass
    for suffix in ("", ".wal", ".tmp"):
        p = Path(str(db_file) + suffix)
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
    gc.collect()


# =============================================================================
# 2. CONSTRUCTION DES PANELS COMMUNAUX (PANEL COURT OFFICIEL & PANEL LONG 33T)
# =============================================================================

TRANCHES_LABELS = [
    "01_[0% ; 80%[",
    "02_[80% ; 85%[",
    "03_[85% ; 90%[",
    "04_[90% ; 92.5%[_Pré-Seuil",
    "05_[92.5% ; 95%[_Aspiration_Seuil",
    "06_[95% ; 97.5%[_Plateau_Post95",
    "07_[97.5% ; 100%]_Complétude",
]


def assigner_tranche_couverture(s: pd.Series) -> pd.Series:
    """Découpe un taux de couverture FttH (0.0 à 1.0) selon les 7 bandes réglementaires du Modèle 1."""
    bins = [-np.inf, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, np.inf]
    return pd.cut(s, bins=bins, right=False, labels=TRANCHES_LABELS)


def extraire_panel_historique_33t_sans_oom(
    base_dir: Path,
    imb_proxy95_parquet: Path,
    communes_eval_parquet: Path,
    out_panel_33t_parquet: Path,
    memory: str = "6GB",
    threads: int = 2,
    t_max: int = 33,
    force: bool = False,
) -> Path:
    """
    Construit la trajectoire historique sur 33 trimestres (t=1..33) de chaque commune
    à partir de `batiments_proxy95_abc.parquet` SANS AUCUN RISQUE D'OOM :
    On agrège simplement par `(code_insee, t_raccordable)` (~350 000 lignes en sortie),
    puis on calcule le cumul des locaux raccordables trimestre par trimestre.
    """
    if out_panel_33t_parquet.is_file() and out_panel_33t_parquet.stat().st_size > 1_000_000 and not force:
        print(
            f"[Modèle 1 - Panel 33T] DEJA PRESENT : {out_panel_33t_parquet.name} "
            f"({out_panel_33t_parquet.stat().st_size / 1e6:.1f} Mo) — réutilisation directe.",
            flush=True,
        )
        return out_panel_33t_parquet

    t0 = time.perf_counter()
    print("[Modèle 1 - Panel 33T] Agrégation légère (code_insee x trimestre) sur batiments_proxy95_abc.parquet...", flush=True)
    con, db_file = _ouvrir_duckdb_securise(base_dir, memory=memory, threads=threads)
    try:
        query_panel_33t = f"""
            WITH flux_trim AS (
                SELECT
                    code_insee,
                    t_raccordable,
                    SUM(nb_locaux) AS loc_nouveaux,
                    COUNT(*) AS bat_nouveaux,
                    SUM(CASE WHEN is_orange_oi = 1 THEN nb_locaux ELSE 0 END) AS loc_orange
                FROM read_parquet('{imb_proxy95_parquet.as_posix()}')
                WHERE code_insee IS NOT NULL
                GROUP BY code_insee, t_raccordable
            ),
            totaux_com AS (
                SELECT
                    code_insee,
                    SUM(loc_nouveaux) AS total_locaux_ipe,
                    SUM(bat_nouveaux) AS total_bat_ipe,
                    SUM(loc_orange) * 1.0 / NULLIF(SUM(loc_nouveaux), 0) AS part_orange_oi,
                    MIN(CASE WHEN t_raccordable <= {t_max} THEN t_raccordable END) AS t0_premier_racc_commune
                FROM flux_trim
                GROUP BY code_insee
            ),
            grille AS (
                SELECT
                    t.code_insee,
                    t.total_locaux_ipe,
                    t.part_orange_oi,
                    t.t0_premier_racc_commune,
                    q.trimestre
                FROM totaux_com t
                CROSS JOIN (SELECT UNNEST(GENERATE_SERIES(1, {t_max})) AS trimestre) q
                WHERE t.total_locaux_ipe >= 20
            ),
            cumul_cte AS (
                SELECT
                    g.code_insee,
                    g.trimestre,
                    g.total_locaux_ipe,
                    g.part_orange_oi,
                    g.t0_premier_racc_commune,
                    COALESCE(f.loc_nouveaux, 0) AS delta_locaux_racc_t,
                    SUM(COALESCE(f.loc_nouveaux, 0)) OVER (
                        PARTITION BY g.code_insee
                        ORDER BY g.trimestre
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS cum_locaux_racc_t
                FROM grille g
                LEFT JOIN flux_trim f
                  ON g.code_insee = f.code_insee
                 AND g.trimestre = f.t_raccordable
            )
            SELECT
                c.code_insee,
                c.trimestre,
                c.total_locaux_ipe,
                c.part_orange_oi,
                CASE WHEN c.part_orange_oi >= 0.50 THEN 1 ELSE 0 END AS is_orange_oi_maj,
                c.t0_premier_racc_commune,
                c.delta_locaux_racc_t,
                c.cum_locaux_racc_t,
                CAST(c.cum_locaux_racc_t AS DOUBLE) / NULLIF(c.total_locaux_ipe, 0) AS taux_couverture_t,
                LAG(CAST(c.cum_locaux_racc_t AS DOUBLE) / NULLIF(c.total_locaux_ipe, 0), 1, 0.0) OVER (
                    PARTITION BY c.code_insee ORDER BY c.trimestre
                ) AS taux_couverture_t_minus_1,
                CAST(c.delta_locaux_racc_t AS DOUBLE) / NULLIF(c.total_locaux_ipe, 0) AS vitesse_brute_pts_t,
                -- Vitesse relative (hasard de complétude sur les locaux non encore raccordés en t-1)
                CAST(c.delta_locaux_racc_t AS DOUBLE) / NULLIF(
                    c.total_locaux_ipe - (c.cum_locaux_racc_t - c.delta_locaux_racc_t), 0
                ) AS vitesse_hasard_solde_t,
                ref.classe_commune AS zone_proxy95_actuelle,
                ref.old_classe AS old_classe_proxy95,
                ref.lot_cuivre,
                ref.date_fc
            FROM cumul_cte c
            LEFT JOIN read_parquet('{communes_eval_parquet.as_posix()}') ref
              ON c.code_insee = ref.code_insee
            WHERE c.trimestre >= COALESCE(c.t0_premier_racc_commune, 1)
        """
        con.execute(f"COPY ({query_panel_33t}) TO '{out_panel_33t_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
        print(
            f"[Modèle 1 - Panel 33T] Panel historique écrit : {out_panel_33t_parquet.name} "
            f"({out_panel_33t_parquet.stat().st_size / 1e6:.1f} Mo en {time.perf_counter() - t0:.1f} s)",
            flush=True,
        )
    finally:
        _fermer_duckdb_securise(con, db_file)

    return out_panel_33t_parquet


def construire_panel_court_officiel_2025_2026(df_com: pd.DataFrame) -> pd.DataFrame:
    """
    Transforme les 4 trimestres officiels du fichier Excel Proxy 95 %
    (2025_T2, 2025_T3, 2025_T4, 2026_T1) en panel de transitions trimestrielles :
      - Transition 1 : 2025_T2 -> 2025_T3
      - Transition 2 : 2025_T3 -> 2025_T4
      - Transition 3 : 2025_T4 -> 2026_T1
    """
    df = df_com[df_com["statut_oi_commune"].isin(["ORANGE_OI_MAJORITAIRE", "AUTRE_OI_MAJORITAIRE"])].copy()
    df["operateur_groupe"] = np.where(df["statut_oi_commune"] == "ORANGE_OI_MAJORITAIRE", "Orange OI", "Autres OI (Contrôle)")
    df["is_orange"] = np.where(df["statut_oi_commune"] == "ORANGE_OI_MAJORITAIRE", 1, 0)
    df["code_dept"] = df["code_insee"].str.slice(0, 2)

    transitions = [
        ("2025_T2->2025_T3", "per_racc_2025T2", "per_racc_2025T3", "nb_locaux_deploye_2025T2", "nb_locaux_deploye_2025T3", "nb_locaux_tt_2025T2"),
        ("2025_T3->2025_T4", "per_racc_2025T3", "per_racc_2025T4", "nb_locaux_deploye_2025T3", "nb_locaux_deploye_2025T4", "nb_locaux_tt_2025T3"),
        ("2025_T4->2026_T1", "per_racc_2025T4", "per_racc_2026T1", "nb_locaux_deploye_2025T4", "nb_locaux_deploye_2026T1", "nb_locaux_tt_2025T4"),
    ]

    records = []
    for period_label, cov_t0, cov_t1, loc_t0, loc_t1, tot_t0 in transitions:
        if cov_t0 not in df.columns or cov_t1 not in df.columns:
            continue
        sub = df[[
            "code_insee", "nom_commune", "code_dept", "operateur_groupe", "is_orange",
            "classe_commune", "old_classe", "zonage_conserve", "lot_cuivre", "date_fc",
            "taux_locaux_Q2_commune", cov_t0, cov_t1, loc_t0, loc_t1, tot_t0
        ]].copy()
        sub = sub.rename(columns={
            cov_t0: "cov_init",
            cov_t1: "cov_end",
            loc_t0: "loc_dep_init",
            loc_t1: "loc_dep_end",
            tot_t0: "loc_tot",
        })
        sub["periode"] = period_label
        sub = sub[sub["cov_init"].notna() & sub["cov_end"].notna() & (sub["loc_tot"] >= 20)].copy()

        # Vitesse trimestrielle en points de pourcentage de couverture
        sub["vitesse_pts_trim"] = (sub["cov_end"] - sub["cov_init"]) * 100.0
        # Nouveaux locaux raccordés dans le trimestre (borné >= 0 pour neutraliser les révisions de référentiel)
        sub["delta_locaux_pos"] = np.maximum(sub["loc_dep_end"] - sub["loc_dep_init"], 0.0)
        sub["vitesse_pos_pts_trim"] = np.maximum(sub["cov_end"] - sub["cov_init"], 0.0) * 100.0
        # Locaux restants à raccorder au début du trimestre
        sub["locaux_restants_init"] = np.maximum(sub["loc_tot"] - sub["loc_dep_init"], 1.0)
        # Vitesse relative de résorption du solde (% des locaux restants raccordés dans le trimestre)
        sub["vitesse_hasard_solde_pct"] = np.where(
            sub["cov_init"] < 0.995,
            100.0 * sub["delta_locaux_pos"] / sub["locaux_restants_init"],
            np.nan,
        )
        sub["tranche_init"] = assigner_tranche_couverture(sub["cov_init"])
        records.append(sub)

    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


# =============================================================================
# 3. CALCUL DES INDICATEURS DU MODÈLE 1 : CINÉTIQUE, RRV_95, BUNCHING & DiD
# =============================================================================

def calculer_cinetique_par_tranches(panel_court: pd.DataFrame, panel_33t_parquet: Path, base_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calcule la vitesse moyenne, médiane et le taux de résorption du solde par tranche de 2,5 pts
    sur :
      1. Le panel court officiel (2025_T2 -> 2026_T1)
      2. Le panel historique complet 33 trimestres (2018_T2 -> 2026_T2)
    """
    # 1. Synthèse sur le Panel Court Officiel (2025_T2 -> 2026_T1)
    grp_court = (
        panel_court.groupby(["operateur_groupe", "tranche_init"], observed=False)
        .agg(
            n_transitions=("code_insee", "count"),
            n_communes_uniques=("code_insee", "nunique"),
            locaux_totaux_moy=("loc_tot", "mean"),
            vitesse_nette_moy_pts=("vitesse_pts_trim", "mean"),
            vitesse_positive_moy_pts=("vitesse_pos_pts_trim", "mean"),
            vitesse_positive_med_pts=("vitesse_pos_pts_trim", "median"),
            vitesse_hasard_solde_moy_pct=("vitesse_hasard_solde_pct", "mean"),
            part_communes_stagnantes_pct=("delta_locaux_pos", lambda s: 100.0 * np.mean(s == 0)),
            taux_Q2_moy_pct=("taux_locaux_Q2_commune", lambda s: 100.0 * np.nanmean(s)),
        )
        .reset_index()
    )

    # 2. Synthèse sur le Panel Long Historique (33 trimestres) via DuckDB
    con, db_file = _ouvrir_duckdb_securise(base_dir, memory="4GB", threads=2)
    try:
        df_long_tranches = con.execute(f"""
            WITH classed AS (
                SELECT
                    CASE WHEN is_orange_oi_maj = 1 THEN 'Orange OI' ELSE 'Autres OI (Contrôle)' END AS operateur_groupe,
                    CASE
                        WHEN taux_couverture_t_minus_1 < 0.80 THEN '01_[0% ; 80%['
                        WHEN taux_couverture_t_minus_1 < 0.85 THEN '02_[80% ; 85%['
                        WHEN taux_couverture_t_minus_1 < 0.90 THEN '03_[85% ; 90%['
                        WHEN taux_couverture_t_minus_1 < 0.925 THEN '04_[90% ; 92.5%[_Pré-Seuil'
                        WHEN taux_couverture_t_minus_1 < 0.95 THEN '05_[92.5% ; 95%[_Aspiration_Seuil'
                        WHEN taux_couverture_t_minus_1 < 0.975 THEN '06_[95% ; 97.5%[_Plateau_Post95'
                        ELSE '07_[97.5% ; 100%]_Complétude'
                    END AS tranche_init,
                    vitesse_brute_pts_t * 100.0 AS vitesse_pts,
                    vitesse_hasard_solde_t * 100.0 AS hasard_pct,
                    delta_locaux_racc_t,
                    total_locaux_ipe
                FROM read_parquet('{panel_33t_parquet.as_posix()}')
                WHERE taux_couverture_t_minus_1 > 0.05 AND taux_couverture_t_minus_1 < 0.995
            )
            SELECT
                operateur_groupe,
                tranche_init,
                COUNT(*) AS n_commune_trimestres_33t,
                ROUND(AVG(vitesse_pts), 3) AS vitesse_hist_moy_pts_trim,
                ROUND(MEDIAN(vitesse_pts), 3) AS vitesse_hist_med_pts_trim,
                ROUND(AVG(hasard_pct), 3) AS vitesse_hasard_hist_moy_pct,
                ROUND(100.0 * AVG(CASE WHEN delta_locaux_racc_t = 0 THEN 1.0 ELSE 0.0 END), 2) AS pct_trimestres_sans_avancement_33t
            FROM classed
            GROUP BY 1, 2
            ORDER BY 1 DESC, 2
        """).df()
    finally:
        _fermer_duckdb_securise(con, db_file)

    return grp_court, df_long_tranches


def calculer_indicateur_rrv95(panel_court: pd.DataFrame, df_long_tranches: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule le Ratio de Rupture de Vitesse Post-95 % (RRV_95) :
      RRV_95 = Vitesse entre [90% ; 95%[ / Vitesse entre [95% ; 99%[
    et teste statistiquement le décrochage d'Orange OI par rapport aux Autres OI.
    """
    rows = []
    for grp_name, sub in panel_court.groupby("operateur_groupe"):
        pre_95 = sub[(sub["cov_init"] >= 0.90) & (sub["cov_init"] < 0.95)]
        post_95 = sub[(sub["cov_init"] >= 0.95) & (sub["cov_init"] < 0.99)]

        v_pre_pts = pre_95["vitesse_pos_pts_trim"].mean()
        v_post_pts = post_95["vitesse_pos_pts_trim"].mean()
        rrv_pts = v_pre_pts / max(v_post_pts, 1e-6)

        h_pre = pre_95["vitesse_hasard_solde_pct"].mean()
        h_post = post_95["vitesse_hasard_solde_pct"].mean()
        rrv_hasard = h_pre / max(h_post, 1e-6)

        stag_pre = 100.0 * np.mean(pre_95["delta_locaux_pos"] == 0)
        stag_post = 100.0 * np.mean(post_95["delta_locaux_pos"] == 0)

        # Test de Mann-Whitney et Welch t-test entre pré-95 et post-95
        t_stat, p_val = stats.ttest_ind(
            pre_95["vitesse_pos_pts_trim"].dropna(),
            post_95["vitesse_pos_pts_trim"].dropna(),
            equal_var=False,
        )

        # Récupération du RRV historique 33 trimestres
        sub_l = df_long_tranches[df_long_tranches["operateur_groupe"] == grp_name]
        v_hist_pre = sub_l[sub_l["tranche_init"].isin(["04_[90% ; 92.5%[_Pré-Seuil", "05_[92.5% ; 95%[_Aspiration_Seuil"])]["vitesse_hist_moy_pts_trim"].mean()
        v_hist_post = sub_l[sub_l["tranche_init"] == "06_[95% ; 97.5%[_Plateau_Post95"]["vitesse_hist_moy_pts_trim"].mean()
        rrv_hist_33t = v_hist_pre / max(v_hist_post, 1e-6) if pd.notna(v_hist_post) and v_hist_post > 0 else np.nan

        rows.append({
            "operateur_groupe": grp_name,
            "n_obs_90_95": len(pre_95),
            "n_obs_95_99": len(post_95),
            "vitesse_moy_90_95_pts_trim": round(v_pre_pts, 3),
            "vitesse_moy_95_99_pts_trim": round(v_post_pts, 3),
            "RRV_95_Brut_Court": round(rrv_pts, 3),
            "hasard_solde_90_95_pct_trim": round(h_pre, 3),
            "hasard_solde_95_99_pct_trim": round(h_post, 3),
            "RRV_95_Hasard_Solde": round(rrv_hasard, 3),
            "RRV_95_Historique_33T": round(rrv_hist_33t, 3) if pd.notna(rrv_hist_33t) else np.nan,
            "pct_stagnation_90_95": round(stag_pre, 2),
            "pct_stagnation_95_99": round(stag_post, 2),
            "saut_stagnation_post95_pts": round(stag_post - stag_pre, 2),
            "t_stat_rupture": round(float(t_stat), 2) if pd.notna(t_stat) else np.nan,
            "p_value_rupture": float(p_val) if pd.notna(p_val) else np.nan,
        })

    df_rrv = pd.DataFrame(rows)
    if len(df_rrv) == 2:
        rrv_orange = df_rrv.loc[df_rrv["operateur_groupe"] == "Orange OI", "RRV_95_Brut_Court"].values[0]
        rrv_autre = df_rrv.loc[df_rrv["operateur_groupe"] != "Orange OI", "RRV_95_Brut_Court"].values[0]
        df_rrv["Ratio_Relatif_Orange_vs_Controle"] = round(rrv_orange / max(rrv_autre, 1e-6), 3)
    return df_rrv


def estimer_bunching_kleven_95(
    df_com: pd.DataFrame,
    col_cov: str = "per_racc_2026T1",
    bin_width: float = 0.005,
    cov_min: float = 0.75,
    cov_max: float = 0.995,
    hole_low: float = 0.925,
    bunch_low: float = 0.950,
    bunch_high: float = 0.965,
    poly_deg: int = 5,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimateur de Bunching de Kleven (2016) au seuil réglementaire de 95,0 % :
    - Discrétise la distribution des communes en classes fines de 0,5 pt (0.005) entre 75 % et 99,5 %.
    - Estime la densité contrefactuelle lisse C_j^0 par régression polynomiale de degré 5
      en excluant la fenêtre manipulée [92,5 % ; 96,5 %].
    - Calcule la masse excédentaire normalisée b_hat dans la zone cible [95,0 % ; 96,5 %],
      ainsi que le "trou d'aspiration" (missing mass) dans [92,5 % ; 95,0 %[.
    - Calcule l'erreur-type et la p-value par Bootstrap non-paramétrique (500 tirages).
    """
    rng = np.random.default_rng(seed)
    df_valid = df_com[
        df_com["statut_oi_commune"].isin(["ORANGE_OI_MAJORITAIRE", "AUTRE_OI_MAJORITAIRE"])
        & df_com[col_cov].notna()
    ].copy()
    df_valid["operateur_groupe"] = np.where(
        df_valid["statut_oi_commune"] == "ORANGE_OI_MAJORITAIRE", "Orange OI", "Autres OI (Contrôle)"
    )

    edges = np.arange(cov_min, cov_max + bin_width / 2, bin_width)
    centers = 0.5 * (edges[:-1] + edges[1:])

    dist_rows = []
    summary_rows = []

    for grp_name, sub in df_valid.groupby("operateur_groupe"):
        vals = sub[col_cov].values
        vals_in = vals[(vals >= cov_min) & (vals < cov_max)]
        counts, _ = np.histogram(vals_in, bins=edges)
        counts = counts.astype(float)

        in_hole = (centers >= hole_low) & (centers < bunch_low)
        in_bunch = (centers >= bunch_low) & (centers <= bunch_high)
        in_manip = (centers >= hole_low) & (centers <= bunch_high)
        fit_mask = ~in_manip

        # Ajustement polynomial de degré `poly_deg` sur les bins hors zone manipulée
        if fit_mask.sum() > poly_deg + 1:
            coeffs = np.polyfit(centers[fit_mask], counts[fit_mask], deg=poly_deg)
            counterfactual = np.maximum(np.polyval(coeffs, centers), 0.5)
        else:
            counterfactual = np.maximum(counts.mean(), 0.5) * np.ones_like(counts)

        excess_bunch = float(np.sum(counts[in_bunch] - counterfactual[in_bunch]))
        avg_cf_bunch = float(np.mean(counterfactual[in_bunch]))
        b_hat = excess_bunch / max(avg_cf_bunch, 1e-6)

        missing_hole = float(np.sum(counts[in_hole] - counterfactual[in_hole]))

        # Bootstrap (500 réplications) pour obtenir l'écart-type et la p-value de b_hat
        b_boots = []
        n_v = len(vals_in)
        if n_v > 50 and fit_mask.sum() > poly_deg + 1:
            for _ in range(n_boot):
                sample_v = rng.choice(vals_in, size=n_v, replace=True)
                c_b, _ = np.histogram(sample_v, bins=edges)
                c_b = c_b.astype(float)
                cf_b = np.maximum(np.polyval(np.polyfit(centers[fit_mask], c_b[fit_mask], deg=poly_deg), centers), 0.5)
                ex_b = float(np.sum(c_b[in_bunch] - cf_b[in_bunch]))
                b_boots.append(ex_b / max(float(np.mean(cf_b[in_bunch])), 1e-6))

        se_b = float(np.std(b_boots, ddof=1)) if b_boots else np.nan
        z_stat = b_hat / se_b if (pd.notna(se_b) and se_b > 1e-6) else np.nan
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat)))) if pd.notna(z_stat) else np.nan

        # Part des communes restées bloquées dans [95,0% ; 96,5%] pendant les 4 trimestres (2025T2 à 2026T1)
        stagnation_4t_mask = (
            (sub["per_racc_2025T2"].between(bunch_low, bunch_high))
            & (sub["per_racc_2025T3"].between(bunch_low, bunch_high))
            & (sub["per_racc_2025T4"].between(bunch_low, bunch_high))
            & (sub["per_racc_2026T1"].between(bunch_low, bunch_high))
        )
        n_stagnantes_95_965 = int(stagnation_4t_mask.sum())
        n_in_bunch_now = int(sub[col_cov].between(bunch_low, bunch_high).sum())

        summary_rows.append({
            "operateur_groupe": grp_name,
            "n_communes_analysees_75_995": len(vals_in),
            "n_communes_dans_950_965": n_in_bunch_now,
            "communes_attendues_contrefactuel_950_965": round(float(np.sum(counterfactual[in_bunch])), 1),
            "exces_communes_bunching_950_965": round(excess_bunch, 1),
            "deficit_communes_aspiration_925_950": round(missing_hole, 1),
            "bunching_statistic_b_hat": round(b_hat, 3),
            "std_error_bootstrap": round(se_b, 3) if pd.notna(se_b) else np.nan,
            "z_stat_kleven": round(z_stat, 2) if pd.notna(z_stat) else np.nan,
            "p_value_kleven": round(p_val, 4) if pd.notna(p_val) else np.nan,
            "n_communes_stagnantes_4trim_dans_950_965": n_stagnantes_95_965,
            "pct_stagnation_4trim_dans_bande_950_965": round(100.0 * n_stagnantes_95_965 / max(n_in_bunch_now, 1), 2),
        })

        for c_mid, obs_c, cf_c in zip(centers, counts, counterfactual):
            dist_rows.append({
                "operateur_groupe": grp_name,
                "centre_bin_pct": round(float(c_mid * 100.0), 2),
                "nb_communes_observe": int(obs_c),
                "nb_communes_contrefactuel_lisse": round(float(cf_c), 2),
                "ecart_obs_moins_contrefactuel": round(float(obs_c - cf_c), 2),
                "zone_fenetre": (
                    "BUNCHING_[95.0% ; 96.5%]" if bunch_low <= c_mid <= bunch_high
                    else ("ASPIRATION_[92.5% ; 95.0%[" if hole_low <= c_mid < bunch_low else "HORS_FENETRE")
                ),
            })

    return pd.DataFrame(summary_rows), pd.DataFrame(dist_rows)


def estimer_regressions_did_et_rkd(panel_court: pd.DataFrame) -> pd.DataFrame:
    """
    Estime 3 spécifications économétriques complémentaires du Modèle 1 :
      - Modèle 1A (DiD Rupture Post-95 % sur [88 % ; 99 %[) :
        vitesse_pos_pts_trim ~ is_orange * post_95 + C(periode)
      - Modèle 1B (DiD sur le Taux de Hasard de Résorption du Solde [88 % ; 99 %[) :
        vitesse_hasard_solde_pct ~ is_orange * post_95 + C(periode)
      - Modèle 1C (Regression Kink Design / Changement de pente local autour de 95 % sur [90 % ; 99 %[) :
        vitesse_pos_pts_trim ~ is_orange * dist_seuil95 * post_95
    """
    sub = panel_court[(panel_court["cov_init"] >= 0.88) & (panel_court["cov_init"] < 0.99)].copy()
    if len(sub) < 30:
        return pd.DataFrame()

    sub["post_95"] = np.where(sub["cov_init"] >= 0.95, 1, 0)
    sub["dist_seuil95_pts"] = (sub["cov_init"] - 0.95) * 100.0
    sub[" log_loc_tot"] = np.log(np.maximum(sub["loc_tot"], 1.0))

    specs = [
        (
            "M1A_DiD_Vitesse_Brute_Pts",
            "vitesse_pos_pts_trim ~ is_orange * post_95 + C(periode)",
            sub,
        ),
        (
            "M1B_DiD_Hasard_Solde_Pct",
            "vitesse_hasard_solde_pct ~ is_orange * post_95 + C(periode)",
            sub.dropna(subset=["vitesse_hasard_solde_pct"]),
        ),
        (
            "M1C_RKD_Changement_Pente_95",
            "vitesse_pos_pts_trim ~ is_orange * post_95 + is_orange * dist_seuil95_pts + post_95:dist_seuil95_pts + is_orange:post_95:dist_seuil95_pts + C(periode)",
            sub[(sub["cov_init"] >= 0.90) & (sub["cov_init"] < 0.99)],
        ),
    ]

    reg_rows = []
    for spec_name, formula, df_s in specs:
        if len(df_s) < 20:
            continue
        try:
            mod = smf.ols(formula=formula, data=df_s).fit(cov_type="HC1")
            for param in mod.params.index:
                if param.startswith("C(periode)"):
                    continue
                reg_rows.append({
                    "modele": spec_name,
                    "variable": param,
                    "coefficient": round(float(mod.params[param]), 4),
                    "std_error_robuste": round(float(mod.bse[param]), 4),
                    "t_stat": round(float(mod.tvalues[param]), 2),
                    "p_value": round(float(mod.pvalues[param]), 4),
                    "ic_95_bas": round(float(mod.conf_int().loc[param, 0]), 4),
                    "ic_95_haut": round(float(mod.conf_int().loc[param, 1]), 4),
                    "n_obs": int(mod.nobs),
                    "r2": round(float(mod.rsquared), 4),
                })
        except Exception as e:
            print(f"[Modèle 1 - Économétrie] Avertissement sur {spec_name} : {e}", flush=True)

    return pd.DataFrame(reg_rows)


# =============================================================================
# 4. GÉNÉRATION DES 4 GRAPHIQUES HAUTE RÉSOLUTION DU MODÈLE 1
# =============================================================================

def generer_graphiques_modele1(
    df_cinetique_court: pd.DataFrame,
    df_cinetique_33t: pd.DataFrame,
    df_rrv: pd.DataFrame,
    df_bunch_summary: pd.DataFrame,
    df_bunch_dist: pd.DataFrame,
    fig_dir: Path,
) -> dict[str, Path]:
    """Génère les 4 planches graphiques d'évaluation réglementaire du Modèle 1."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
    })

    figs: dict[str, Path] = {}

    # --- FIGURE 1 : Cinétique par tranches de couverture (Vitesse brute & Hasard sur le solde) ---
    fig1_path = fig_dir / "m1_fig1_cinetique_tranches.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    palette = {"Orange OI": "#E65100", "Autres OI (Contrôle)": "#1565C0"}

    for grp, sub in df_cinetique_court.groupby("operateur_groupe"):
        sub_s = sub.sort_values("tranche_init")
        x_labels = [str(t).split("_")[1] if "_" in str(t) else str(t) for t in sub_s["tranche_init"]]
        axes[0].plot(
            x_labels,
            sub_s["vitesse_positive_moy_pts"],
            marker="o",
            linewidth=2.2,
            color=palette.get(grp, "#333333"),
            label=grp,
        )
        axes[1].plot(
            x_labels,
            sub_s["vitesse_hasard_solde_moy_pct"],
            marker="s",
            linewidth=2.2,
            color=palette.get(grp, "#333333"),
            label=grp,
        )

    axes[0].axvline(x=4.5, color="#B71C1C", linestyle="--", linewidth=1.5, label="Seuil Proxy 95 %")
    axes[0].set_title("A. Vitesse brute de déploiement (pts de couverture / trimestre)")
    axes[0].set_ylabel("Gain moyen (points de % / trimestre)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend()

    axes[1].axvline(x=4.5, color="#B71C1C", linestyle="--", linewidth=1.5, label="Seuil Proxy 95 %")
    axes[1].set_title("B. Vitesse relative de résorption du solde (% des locaux restants / trim.)")
    axes[1].set_ylabel("% du solde non raccordable résorbé par trimestre")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend()

    fig.suptitle("Modèle 1 — Cinétique de déploiement FttH avant et après le seuil Proxy 95 % (Orange OI vs Autres OI)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig1_path, dpi=140)
    plt.close(fig)
    figs["fig1_cinetique"] = fig1_path

    # --- FIGURE 2 : Distribution de Bunching de Kleven autour du seuil de 95 % ---
    fig2_path = fig_dir / "m1_fig2_bunching_kleven95.png"
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=False)

    for idx, grp in enumerate(["Orange OI", "Autres OI (Contrôle)"]):
        ax = axes[idx] if idx < len(axes) else axes[0]
        sub_d = df_bunch_dist[df_bunch_dist["operateur_groupe"] == grp].sort_values("centre_bin_pct")
        if sub_d.empty:
            continue
        ax.bar(
            sub_d["centre_bin_pct"],
            sub_d["nb_communes_observe"],
            width=0.42,
            color="#FFB74D" if grp == "Orange OI" else "#90CAF9",
            edgecolor="#E65100" if grp == "Orange OI" else "#1565C0",
            alpha=0.85,
            label="Distribution observée (bins 0,5 pt)",
        )
        ax.plot(
            sub_d["centre_bin_pct"],
            sub_d["nb_communes_contrefactuel_lisse"],
            color="#212121",
            linewidth=2.2,
            linestyle="-",
            label="Densité contrefactuelle lisse (Kleven deg. 5)",
        )
        ax.axvline(x=95.0, color="#B71C1C", linestyle="--", linewidth=1.8, label="Seuil Proxy 95,0 %")
        ax.axvspan(95.0, 96.5, color="#FFCDD2", alpha=0.35, label="Zone Bunching [95,0% ; 96,5%]")

        row_s = df_bunch_summary[df_bunch_summary["operateur_groupe"] == grp]
        if not row_s.empty:
            b_val = row_s["bunching_statistic_b_hat"].values[0]
            p_val = row_s["p_value_kleven"].values[0]
            ex_val = row_s["exces_communes_bunching_950_965"].values[0]
            ax.set_title(f"{grp} | b_hat = {b_val:+.2f} (excès = {ex_val:+.0f} com., p = {p_val:.3f})")
        else:
            ax.set_title(grp)

        ax.set_xlabel("Taux de locaux raccordables FttH de la commune (%)")
        ax.set_ylabel("Nombre de communes par tranche de 0,5 point")
        ax.legend(fontsize=8.5)

    fig.suptitle("Modèle 1 — Test d'Accumulation au Seuil (« Bunching Estimator » de Kleven à 95 %)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig2_path, dpi=140)
    plt.close(fig)
    figs["fig2_bunching"] = fig2_path

    # --- FIGURE 3 : Ratio de Rupture de Vitesse Post-95 % (RRV_95) & Taux de Stagnation ---
    fig3_path = fig_dir / "m1_fig3_rrv95_stagnation.png"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    if not df_rrv.empty:
        x = np.arange(len(df_rrv))
        w = 0.26
        axes[0].bar(x - w, df_rrv["RRV_95_Brut_Court"], width=w, color="#E65100", label="RRV_95 Brut (2025-2026)")
        axes[0].bar(x, df_rrv["RRV_95_Hasard_Solde"], width=w, color="#FB8C00", label="RRV_95 Hasard (sur solde restant)")
        if "RRV_95_Historique_33T" in df_rrv.columns and df_rrv["RRV_95_Historique_33T"].notna().any():
            axes[0].bar(x + w, df_rrv["RRV_95_Historique_33T"].fillna(0), width=w, color="#37474F", label="RRV_95 Historique (33 trimestres)")
        axes[0].axhline(1.0, color="black", linestyle=":", linewidth=1.2, label="Seuil de neutralité (RRV = 1,0)")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(df_rrv["operateur_groupe"])
        axes[0].set_ylabel("Ratio Vitesse [90-95%[ / Vitesse [95-99%[")
        axes[0].set_title("A. Ratio de Rupture de Vitesse Post-95 % (RRV_95)")
        axes[0].legend(fontsize=8.5)

        axes[1].bar(x - w / 2, df_rrv["pct_stagnation_90_95"], width=w, color="#42A5F5", label="Avant seuil : [90% ; 95%[")
        axes[1].bar(x + w / 2, df_rrv["pct_stagnation_95_99"], width=w, color="#EF5350", label="Après seuil : [95% ; 99%[")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(df_rrv["operateur_groupe"])
        axes[1].set_ylabel("% de communes avec 0 local déployé dans le trimestre")
        axes[1].set_title("B. Taux de gel / stagnation trimestrielle avant vs après 95 %")
        axes[1].legend(fontsize=8.5)

    fig.suptitle("Modèle 1 — Comparaison du freinage post-95 % (Effet Plafond Zone B)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig3_path, dpi=140)
    plt.close(fig)
    figs["fig3_rrv95"] = fig3_path

    # --- FIGURE 4 : Cinétique historique 33 trimestres (2018_T2 -> 2026_T2) par tranche ---
    fig4_path = fig_dir / "m1_fig4_historique_33t_tranches.png"
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for grp, sub in df_cinetique_33t.groupby("operateur_groupe"):
        sub_s = sub.sort_values("tranche_init")
        x_labels = [str(t).split("_")[1] if "_" in str(t) else str(t) for t in sub_s["tranche_init"]]
        ax.plot(
            x_labels,
            sub_s["vitesse_hist_moy_pts_trim"],
            marker="o",
            linewidth=2.3,
            color=palette.get(grp, "#333333"),
            label=f"{grp} (Moyenne sur 33 trimestres)",
        )
    ax.axvline(x=4.5, color="#B71C1C", linestyle="--", linewidth=1.6, label="Seuil Proxy 95 %")
    ax.set_title("Modèle 1 — Cinétique Historique Longue (33 trimestres : 2018_T2 à 2026_T2) par Tranche de Couverture")
    ax.set_ylabel("Gain moyen de couverture FttH (points de % / trimestre)")
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig4_path, dpi=140)
    plt.close(fig)
    figs["fig4_hist33t"] = fig4_path

    return figs


# =============================================================================
# 5. ORCHESTRATEUR PRINCIPAL DU MODÈLE 1
# =============================================================================

def executer_modele1_cinetique_bunching(
    base_dir: str | Path,
    memory: str = "6GB",
    threads: int = 2,
    t_max: int = 33,
    force_panel_33t: bool = False,
) -> dict[str, Any]:
    """
    Exécute de A à Z le Modèle 1 (Cinétique par tranches de couverture, RRV_95,
    Bunching de Kleven à 95 % et régressions DiD/RKD) sur les fichiers issus de
    `reconstruct_proxy95.py`.
    """
    t_start = time.perf_counter()
    base_dir = Path(base_dir).resolve()

    proxy_dir = base_dir / "processed_parquet" / "step_proxy95"
    communes_eval_parquet = proxy_dir / "communes_proxy95_vitesse_orange.parquet"
    imb_proxy95_parquet = proxy_dir / "batiments_proxy95_abc.parquet"
    zapm_proxy95_parquet = proxy_dir / "zapm_proxy95_abc.parquet"

    if not communes_eval_parquet.is_file() or not imb_proxy95_parquet.is_file():
        raise FileNotFoundError(
            f"Les fichiers de `step_proxy95` sont introuvables dans {proxy_dir}. "
            "Assurez-vous d'avoir exécuté `reconstruct_proxy95.py` au préalable."
        )

    out_m1_dir = base_dir / "processed_parquet" / "step_modele1_proxy95"
    out_m1_dir.mkdir(parents=True, exist_ok=True)
    excel_dir = base_dir / "outputs_excel"
    excel_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = excel_dir / "figures_modele1"

    # 1. Chargement de la table communale consolidée (~34 919 lignes, très léger en RAM)
    print(f"[Modèle 1 - 1/5] Lecture de {communes_eval_parquet.name}...", flush=True)
    df_com = pd.read_parquet(communes_eval_parquet)
    print(f"[Modèle 1 - 1/5] {len(df_com):,} communes chargées.", flush=True)

    # 2. Extraction du panel historique 33 trimestres sans OOM depuis batiments_proxy95_abc.parquet
    out_panel_33t_parquet = out_m1_dir / "panel_communes_33trimestres_proxy95.parquet"
    extraire_panel_historique_33t_sans_oom(
        base_dir=base_dir,
        imb_proxy95_parquet=imb_proxy95_parquet,
        communes_eval_parquet=communes_eval_parquet,
        out_panel_33t_parquet=out_panel_33t_parquet,
        memory=memory,
        threads=threads,
        t_max=t_max,
        force=force_panel_33t,
    )

    # 3. Construction du panel court officiel (transitions 2025_T2 -> 2026_T1) et Cinétique par tranches
    print("[Modèle 1 - 2/5] Calcul de la cinétique par tranches de 2,5 pts et du RRV_95...", flush=True)
    panel_court = construire_panel_court_officiel_2025_2026(df_com)
    df_cinetique_court, df_cinetique_33t = calculer_cinetique_par_tranches(
        panel_court, out_panel_33t_parquet, base_dir
    )
    df_rrv = calculer_indicateur_rrv95(panel_court, df_cinetique_33t)

    # 4. Estimateur de Bunching de Kleven au seuil de 95 % + Régressions DiD / RKD
    print("[Modèle 1 - 3/5] Estimation du Bunching de Kleven à 95 % (Bootstrap 500 rép.) et DiD/RKD...", flush=True)
    df_bunch_summary, df_bunch_dist = estimer_bunching_kleven_95(df_com, col_cov="per_racc_2026T1")
    df_did_rkd = estimer_regressions_did_et_rkd(panel_court)

    # Extraction de la liste nominative des communes d'Orange en stagnation post-95 % ([95.0% ; 96.5%])
    df_communes_bunching_orange = df_com[
        (df_com["statut_oi_commune"] == "ORANGE_OI_MAJORITAIRE")
        & (df_com["per_racc_2026T1"].between(0.950, 0.965))
    ].copy()
    df_communes_bunching_orange["gain_3trim_pts"] = (
        df_communes_bunching_orange["per_racc_2026T1"] - df_communes_bunching_orange["per_racc_2025T2"]
    ) * 100.0
    df_communes_bunching_orange = df_communes_bunching_orange.sort_values(
        by=["gain_3trim_pts", "nb_locaux_tt_2026T1"], ascending=[True, False]
    )

    # 5. Génération des graphiques et export du classeur Excel final
    print("[Modèle 1 - 4/5] Génération des 4 graphiques du Modèle 1...", flush=True)
    figs = generer_graphiques_modele1(
        df_cinetique_court=df_cinetique_court,
        df_cinetique_33t=df_cinetique_33t,
        df_rrv=df_rrv,
        df_bunch_summary=df_bunch_summary,
        df_bunch_dist=df_bunch_dist,
        fig_dir=fig_dir,
    )

    out_excel = excel_dir / "Modele1_Cinetique_Bunching_Proxy95_Orange.xlsx"
    print(f"[Modèle 1 - 5/5] Écriture du classeur Excel : {out_excel}...", flush=True)
    with pd.ExcelWriter(out_excel, engine="openpyxl") as writer:
        df_rrv.to_excel(writer, sheet_name="1_RRV95_Rupture_Vitesse", index=False)
        df_bunch_summary.to_excel(writer, sheet_name="2_Bunching_Kleven_95_Resume", index=False)
        df_cinetique_court.to_excel(writer, sheet_name="3_Cinetique_Tranches_2025_26", index=False)
        df_cinetique_33t.to_excel(writer, sheet_name="4_Cinetique_Historique_33T", index=False)
        df_did_rkd.to_excel(writer, sheet_name="5_Econometrie_DiD_RKD_95", index=False)
        df_bunch_dist.to_excel(writer, sheet_name="6_Distribution_Bins_05pt", index=False)
        df_communes_bunching_orange.head(10000).to_excel(
            writer, sheet_name="7_Communes_Orange_Plateau_95", index=False
        )

    print(
        f"[Modèle 1 - Terminé] Exécuté avec succès en {time.perf_counter() - t_start:.1f} s -> {out_excel}",
        flush=True,
    )
    return {
        "excel_modele1": out_excel,
        "panel_33t_parquet": out_panel_33t_parquet,
        "figures": figs,
        "df_rrv": df_rrv,
        "df_bunch_summary": df_bunch_summary,
        "df_cinetique_court": df_cinetique_court,
        "df_cinetique_33t": df_cinetique_33t,
        "df_did_rkd": df_did_rkd,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Modèle 1 — Cinétique par tranches de couverture, RRV_95 et Bunching de Kleven au seuil de 95 %."
    )
    parser.add_argument("--base-dir", type=str, default=None, help="Chemin du dossier data/ du projet.")
    parser.add_argument("--memory", type=str, default="6GB", help="Plafond mémoire DuckDB (défaut: 6GB).")
    parser.add_argument("--threads", type=int, default=2, help="Nombre de threads DuckDB (défaut: 2).")
    parser.add_argument("--force-panel", action="store_true", help="Force le recalcul du panel historique 33 trimestres.")
    args = parser.parse_args()

    root = trouver_racine()
    base_dir = Path(args.base_dir) if args.base_dir else (root / "data")

    executer_modele1_cinetique_bunching(
        base_dir=base_dir,
        memory=args.memory,
        threads=args.threads,
        force_panel_33t=args.force_panel,
    )


if __name__ == "__main__":
    main()
