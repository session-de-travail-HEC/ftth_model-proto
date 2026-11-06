#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reconstruct_proxy95.py
======================
Reconstruction de A à Z (SANS AUCUN TÉLÉCHARGEMENT) du parc Immeubles et ZAPM
avec le nouveau zonage tarifaire A / B / C du remède « Proxy 95 % » (Décision Arcep n° 2023-2802).

Fonctionnement :
1. Lit le fichier Excel des ~36 000 communes (suivi du proxy 95 % Zone B / FCA / Fermeture cuivre).
2. Normalise les codes INSEE (5 caractères) et qualifie la trajectoire réglementaire de chaque commune.
3. S'appuie directement sur les fichiers Parquet déjà présents dans `data/processed_parquet/`
   (26,11 M de bâtiments et 98 272 ZAPM — mode rapide ~25 s) ou, sur option (`rebuild_from_raw_imb=True`),
   relit les 33 millésimes `imb_t01.parquet` à `imb_t33.parquet` déjà stockés dans `data/raw_data/`.
4. Attribue à chaque immeuble (`id_imb`) et à chaque ZAPM (`ref_pm`) sa zone A/B/C Proxy 95 %,
   son statut vis-à-vis de l'avantage tarifaire cuivre d'Orange, les indicateurs de vitesse et
   les Quadrants Q1 à Q4 (avec correctif des ZAPM fantômes).
5. Exporte les tables Parquet reconstruites et un classeur Excel multi-onglets de synthèse.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd


def trouver_racine(start: Optional[Path] = None) -> Path:
    """Retrouve automatiquement la racine du projet ftth_model."""
    ici = (start or Path.cwd()).resolve()
    for candidat in [ici, *ici.parents]:
        if (candidat / "requirements.txt").is_file() and (candidat / "src" / "ftth").is_dir():
            return candidat
        if (candidat / "data" / "processed_parquet").is_dir():
            return candidat
    return ici


def trouver_fichier_communes_excel(root: Path, explicit_path: Optional[str | Path] = None) -> Path:
    """Localise automatiquement le classeur Excel des communes du remède Proxy 95 %."""
    if explicit_path is not None and str(explicit_path).strip():
        p = Path(explicit_path).expanduser()
        if not p.is_absolute():
            for base in (Path.cwd(), root, root / "data", root / "notebooks"):
                if (base / p).is_file():
                    return (base / p).resolve()
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Fichier Excel communes introuvable au chemin indiqué : {p}")

    motifs = ("*commune*.xlsx", "*proxy*.xlsx", "*commune*.csv", "*proxy*.csv")
    dossiers = [
        Path.cwd(),
        root,
        root / "data",
        root / "data" / "raw_data",
        root / "data" / "raw_data" / "03_arcep_zonage_ref",
        root / "notebooks",
    ]
    for d in dossiers:
        if not d.is_dir():
            continue
        for motif in motifs:
            for f in sorted(d.glob(motif)):
                if f.is_file() and not f.name.startswith("~$") and "Synthese_" not in f.name:
                    return f.resolve()

    raise FileNotFoundError(
        "Impossible de trouver automatiquement le classeur des communes (*commune*.xlsx / *proxy*.xlsx). "
        "Renseignez explicitement `COMMUNES_EXCEL_PATH` dans la cellule."
    )


def charger_et_normaliser_communes_proxy95(excel_or_csv_path: Path, out_parquet: Path) -> pd.DataFrame:
    """
    Lit le tableau communal (~36 000 lignes), harmonise les 35 colonnes du suivi Proxy 95 %
    et sauvegarde le référentiel en Parquet.
    """
    t0 = time.perf_counter()
    print(f"[Proxy95 - 1/4] Lecture du référentiel communal : {excel_or_csv_path}", flush=True)

    if excel_or_csv_path.suffix.lower() == ".csv":
        df = pd.read_csv(excel_or_csv_path, sep=None, engine="python")
    else:
        xls = pd.ExcelFile(excel_or_csv_path)
        print(f"[Proxy95 - 1/4] Feuilles disponibles : {xls.sheet_names} (lecture de '{xls.sheet_names[0]}')", flush=True)
        df = pd.read_excel(excel_or_csv_path, sheet_name=xls.sheet_names[0])

    df.columns = [str(c).strip() for c in df.columns]
    col_code = "Code commune" if "Code commune" in df.columns else df.columns[0]

    df["code_insee"] = (
        df[col_code]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.upper()
        .str.zfill(5)
    )

    rename_map = {
        "Nom commune": "nom_commune",
        "nb_locaux_tt": "nb_locaux_tt_2026T1",
        "nb_locaux_deploye": "nb_locaux_deploye_2026T1",
        "per_racc_2026T1": "per_racc_2026T1",
        "more95_2026T1": "more95_2026T1",
        "nb_locaux_tt_2025T4": "nb_locaux_tt_2025T4",
        "nb_locaux_deploye_2025T4": "nb_locaux_deploye_2025T4",
        "per_racc_2025T4": "per_racc_2025T4",
        "more95_2025T4": "more95_2025T4",
        "nb_locaux_tt_2025T3": "nb_locaux_tt_2025T3",
        "nb_locaux_deploye_2025T3": "nb_locaux_deploye_2025T3",
        "per_racc_2025T3": "per_racc_2025T3",
        "more95_2025T3": "more95_2025T3",
        "nb_locaux_tt_2025T2": "nb_locaux_tt_2025T2",
        "nb_locaux_deploye_2025T2": "nb_locaux_deploye_2025T2",
        "per_racc_2025T2": "per_racc_2025T2",
        "more95_2025T2": "more95_2025T2",
        "oldClasse": "old_classe",
        "hasbeenB": "has_been_B",
        "dateOfFirstIteration": "date_first_iteration",
        "lot": "lot_cuivre",
        "dateFC": "date_fc",
        "dateFT": "date_ft",
        "classe_Commune": "classe_commune",
        "zonage_Orange": "zonage_orange",
        "checkOrangeArcep": "check_orange_arcep",
        "zonageConserve": "zonage_conserve",
        "B_under_95_since_3t": "b_under_95_since_3t",
        "B_under_95_since_2t": "b_under_95_since_2t",
        "B_under_95_since_1t": "b_under_95_since_1t",
        "A_more_95_since_3t": "a_more_95_since_3t",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    str_cols = [
        "code_insee", "nom_commune", "old_classe", "classe_commune",
        "zonage_orange", "date_first_iteration", "lot_cuivre", "date_fc", "date_ft"
    ]
    for c in str_cols:
        if c not in df.columns:
            df[c] = None
        else:
            df[c] = (
                df[c]
                .where(df[c].notna(), None)
                .astype("string")
                .str.strip()
                .str.replace(r"\.0$", "", regex=True)
            )

    float_cols = [
        "nb_locaux_tt_2026T1", "nb_locaux_deploye_2026T1", "per_racc_2026T1",
        "nb_locaux_tt_2025T4", "nb_locaux_deploye_2025T4", "per_racc_2025T4",
        "nb_locaux_tt_2025T3", "nb_locaux_deploye_2025T3", "per_racc_2025T3",
        "nb_locaux_tt_2025T2", "nb_locaux_deploye_2025T2", "per_racc_2025T2",
    ]
    for c in float_cols:
        if c not in df.columns:
            df[c] = float("nan")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    bool_cols = [
        "more95_2026T1", "more95_2025T4", "more95_2025T3", "more95_2025T2",
        "has_been_B", "check_orange_arcep", "zonage_conserve",
        "b_under_95_since_3t", "b_under_95_since_2t", "b_under_95_since_1t", "a_more_95_since_3t",
    ]
    for c in bool_cols:
        if c not in df.columns:
            df[c] = False
        else:
            s = df[c]
            if s.dtype == object or str(s.dtype).startswith("string"):
                s = s.astype(str).str.strip().str.lower().isin(["true", "1", "vrai", "oui", "t", "y"])
            df[c] = s.fillna(False).astype(bool)

    keep_cols = ["code_insee"] + [c for c in str_cols + float_cols + bool_cols if c != "code_insee"]
    df_clean = df[keep_cols].drop_duplicates(subset=["code_insee"], keep="first").copy()

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(out_parquet, index=False, compression="zstd")
    print(
        f"[Proxy95 - 1/4] {len(df_clean):,} communes écrites -> {out_parquet} ({time.perf_counter() - t0:.2f} s)",
        flush=True,
    )
    return df_clean


def _reconstruire_b0_depuis_imb_locaux(
    con: duckdb.DuckDBPyConnection,
    base_dir: Path,
    communes_parquet: Path,
    out_b0_all: Path,
    t_max: int = 33,
    n_buckets: int = 8,
) -> Path:
    """
    Optionnel : relit les 33 fichiers `imb_t01.parquet .. imb_t33.parquet` déjà présents sur le disque
    (sans téléchargement) pour inclure 100 % des communes du fichier Excel (y compris d'anciennes ZTD).
    """
    imb_dir = base_dir / "raw_data" / "01_arcep_imb_trimestriels"
    fichiers = sorted(imb_dir.glob("imb_t*.parquet"))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier imb_t*.parquet dans {imb_dir}")

    zapm_pm_path = base_dir / "raw_data" / "02_arcep_sig_zapm_pm" / "zapm_pm.parquet"
    oi_ref_path = base_dir / "raw_data" / "03_arcep_zonage_ref" / "referentiel_oi.xlsx"

    lots_dir = out_b0_all.parent / ".b0_proxy95_lots"
    if lots_dir.exists():
        shutil.rmtree(lots_dir)
    lots_dir.mkdir(parents=True, exist_ok=True)

    glob_imb = (imb_dir / "imb_t*.parquet").as_posix()
    has_zapm = zapm_pm_path.is_file()

    print(
        f"[Proxy95 - B0 Complet] Re-pivot local sur {len(fichiers)} millésimes ({n_buckets} lots) sans téléchargement...",
        flush=True,
    )
    for b in range(n_buckets):
        t_lot = time.perf_counter()
        lot_file = lots_dir / f"lot_{b:02d}.parquet"
        join_zapm_sql = (
            f"LEFT JOIN read_parquet('{zapm_pm_path.as_posix()}') z ON p.ref_pm = z.ref_pm"
            if has_zapm
            else ""
        )
        dist_sql = (
            "SQRT(POWER(p.x - z.x_pm, 2) + POWER(p.y - z.y_pm, 2))"
            if has_zapm
            else "CAST(NULL AS DOUBLE)"
        )
        sql_lot = f"""
            WITH pivoted AS (
                SELECT
                    id_imb,
                    ARG_MAX(ref_pm, trimestre) AS ref_pm,
                    LPAD(CAST(ARG_MAX(code_insee, trimestre) AS VARCHAR), 5, '0') AS code_insee,
                    ARG_MAX(operateur_infra, trimestre) AS operateur_infra,
                    MAX(COALESCE(nb_locaux, 1)) AS nb_locaux,
                    MIN(CASE WHEN etat_imb IN ('etudes','programme','en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_etudes,
                    MIN(CASE WHEN etat_imb IN ('programme','en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_programme,
                    MIN(CASE WHEN etat_imb IN ('en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_encours,
                    COALESCE(MIN(CASE WHEN etat_imb = 'raccordable' THEN trimestre END), 99) AS t_raccordable,
                    CASE WHEN MIN(CASE WHEN etat_imb = 'raccordable' THEN trimestre END) IS NULL THEN 1 ELSE 0 END AS is_right_censored,
                    MAX(CASE WHEN etat_imb = 'raccordable_demande' THEN 1 ELSE 0 END) AS ever_rad,
                    CAST(SUM(CASE WHEN etat_imb = 'raccordable_demande' THEN 1.0 ELSE 0.0 END) AS DOUBLE) AS duree_en_rad_q,
                    CASE WHEN MAX(CASE WHEN etat_imb = 'raccordable_demande' THEN 1 ELSE 0 END) = 1 THEN 'RAD' ELSE 'AUCUN' END AS motif_blocage_arcep,
                    CASE WHEN MIN(ref_pm) <> MAX(ref_pm) THEN 1 ELSE 0 END AS has_pm_reconfigured,
                    AVG(x) AS x,
                    AVG(y) AS y
                FROM read_parquet('{glob_imb}')
                WHERE id_imb IS NOT NULL AND MOD(ABS(HASH(id_imb)), {n_buckets}) = {b}
                GROUP BY id_imb
            )
            SELECT
                p.id_imb AS id_ban,
                p.id_imb,
                p.ref_pm,
                p.code_insee,
                CASE WHEN SUBSTR(p.code_insee, 1, 2) IN ('97', '98') THEN SUBSTR(p.code_insee, 1, 3) ELSE SUBSTR(p.code_insee, 1, 2) END AS code_dept,
                COALESCE(c.classe_commune, 'HORS_TABLEAU') AS zone_reglementaire,
                p.nb_locaux,
                p.t_etudes,
                p.t_programme,
                p.t_encours,
                p.t_raccordable,
                p.is_right_censored,
                p.ever_rad,
                p.duree_en_rad_q,
                p.motif_blocage_arcep,
                p.operateur_infra,
                {dist_sql} AS dist_pm_m,
                p.has_pm_reconfigured,
                0.0 AS part_aerien_troncon,
                25.0 AS dist_voisin_m
            FROM pivoted p
            INNER JOIN read_parquet('{communes_parquet.as_posix()}') c
                ON p.code_insee = c.code_insee
            {join_zapm_sql}
        """
        con.execute(f"COPY ({sql_lot}) TO '{lot_file.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
        print(f"[Proxy95 - B0 Complet] Lot {b+1}/{n_buckets} écrit en {time.perf_counter() - t_lot:.1f} s", flush=True)

    lots_glob = (lots_dir / "lot_*.parquet").as_posix()
    con.execute(f"COPY (SELECT * FROM read_parquet('{lots_glob}')) TO '{out_b0_all.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    shutil.rmtree(lots_dir, ignore_errors=True)
    return out_b0_all


def executer_reconstruction_sans_telechargement(
    base_dir: str | Path,
    communes_excel_path: Optional[str | Path] = None,
    rebuild_from_raw_imb: bool = False,
    memory: str = "12GB",
    threads: int = 4,
    k_robust_z: float = 2.0,
    min_excess_quarters: int = 4,
    t_max: int = 33,
) -> dict[str, Path]:
    """
    Exécute de A à Z la reconstruction du parc Immeubles et ZAPM avec le zonage Proxy 95 % (A, B, C)
    sans aucun téléchargement.
    """
    t_global = time.perf_counter()
    base_dir = Path(base_dir).resolve()
    root = trouver_racine(base_dir)
    excel_path = trouver_fichier_communes_excel(root, communes_excel_path)

    out_dir = base_dir / "processed_parquet" / "step_proxy95"
    out_dir.mkdir(parents=True, exist_ok=True)
    excel_out_dir = base_dir / "outputs_excel"
    excel_out_dir.mkdir(parents=True, exist_ok=True)

    # Étape 1 : Conversion du fichier Excel des ~36 000 communes en Parquet
    communes_parquet = out_dir / "communes_proxy95.parquet"
    charger_et_normaliser_communes_proxy95(excel_path, communes_parquet)

    con = duckdb.connect(database=":memory:")
    tmp_dir = base_dir / "duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con.execute(f"PRAGMA memory_limit='{memory}';")
    con.execute(f"PRAGMA threads={int(threads)};")
    con.execute(f"PRAGMA temp_directory='{tmp_dir.as_posix()}';")

    # Étape 2 : Sélection de la source Immeubles locale (sans téléchargement)
    b2_quadrants = base_dir / "processed_parquet" / "step2_post_quadrant" / "batiments_4_quadrants.parquet"
    b1_pre = base_dir / "processed_parquet" / "step1_pre_quadrant" / "batiments_pre_quadrant.parquet"
    b0_cycles = base_dir / "processed_parquet" / "step0_etl" / "batiments_cycles.parquet"

    if rebuild_from_raw_imb:
        out_b0_all = out_dir / "batiments_cycles_36k_communes.parquet"
        source_imb_parquet = _reconstruire_b0_depuis_imb_locaux(
            con, base_dir, communes_parquet, out_b0_all, t_max=t_max
        )
    elif b2_quadrants.is_file():
        source_imb_parquet = b2_quadrants
    elif b1_pre.is_file():
        source_imb_parquet = b1_pre
    elif b0_cycles.is_file():
        source_imb_parquet = b0_cycles
    else:
        raise FileNotFoundError(
            f"Aucun parquet Immeubles trouvé dans {base_dir / 'processed_parquet'}. "
            "Assurez-vous que `batiments_cycles.parquet` ou `batiments_4_quadrants.parquet` est présent."
        )

    print(f"[Proxy95 - 2/4] Source Immeubles locale utilisée : {source_imb_parquet}", flush=True)
    cols_existing = [
        r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{source_imb_parquet.as_posix()}')").fetchall()
    ]
    has_b1_cols = ("duree_totale_q" in cols_existing) and ("med_duree_zapm" in cols_existing)

    if not has_b1_cols:
        print("[Proxy95 - 2/4] Calcul des médianes et MAD par ZAPM...", flush=True)
        con.execute(f"""
            CREATE TEMP TABLE tmp_zapm_kin AS
            WITH d_cte AS (
                SELECT
                    ref_pm,
                    MIN(COALESCE(t_etudes, 1)) OVER (PARTITION BY ref_pm) AS t0_zapm,
                    GREATEST(
                        LEAST(COALESCE(NULLIF(t_raccordable, 99), {t_max}), {t_max})
                        - MIN(COALESCE(t_etudes, 1)) OVER (PARTITION BY ref_pm),
                        0
                    ) AS duree_totale_q
                FROM read_parquet('{source_imb_parquet.as_posix()}')
                WHERE ref_pm IS NOT NULL
            ),
            med_cte AS (
                SELECT
                    ref_pm,
                    MIN(t0_zapm) AS t0_zapm,
                    MEDIAN(duree_totale_q) AS med_duree_zapm,
                    AVG(duree_totale_q) AS mean_duree_zapm
                FROM d_cte
                GROUP BY ref_pm
            )
            SELECT
                m.ref_pm,
                m.t0_zapm,
                m.med_duree_zapm,
                m.mean_duree_zapm,
                MEDIAN(ABS(d.duree_totale_q - m.med_duree_zapm)) AS mad_duree_zapm
            FROM d_cte d
            JOIN med_cte m ON d.ref_pm = m.ref_pm
            GROUP BY m.ref_pm, m.t0_zapm, m.med_duree_zapm, m.mean_duree_zapm
        """)
        base_imb_cte = f"""
            SELECT
                b.*,
                z.t0_zapm,
                z.med_duree_zapm,
                z.mean_duree_zapm,
                z.mad_duree_zapm,
                GREATEST(LEAST(COALESCE(NULLIF(b.t_raccordable, 99), {t_max}), {t_max}) - z.t0_zapm, 0) AS duree_totale_q,
                GREATEST(LEAST(COALESCE(NULLIF(b.t_raccordable, 99), {t_max}), {t_max}) - z.t0_zapm, 0) - z.med_duree_zapm AS retard_pur_q,
                (GREATEST(LEAST(COALESCE(NULLIF(b.t_raccordable, 99), {t_max}), {t_max}) - z.t0_zapm, 0) - z.med_duree_zapm)
                    / GREATEST(1.4826 * COALESCE(z.mad_duree_zapm, 0.0), 1.0) AS z_score_robuste
            FROM read_parquet('{source_imb_parquet.as_posix()}') b
            LEFT JOIN tmp_zapm_kin z ON b.ref_pm = z.ref_pm
        """
    else:
        base_imb_cte = f"SELECT * FROM read_parquet('{source_imb_parquet.as_posix()}')"

    # Étape 2 : Attribution du zonage A/B/C Proxy 95 % à chaque immeuble
    out_imb_parquet = out_dir / "batiments_proxy95_abc.parquet"
    t1 = time.perf_counter()
    query_imb_proxy95 = f"""
        WITH imb_src AS (
            {base_imb_cte}
        )
        SELECT
            i.id_imb,
            i.ref_pm,
            LPAD(CAST(i.code_insee AS VARCHAR), 5, '0') AS code_insee,
            i.code_dept,
            i.operateur_infra,
            CASE WHEN UPPER(COALESCE(i.operateur_infra, '')) LIKE '%ORANGE%' THEN 1 ELSE 0 END AS is_orange_oi,
            i.nb_locaux,
            i.t_etudes,
            i.t_programme,
            i.t_encours,
            i.t_raccordable,
            i.is_right_censored,
            i.ever_rad,
            i.duree_en_rad_q,
            i.motif_blocage_arcep,
            i.dist_pm_m,
            i.has_pm_reconfigured,
            i.duree_totale_q,
            i.med_duree_zapm,
            i.mad_duree_zapm,
            i.retard_pur_q,
            i.z_score_robuste,
            i.zone_reglementaire AS ancien_zonage_deploiement,
            c.nom_commune,
            COALESCE(c.old_classe, 'NON_MATCHE') AS old_classe_proxy95,
            COALESCE(c.classe_commune, 'NON_MATCHE') AS zone_proxy95,
            COALESCE(c.zonage_orange, 'NON_MATCHE') AS zonage_orange_declare,
            c.check_orange_arcep,
            c.zonage_conserve,
            c.has_been_B,
            c.lot_cuivre,
            c.date_fc,
            c.date_ft,
            c.per_racc_2025T2,
            c.per_racc_2025T3,
            c.per_racc_2025T4,
            c.per_racc_2026T1,
            (c.per_racc_2026T1 - c.per_racc_2025T2) AS delta_racc_commune_3trim,
            c.more95_2025T2,
            c.more95_2025T3,
            c.more95_2025T4,
            c.more95_2026T1,
            c.b_under_95_since_3t,
            c.b_under_95_since_2t,
            c.b_under_95_since_1t,
            c.a_more_95_since_3t,
            CASE
                WHEN c.old_classe = 'A' AND c.classe_commune = 'B'
                    THEN 'BASCULE_A_VERS_B_GAIN_TARIFAIRE'
                WHEN c.old_classe = 'B' AND c.classe_commune = 'C'
                    THEN 'BASCULE_B_VERS_C_FERMETURE_COM'
                WHEN c.classe_commune = 'C'
                    THEN 'ZONE_C_SANS_PLAFOND_CUIVRE'
                WHEN c.classe_commune = 'B' AND (c.b_under_95_since_1t OR c.b_under_95_since_2t OR c.b_under_95_since_3t)
                    THEN 'ZONE_B_EN_REPLI_SOUS_95'
                WHEN c.classe_commune = 'B' AND c.per_racc_2026T1 BETWEEN 0.95 AND 0.975
                    THEN 'ZONE_B_PLATEAU_95_975'
                WHEN c.classe_commune = 'B'
                    THEN 'ZONE_B_ACQUISE_SUP_975'
                WHEN c.classe_commune = 'A' AND c.a_more_95_since_3t
                    THEN 'ZONE_A_ELIGIBLE_BASCULE_B_3T'
                WHEN c.classe_commune = 'A' AND c.per_racc_2026T1 >= 0.90 AND c.per_racc_2026T1 < 0.95
                    THEN 'ZONE_A_ASPIRATION_90_95'
                WHEN c.classe_commune = 'A'
                    THEN 'ZONE_A_ORIENTATION_COUTS_INF_90'
                ELSE 'HORS_TABLEAU_COMMUNES'
            END AS caracteristique_remede_proxy95,
            CASE WHEN c.classe_commune IN ('B', 'C') THEN 1 ELSE 0 END AS orange_avantage_tarifaire_cuivre,
            CASE WHEN c.classe_commune = 'B' AND i.is_right_censored = 1 THEN 1 ELSE 0 END AS is_faux_positif_captif_zone_B,
            CASE WHEN c.classe_commune = 'A' AND i.is_right_censored = 0 THEN 1 ELSE 0 END AS is_faux_negatif_fibre_zone_A,
            CASE
                WHEN (i.duree_totale_q - LEAST(i.med_duree_zapm, 12.0)) / GREATEST(1.4826 * COALESCE(i.mad_duree_zapm, 0.0), 1.0) >= {k_robust_z}
                     OR (i.duree_totale_q - LEAST(i.med_duree_zapm, 12.0)) >= {min_excess_quarters}
                     OR (i.is_right_censored = 1 AND (i.duree_totale_q >= 8))
                THEN 'ANOMALIE_VITESSE'
                ELSE 'NOMINAL'
            END AS statut_pre_quadrant_v2,
            CASE
                WHEN (
                    (i.duree_totale_q - LEAST(i.med_duree_zapm, 12.0)) / GREATEST(1.4826 * COALESCE(i.mad_duree_zapm, 0.0), 1.0) >= {k_robust_z}
                    OR (i.duree_totale_q - LEAST(i.med_duree_zapm, 12.0)) >= {min_excess_quarters}
                    OR (i.is_right_censored = 1 AND (i.duree_totale_q >= 8))
                ) AND (i.ever_rad = 1 OR COALESCE(i.motif_blocage_arcep, 'AUCUN') != 'AUCUN')
                    THEN 'Q1_Blocage_Exogene_Concordant'
                WHEN (
                    (i.duree_totale_q - LEAST(i.med_duree_zapm, 12.0)) / GREATEST(1.4826 * COALESCE(i.mad_duree_zapm, 0.0), 1.0) >= {k_robust_z}
                    OR (i.duree_totale_q - LEAST(i.med_duree_zapm, 12.0)) >= {min_excess_quarters}
                    OR (i.is_right_censored = 1 AND (i.duree_totale_q >= 8))
                )
                    THEN 'Q2_Inefficience_OI_Non_Justifiee'
                WHEN (i.ever_rad = 1 OR COALESCE(i.motif_blocage_arcep, 'AUCUN') != 'AUCUN')
                    THEN 'Q3_Declaration_Preventive_Faux_RAD'
                ELSE 'Q4_Deploiement_Nominal'
            END AS quadrant_final_v2
        FROM imb_src i
        LEFT JOIN read_parquet('{communes_parquet.as_posix()}') c
            ON LPAD(CAST(i.code_insee AS VARCHAR), 5, '0') = c.code_insee
    """
    con.execute(f"COPY ({query_imb_proxy95}) TO '{out_imb_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    print(
        f"[Proxy95 - 2/4] Immeubles qualifiés écrits : {out_imb_parquet} "
        f"({out_imb_parquet.stat().st_size / 1e6:.1f} Mo en {time.perf_counter() - t1:.1f} s)",
        flush=True,
    )

    # Étape 3 : Reconstruction du parc des ZAPM avec le zonage A/B/C Proxy 95 %
    print("[Proxy95 - 3/4] Reconstruction du parc des ZAPM avec pondération par les locaux...", flush=True)
    out_zapm_parquet = out_dir / "zapm_proxy95_abc.parquet"
    t2 = time.perf_counter()
    query_zapm_proxy95 = f"""
        WITH zapm_commune_weights AS (
            SELECT
                ref_pm,
                zone_proxy95,
                caracteristique_remede_proxy95,
                code_insee,
                nom_commune,
                SUM(nb_locaux) AS loc_commune
            FROM read_parquet('{out_imb_parquet.as_posix()}')
            WHERE ref_pm IS NOT NULL
            GROUP BY ref_pm, zone_proxy95, caracteristique_remede_proxy95, code_insee, nom_commune
        ),
        zapm_dom AS (
            SELECT
                ref_pm,
                ARG_MAX(zone_proxy95, loc_commune) AS zone_proxy95_dominante,
                ARG_MAX(caracteristique_remede_proxy95, loc_commune) AS caracteristique_remede_zapm,
                ARG_MAX(code_insee, loc_commune) AS code_insee_principal,
                ARG_MAX(nom_commune, loc_commune) AS nom_commune_principale
            FROM zapm_commune_weights
            GROUP BY ref_pm
        )
        SELECT
            b.ref_pm,
            ARG_MAX(b.operateur_infra, b.nb_locaux) AS operateur_infra,
            MAX(b.is_orange_oi) AS is_orange_oi,
            ARG_MAX(b.code_dept, b.nb_locaux) AS code_dept,
            d.code_insee_principal,
            d.nom_commune_principale,
            COUNT(DISTINCT b.code_insee) AS nb_communes_couverts_zapm,
            d.zone_proxy95_dominante AS zone_proxy95_zapm,
            d.caracteristique_remede_zapm,
            ARG_MAX(b.ancien_zonage_deploiement, b.nb_locaux) AS ancien_zonage_deploiement,
            CASE
                WHEN COUNT(DISTINCT b.zone_proxy95) = 1 THEN 'ZAPM_PURE_ZONE_' || MIN(b.zone_proxy95)
                WHEN COUNT(DISTINCT CASE WHEN b.zone_proxy95 IN ('A', 'B') THEN b.zone_proxy95 END) = 2
                    THEN 'ZAPM_A_CHEVAL_A_ET_B'
                ELSE 'ZAPM_HYBRIDE_MULTI_ZONES'
            END AS typologie_zonage_zapm,
            COUNT(*) AS nb_batiments_zapm,
            SUM(b.nb_locaux) AS nb_locaux_zapm,
            SUM(CASE WHEN b.zone_proxy95 = 'A' THEN b.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(b.nb_locaux), 0) AS part_locaux_zone_A,
            SUM(CASE WHEN b.zone_proxy95 = 'B' THEN b.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(b.nb_locaux), 0) AS part_locaux_zone_B,
            SUM(CASE WHEN b.zone_proxy95 = 'C' THEN b.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(b.nb_locaux), 0) AS part_locaux_zone_C,
            MIN(b.t_etudes) AS t0_etudes_zapm,
            ANY_VALUE(b.med_duree_zapm) AS med_duree_zapm_q,
            ANY_VALUE(b.mad_duree_zapm) AS mad_duree_zapm_q,
            AVG(b.duree_totale_q) AS mean_duree_zapm_q,
            APPROX_QUANTILE(b.duree_totale_q, 0.90) AS q90_duree_zapm_q,
            SUM(CASE WHEN b.is_right_censored = 0 THEN b.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(b.nb_locaux), 0) AS taux_locaux_raccordables_zapm,
            AVG(CAST(b.is_right_censored AS DOUBLE)) AS taux_batiments_censures,
            SUM(b.nb_locaux * b.per_racc_2026T1) / NULLIF(SUM(b.nb_locaux), 0) AS per_racc_commune_pondere_2026T1,
            SUM(b.nb_locaux * b.delta_racc_commune_3trim) / NULLIF(SUM(b.nb_locaux), 0) AS gain_vitesse_commune_3trim,
            AVG(CASE WHEN b.statut_pre_quadrant_v2 = 'ANOMALIE_VITESSE' THEN 1.0 ELSE 0.0 END) AS taux_anomalie_bat,
            SUM(CASE WHEN b.quadrant_final_v2 LIKE 'Q1%' THEN b.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(b.nb_locaux), 0) AS part_locaux_Q1_blocage,
            SUM(CASE WHEN b.quadrant_final_v2 LIKE 'Q2%' THEN b.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(b.nb_locaux), 0) AS part_locaux_Q2_inefficience,
            SUM(CASE WHEN b.quadrant_final_v2 LIKE 'Q4%' THEN b.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(b.nb_locaux), 0) AS part_locaux_Q4_nominal,
            SUM(b.is_faux_positif_captif_zone_B * b.nb_locaux) AS nb_locaux_captifs_cuivre_zone_B,
            SUM(b.is_faux_negatif_fibre_zone_A * b.nb_locaux) AS nb_locaux_fibres_bloques_zone_A
        FROM read_parquet('{out_imb_parquet.as_posix()}') b
        LEFT JOIN zapm_dom d ON b.ref_pm = d.ref_pm
        WHERE b.ref_pm IS NOT NULL
        GROUP BY
            b.ref_pm,
            d.code_insee_principal,
            d.nom_commune_principale,
            d.zone_proxy95_dominante,
            d.caracteristique_remede_zapm
    """
    con.execute(f"COPY ({query_zapm_proxy95}) TO '{out_zapm_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    print(
        f"[Proxy95 - 3/4] Parc ZAPM écrit : {out_zapm_parquet} "
        f"({out_zapm_parquet.stat().st_size / 1e6:.1f} Mo en {time.perf_counter() - t2:.1f} s)",
        flush=True,
    )

    # Étape 4 : Agrégation par commune et génération du classeur Excel de synthèse Orange
    print("[Proxy95 - 4/4] Génération des synthèses et du classeur Excel Orange Proxy 95 %...", flush=True)
    out_communes_eval_parquet = out_dir / "communes_proxy95_vitesse_orange.parquet"
    out_excel_synthese = excel_out_dir / "Synthese_Reconstruction_Proxy95_Orange.xlsx"

    query_communes_eval = f"""
        SELECT
            c.*,
            COUNT(i.id_imb) AS nb_imb_ipe_trouves,
            COALESCE(SUM(i.nb_locaux), 0) AS nb_locaux_ipe_trouves,
            SUM(CASE WHEN i.is_orange_oi = 1 THEN i.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(i.nb_locaux), 0) AS part_orange_oi_commune,
            CASE WHEN SUM(CASE WHEN i.is_orange_oi = 1 THEN i.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(i.nb_locaux), 0) >= 0.50
                 THEN 'ORANGE_OI_MAJORITAIRE'
                 WHEN COUNT(i.id_imb) > 0 THEN 'AUTRE_OI_MAJORITAIRE'
                 ELSE 'SANS_IMB_DANS_PARQUET'
            END AS statut_oi_commune,
            MEDIAN(i.duree_totale_q) AS med_duree_imb_commune_q,
            AVG(i.duree_totale_q) AS mean_duree_imb_commune_q,
            SUM(CASE WHEN i.quadrant_final_v2 LIKE 'Q2%' THEN i.nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(i.nb_locaux), 0) AS taux_locaux_Q2_commune,
            COALESCE(SUM(i.is_faux_positif_captif_zone_B * i.nb_locaux), 0) AS locaux_captifs_cuivre_zone_B,
            COALESCE(SUM(i.is_faux_negatif_fibre_zone_A * i.nb_locaux), 0) AS locaux_fibres_zone_A
        FROM read_parquet('{communes_parquet.as_posix()}') c
        LEFT JOIN read_parquet('{out_imb_parquet.as_posix()}') i
            ON c.code_insee = i.code_insee
        GROUP BY ALL
    """
    con.execute(f"COPY ({query_communes_eval}) TO '{out_communes_eval_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")

    df_synth_zones = con.execute(f"""
        SELECT
            CASE WHEN is_orange_oi = 1 THEN 'Orange OI' ELSE 'Autres OI' END AS perimetre_oi,
            zone_proxy95,
            caracteristique_remede_proxy95,
            COUNT(DISTINCT ref_pm) AS nb_zapm,
            COUNT(DISTINCT code_insee) AS nb_communes,
            COUNT(*) AS nb_batiments,
            SUM(nb_locaux) AS nb_locaux,
            ROUND(AVG(duree_totale_q), 2) AS duree_moyenne_trimestres,
            ROUND(MEDIAN(duree_totale_q), 2) AS duree_mediane_trimestres,
            ROUND(100.0 * AVG(CASE WHEN is_right_censored = 0 THEN 1.0 ELSE 0.0 END), 2) AS pct_bat_raccordables,
            ROUND(100.0 * SUM(CASE WHEN quadrant_final_v2 LIKE 'Q2%' THEN nb_locaux ELSE 0 END) / NULLIF(SUM(nb_locaux), 0), 2) AS pct_locaux_Q2_inefficience,
            ROUND(100.0 * SUM(CASE WHEN quadrant_final_v2 LIKE 'Q1%' THEN nb_locaux ELSE 0 END) / NULLIF(SUM(nb_locaux), 0), 2) AS pct_locaux_Q1_blocage,
            SUM(is_faux_positif_captif_zone_B * nb_locaux) AS locaux_captifs_zone_B_sans_fibre,
            SUM(is_faux_negatif_fibre_zone_A * nb_locaux) AS locaux_fibres_zone_A_sans_remede
        FROM read_parquet('{out_imb_parquet.as_posix()}')
        GROUP BY 1, 2, 3
        ORDER BY 1 DESC, 2, 3
    """).df()

    df_synth_tranches = con.execute(f"""
        SELECT
            CASE WHEN is_orange_oi = 1 THEN 'Orange OI' ELSE 'Autres OI' END AS perimetre_oi,
            zone_proxy95,
            CASE
                WHEN per_racc_2026T1 IS NULL THEN '00_Non_Renseigne'
                WHEN per_racc_2026T1 < 0.80 THEN '01_Moins_de_80%'
                WHEN per_racc_2026T1 < 0.90 THEN '02_80%_a_90%'
                WHEN per_racc_2026T1 < 0.925 THEN '03_90%_a_92.5%'
                WHEN per_racc_2026T1 < 0.95 THEN '04_92.5%_a_95%_Seuil_Aspiration'
                WHEN per_racc_2026T1 < 0.965 THEN '05_95%_a_96.5%_Juste_Au_Dessus_Proxy'
                WHEN per_racc_2026T1 < 0.98 THEN '06_96.5%_a_98%_Plateau_Zone_B'
                ELSE '07_98%_a_100%_Completude'
            END AS tranche_raccordabilite_commune,
            COUNT(DISTINCT code_insee) AS nb_communes,
            COUNT(DISTINCT ref_pm) AS nb_zapm,
            SUM(nb_locaux) AS nb_locaux,
            ROUND(100.0 * AVG(delta_racc_commune_3trim), 3) AS gain_couverture_3trim_pts,
            ROUND(AVG(duree_totale_q), 2) AS duree_moyenne_imb_q,
            ROUND(100.0 * SUM(CASE WHEN quadrant_final_v2 LIKE 'Q2%' THEN nb_locaux ELSE 0 END) / NULLIF(SUM(nb_locaux), 0), 2) AS pct_locaux_Q2_retard
        FROM read_parquet('{out_imb_parquet.as_posix()}')
        GROUP BY 1, 2, 3
        ORDER BY 1 DESC, 3, 2
    """).df()

    df_zapm_orange = con.execute(f"""
        SELECT *
        FROM read_parquet('{out_zapm_parquet.as_posix()}')
        WHERE is_orange_oi = 1
        ORDER BY nb_locaux_zapm DESC
        LIMIT 50000
    """).df()

    with pd.ExcelWriter(out_excel_synthese, engine="openpyxl") as writer:
        df_synth_zones.to_excel(writer, sheet_name="1_Synthese_Zones_ABC_Proxy95", index=False)
        df_synth_tranches.to_excel(writer, sheet_name="2_Vitesse_Tranches_Seuil95", index=False)
        df_zapm_orange.to_excel(writer, sheet_name="3_Parc_ZAPM_Orange_Proxy95", index=False)

    con.close()
    print(
        f"[Proxy95 - Terminé] Durée totale : {time.perf_counter() - t_global:.1f} s | Excel : {out_excel_synthese}",
        flush=True,
    )
    return {
        "communes_proxy95": communes_parquet,
        "batiments_proxy95": out_imb_parquet,
        "zapm_proxy95": out_zapm_parquet,
        "communes_eval": out_communes_eval_parquet,
        "excel_synthese": out_excel_synthese,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruction sans téléchargement du parc Immeubles et ZAPM avec le zonage Proxy 95 % (A, B, C)."
    )
    parser.add_argument("--base-dir", type=str, default=None, help="Chemin du dossier data/ du projet.")
    parser.add_argument("--communes-excel", type=str, default=None, help="Chemin du fichier Excel des ~36 000 communes.")
    parser.add_argument(
        "--rebuild-from-raw-imb",
        action="store_true",
        help="Si activé, relit les 33 imb_t*.parquet locaux pour inclure aussi les anciennes communes ZTD.",
    )
    parser.add_argument("--memory", type=str, default="12GB", help="Plafond mémoire DuckDB.")
    parser.add_argument("--threads", type=int, default=4, help="Nombre de threads DuckDB.")
    args = parser.parse_args()

    root = trouver_racine()
    base_dir = Path(args.base_dir) if args.base_dir else (root / "data")

    executer_reconstruction_sans_telechargement(
        base_dir=base_dir,
        communes_excel_path=args.communes_excel,
        rebuild_from_raw_imb=args.rebuild_from_raw_imb,
        memory=args.memory,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
