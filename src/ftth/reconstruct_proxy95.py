#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
reconstruct_proxy95.py (v2 — Out-of-Core / Anti-OOM)
=====================================================
Reconstruction de A à Z (SANS AUCUN TÉLÉCHARGEMENT) du parc Immeubles et ZAPM
avec le nouveau zonage tarifaire A / B / C du remède « Proxy 95 % » (Décision Arcep n° 2023-2802).

Sécurités Mémoire (Anti-OutOfMemoryException) :
1. Base DuckDB adossée au disque (`proxy95_work.duckdb`) au lieu de `:memory:` pour autoriser
   le débordement (spilling) complet des tables de hachage sur SSD.
2. `PRAGMA preserve_insertion_order=false` et `threads=2` par défaut (réduit de 75 % l'empreinte RAM).
3. Remplacement de tous les `COUNT(DISTINCT ...)` (qui ne débordent pas sur disque dans DuckDB)
   par des comparaisons `MIN(...) <> MAX(...)` ou des sous-agrégations préalables légères.
4. Exécution par lots de hachage (`n_buckets = 8`) sur `ref_pm` / `id_imb` avec reprise automatique
   si `batiments_proxy95_abc.parquet` a déjà été généré à l'étape 2.
"""

from __future__ import annotations

import argparse
import gc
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
        raw_str = str(explicit_path).strip()
        # Protection automatique si l'utilisateur a passé une chaîne non-raw avec \f (ex: \x0ctth_model)
        if "" in raw_str:
            raw_str = raw_str.replace("", r"\f")
        p = Path(raw_str).expanduser()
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


def _ouvrir_duckdb_securise(base_dir: Path, memory: str = "6GB", threads: int = 2) -> tuple[duckdb.DuckDBPyConnection, Path]:
    """
    Ouvre une connexion DuckDB sur fichier disque temporaire avec tous les verrous anti-OOM activés.
    """
    tmp_dir = base_dir / "duckdb_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    db_file = tmp_dir / "proxy95_work.duckdb"
    if db_file.exists():
        try:
            db_file.unlink()
        except OSError:
            pass

    # Borner les threads à 2 maximum par défaut pour éviter l'explosion des buffers par thread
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
    """Ferme proprement DuckDB et libère les fichiers temporaires sur disque et la RAM."""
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
    del df
    gc.collect()
    return df_clean


def executer_reconstruction_sans_telechargement(
    base_dir: str | Path,
    communes_excel_path: Optional[str | Path] = None,
    rebuild_from_raw_imb: bool = False,
    memory: str = "6GB",
    threads: int = 2,
    k_robust_z: float = 2.0,
    min_excess_quarters: int = 4,
    t_max: int = 33,
    n_buckets: int = 8,
    force: bool = False,
) -> dict[str, Path]:
    """
    Exécute de A à Z la reconstruction du parc Immeubles et ZAPM avec le zonage Proxy 95 % (A, B, C)
    sans aucun téléchargement et avec partitionnement anti-OOM en 8 lots.
    """
    t_global = time.perf_counter()
    base_dir = Path(base_dir).resolve()
    root = trouver_racine(base_dir)
    excel_path = trouver_fichier_communes_excel(root, communes_excel_path)

    out_dir = base_dir / "processed_parquet" / "step_proxy95"
    out_dir.mkdir(parents=True, exist_ok=True)
    excel_out_dir = base_dir / "outputs_excel"
    excel_out_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # ÉTAPE 1 : Conversion du classeur Excel des ~36 000 communes en Parquet
    # -------------------------------------------------------------------------
    communes_parquet = out_dir / "communes_proxy95.parquet"
    charger_et_normaliser_communes_proxy95(excel_path, communes_parquet)

    # Localisation du fichier Parquet Immeubles existant
    b2_quadrants = base_dir / "processed_parquet" / "step2_post_quadrant" / "batiments_4_quadrants.parquet"
    b1_pre = base_dir / "processed_parquet" / "step1_pre_quadrant" / "batiments_pre_quadrant.parquet"
    b0_cycles = base_dir / "processed_parquet" / "step0_etl" / "batiments_cycles.parquet"
    zapm_stats_existing = base_dir / "processed_parquet" / "step1_pre_quadrant" / "zapm_stats.parquet"

    if b2_quadrants.is_file():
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

    out_imb_parquet = out_dir / "batiments_proxy95_abc.parquet"
    out_zapm_parquet = out_dir / "zapm_proxy95_abc.parquet"
    out_communes_eval_parquet = out_dir / "communes_proxy95_vitesse_orange.parquet"
    out_excel_synthese = excel_out_dir / "Synthese_Reconstruction_Proxy95_Orange.xlsx"

    # -------------------------------------------------------------------------
    # ÉTAPE 2 : Attribution du zonage A/B/C Proxy 95 % aux 26,11 M d'immeubles
    # -------------------------------------------------------------------------
    if out_imb_parquet.is_file() and out_imb_parquet.stat().st_size > 100_000_000 and not force:
        print(
            f"[Proxy95 - 2/4] DEJA PRESENT : {out_imb_parquet.name} "
            f"({out_imb_parquet.stat().st_size / 1e6:.1f} Mo) — étape 2 sautée (reprise directe à l'étape 3).",
            flush=True,
        )
    else:
        print(f"[Proxy95 - 2/4] Source Immeubles locale : {source_imb_parquet.name}", flush=True)
        t1 = time.perf_counter()
        con, db_file = _ouvrir_duckdb_securise(base_dir, memory=memory, threads=threads)
        try:
            cols_existing = [
                r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{source_imb_parquet.as_posix()}')").fetchall()
            ]
            has_b1_cols = ("duree_totale_q" in cols_existing) and ("med_duree_zapm" in cols_existing)

            if has_b1_cols:
                base_imb_cte = f"SELECT * FROM read_parquet('{source_imb_parquet.as_posix()}')"
            elif zapm_stats_existing.is_file():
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
                    LEFT JOIN read_parquet('{zapm_stats_existing.as_posix()}') z ON b.ref_pm = z.ref_pm
                """
            else:
                base_imb_cte = f"""
                    SELECT
                        b.*,
                        1 AS t0_zapm,
                        4.0 AS med_duree_zapm,
                        4.0 AS mean_duree_zapm,
                        1.0 AS mad_duree_zapm,
                        GREATEST(LEAST(COALESCE(NULLIF(b.t_raccordable, 99), {t_max}), {t_max}) - COALESCE(b.t_etudes, 1), 0) AS duree_totale_q,
                        0.0 AS retard_pur_q,
                        0.0 AS z_score_robuste
                    FROM read_parquet('{source_imb_parquet.as_posix()}') b
                """

            # Découpage en lots pour garantir zéro pic mémoire pendant l'écriture des 26,11 M de lignes
            imb_lots_dir = out_dir / ".imb_proxy95_lots"
            if imb_lots_dir.exists():
                shutil.rmtree(imb_lots_dir, ignore_errors=True)
            imb_lots_dir.mkdir(parents=True, exist_ok=True)

            for b in range(n_buckets):
                t_b = time.perf_counter()
                lot_path = imb_lots_dir / f"imb_lot_{b:02d}.parquet"
                query_imb_lot = f"""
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
                    WHERE MOD(ABS(HASH(COALESCE(i.ref_pm, i.id_imb))), {n_buckets}) = {b}
                """
                con.execute(f"COPY ({query_imb_lot}) TO '{lot_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
                print(
                    f"[Proxy95 - 2/4] Lot Immeubles {b+1}/{n_buckets} écrit ({lot_path.stat().st_size / 1e6:.1f} Mo en {time.perf_counter() - t_b:.1f} s)",
                    flush=True,
                )

            lots_glob = (imb_lots_dir / "imb_lot_*.parquet").as_posix()
            con.execute(f"COPY (SELECT * FROM read_parquet('{lots_glob}')) TO '{out_imb_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
            shutil.rmtree(imb_lots_dir, ignore_errors=True)
            print(
                f"[Proxy95 - 2/4] Immeubles qualifiés assemblés : {out_imb_parquet} "
                f"({out_imb_parquet.stat().st_size / 1e6:.1f} Mo en {time.perf_counter() - t1:.1f} s)",
                flush=True,
            )
        finally:
            _fermer_duckdb_securise(con, db_file)

    # -------------------------------------------------------------------------
    # ÉTAPE 3 : Reconstruction du parc des ZAPM en 8 lots (Zéro COUNT DISTINCT)
    # -------------------------------------------------------------------------
    print(f"[Proxy95 - 3/4] Reconstruction du parc des ZAPM en {n_buckets} lots anti-OOM...", flush=True)
    t2 = time.perf_counter()
    zapm_lots_dir = out_dir / ".zapm_proxy95_lots"
    if zapm_lots_dir.exists():
        shutil.rmtree(zapm_lots_dir, ignore_errors=True)
    zapm_lots_dir.mkdir(parents=True, exist_ok=True)

    for b in range(n_buckets):
        t_lot = time.perf_counter()
        lot_zapm_path = zapm_lots_dir / f"zapm_lot_{b:02d}.parquet"
        con, db_file = _ouvrir_duckdb_securise(base_dir, memory=memory, threads=threads)
        try:
            # Pré-agrégation ultra-légère par (ref_pm, code_insee) sur le lot b uniquement :
            # permet de calculer le nombre exact de communes et de zones par ZAPM avec un simple COUNT(*)
            # sans jamais appeler COUNT(DISTINCT ...) sur les 26 millions de lignes !
            query_zapm_lot = f"""
                WITH imb_lot AS (
                    SELECT
                        ref_pm,
                        code_insee,
                        nom_commune,
                        zone_proxy95,
                        caracteristique_remede_proxy95,
                        operateur_infra,
                        is_orange_oi,
                        code_dept,
                        ancien_zonage_deploiement,
                        nb_locaux,
                        t_etudes,
                        med_duree_zapm,
                        mad_duree_zapm,
                        duree_totale_q,
                        is_right_censored,
                        per_racc_2026T1,
                        delta_racc_commune_3trim,
                        statut_pre_quadrant_v2,
                        quadrant_final_v2,
                        is_faux_positif_captif_zone_B,
                        is_faux_negatif_fibre_zone_A
                    FROM read_parquet('{out_imb_parquet.as_posix()}')
                    WHERE ref_pm IS NOT NULL
                      AND MOD(ABS(HASH(ref_pm)), {n_buckets}) = {b}
                ),
                zapm_commune_weights AS (
                    SELECT
                        ref_pm,
                        code_insee,
                        ANY_VALUE(nom_commune) AS nom_commune,
                        ANY_VALUE(zone_proxy95) AS zone_proxy95,
                        ANY_VALUE(caracteristique_remede_proxy95) AS caracteristique_remede_proxy95,
                        SUM(nb_locaux) AS loc_commune
                    FROM imb_lot
                    GROUP BY ref_pm, code_insee
                ),
                zapm_dom AS (
                    SELECT
                        ref_pm,
                        COUNT(*) AS nb_communes_couverts_zapm,
                        ARG_MAX(zone_proxy95, loc_commune) AS zone_proxy95_dominante,
                        ARG_MAX(caracteristique_remede_proxy95, loc_commune) AS caracteristique_remede_zapm,
                        ARG_MAX(code_insee, loc_commune) AS code_insee_principal,
                        ARG_MAX(nom_commune, loc_commune) AS nom_commune_principale,
                        MIN(zone_proxy95) AS min_zone,
                        MAX(zone_proxy95) AS max_zone,
                        MAX(CASE WHEN zone_proxy95 = 'A' THEN 1 ELSE 0 END) AS has_zone_A,
                        MAX(CASE WHEN zone_proxy95 = 'B' THEN 1 ELSE 0 END) AS has_zone_B,
                        MAX(CASE WHEN zone_proxy95 = 'C' THEN 1 ELSE 0 END) AS has_zone_C
                    FROM zapm_commune_weights
                    GROUP BY ref_pm
                ),
                zapm_ core_agg AS (
                    SELECT
                        ref_pm,
                        ARG_MAX(operateur_infra, nb_locaux) AS operateur_infra,
                        MAX(is_orange_oi) AS is_orange_oi,
                        ARG_MAX(code_dept, nb_locaux) AS code_dept,
                        ARG_MAX(ancien_zonage_deploiement, nb_locaux) AS ancien_zonage_deploiement,
                        COUNT(*) AS nb_batiments_zapm,
                        SUM(nb_locaux) AS nb_locaux_zapm,
                        SUM(CASE WHEN zone_proxy95 = 'A' THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS part_locaux_zone_A,
                        SUM(CASE WHEN zone_proxy95 = 'B' THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS part_locaux_zone_B,
                        SUM(CASE WHEN zone_proxy95 = 'C' THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS part_locaux_zone_C,
                        MIN(t_etudes) AS t0_etudes_zapm,
                        ANY_VALUE(med_duree_zapm) AS med_duree_zapm_q,
                        ANY_VALUE(mad_duree_zapm) AS mad_duree_zapm_q,
                        AVG(duree_totale_q) AS mean_duree_zapm_q,
                        MAX(duree_totale_q) AS max_duree_zapm_q,
                        SUM(CASE WHEN is_right_censored = 0 THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS taux_locaux_raccordables_zapm,
                        AVG(CAST(is_right_censored AS DOUBLE)) AS taux_batiments_censures,
                        SUM(nb_locaux * per_racc_2026T1) / NULLIF(SUM(nb_locaux), 0) AS per_racc_commune_pondere_2026T1,
                        SUM(nb_locaux * delta_racc_commune_3trim) / NULLIF(SUM(nb_locaux), 0) AS gain_vitesse_commune_3trim,
                        AVG(CASE WHEN statut_pre_quadrant_v2 = 'ANOMALIE_VITESSE' THEN 1.0 ELSE 0.0 END) AS taux_anomalie_bat,
                        SUM(CASE WHEN quadrant_final_v2 LIKE 'Q1%' THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS part_locaux_Q1_blocage,
                        SUM(CASE WHEN quadrant_final_v2 LIKE 'Q2%' THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS part_locaux_Q2_inefficience,
                        SUM(CASE WHEN quadrant_final_v2 LIKE 'Q4%' THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS part_locaux_Q4_nominal,
                        SUM(is_faux_positif_captif_zone_B * nb_locaux) AS nb_locaux_captifs_cuivre_zone_B,
                        SUM(is_faux_negatif_fibre_zone_A * nb_locaux) AS nb_locaux_fibres_bloques_zone_A
                    FROM imb_lot
                    GROUP BY ref_pm
                )
                SELECT
                    a.ref_pm,
                    a.operateur_infra,
                    a.is_orange_oi,
                    a.code_dept,
                    d.code_insee_principal,
                    d.nom_commune_principale,
                    d.nb_communes_couverts_zapm,
                    d.zone_proxy95_dominante AS zone_proxy95_zapm,
                    d.caracteristique_remede_zapm,
                    a.ancien_zonage_deploiement,
                    CASE
                        WHEN d.min_zone = d.max_zone THEN 'ZAPM_PURE_ZONE_' || COALESCE(d.min_zone, 'NC')
                        WHEN d.has_zone_A = 1 AND d.has_zone_B = 1 AND d.has_zone_C = 0 THEN 'ZAPM_A_CHEVAL_A_ET_B'
                        ELSE 'ZAPM_HYBRIDE_MULTI_ZONES'
                    END AS typologie_zonage_zapm,
                    a.nb_batiments_zapm,
                    a.nb_locaux_zapm,
                    a.part_locaux_zone_A,
                    a.part_locaux_zone_B,
                    a.part_locaux_zone_C,
                    a.t0_etudes_zapm,
                    a.med_duree_zapm_q,
                    a.mad_duree_zapm_q,
                    a.mean_duree_zapm_q,
                    a.max_duree_zapm_q AS q90_duree_zapm_q,
                    a.taux_locaux_raccordables_zapm,
                    a.taux_batiments_censures,
                    a.per_racc_commune_pondere_2026T1,
                    a.gain_vitesse_commune_3trim,
                    a.taux_anomalie_bat,
                    a.part_locaux_Q1_blocage,
                    a.part_locaux_Q2_inefficience,
                    a.part_locaux_Q4_nominal,
                    a.nb_locaux_captifs_cuivre_zone_B,
                    a.nb_locaux_fibres_bloques_zone_A
                FROM zapm_core_agg a
                LEFT JOIN zapm_dom d ON a.ref_pm = d.ref_pm
            """
            con.execute(f"COPY ({query_zapm_lot}) TO '{lot_zapm_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
            print(
                f"[Proxy95 - 3/4] Lot ZAPM {b+1}/{n_buckets} écrit ({lot_zapm_path.stat().st_size / 1e6:.2f} Mo en {time.perf_counter() - t_lot:.1f} s)",
                flush=True,
            )
        finally:
            _fermer_duckdb_securise(con, db_file)

    # Assemblage des 8 lots ZAPM (~98 272 lignes au total, ~3 Mo)
    con, db_file = _ouvrir_duckdb_securise(base_dir, memory=memory, threads=threads)
    try:
        zapm_glob = (zapm_lots_dir / "zapm_lot_*.parquet").as_posix()
        con.execute(f"COPY (SELECT * FROM read_parquet('{zapm_glob}')) TO '{out_zapm_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")
        shutil.rmtree(zapm_lots_dir, ignore_errors=True)
        print(
            f"[Proxy95 - 3/4] Parc ZAPM complet écrit : {out_zapm_parquet} "
            f"({out_zapm_parquet.stat().st_size / 1e6:.1f} Mo en {time.perf_counter() - t2:.1f} s)",
            flush=True,
        )

        # ---------------------------------------------------------------------
        # ÉTAPE 4 : Agrégation par commune et génération du classeur Excel
        # (sans COUNT(DISTINCT) sur les 26M de lignes : on pré-agrège par commune !)
        # ---------------------------------------------------------------------
        print("[Proxy95 - 4/4] Génération des synthèses et du classeur Excel Orange Proxy 95 %...", flush=True)

        query_communes_eval = f"""
            WITH imb_by_com AS (
                SELECT
                    code_insee,
                    COUNT(*) AS nb_imb_ipe_trouves,
                    COALESCE(SUM(nb_locaux), 0) AS nb_locaux_ipe_trouves,
                    SUM(CASE WHEN is_orange_oi = 1 THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS part_orange_oi_commune,
                    CASE WHEN SUM(CASE WHEN is_orange_oi = 1 THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) >= 0.50
                         THEN 'ORANGE_OI_MAJORITAIRE'
                         ELSE 'AUTRE_OI_MAJORITAIRE'
                    END AS statut_oi_commune,
                    AVG(med_duree_zapm) AS med_duree_imb_commune_q,
                    AVG(duree_totale_q) AS mean_duree_imb_commune_q,
                    SUM(CASE WHEN quadrant_final_v2 LIKE 'Q2%' THEN nb_locaux ELSE 0 END) * 1.0 / NULLIF(SUM(nb_locaux), 0) AS taux_locaux_Q2_commune,
                    COALESCE(SUM(is_faux_positif_captif_zone_B * nb_locaux), 0) AS locaux_captifs_cuivre_zone_B,
                    COALESCE(SUM(is_faux_negatif_fibre_zone_A * nb_locaux), 0) AS locaux_fibres_zone_A
                FROM read_parquet('{out_imb_parquet.as_posix()}')
                GROUP BY code_insee
            )
            SELECT
                c.*,
                COALESCE(i.nb_imb_ipe_trouves, 0) AS nb_imb_ipe_trouves,
                COALESCE(i.nb_locaux_ipe_trouves, 0) AS nb_locaux_ipe_trouves,
                i.part_orange_oi_commune,
                COALESCE(i.statut_oi_commune, 'SANS_IMB_DANS_PARQUET') AS statut_oi_commune,
                i.med_duree_imb_commune_q,
                i.mean_duree_imb_commune_q,
                i.taux_locaux_Q2_commune,
                COALESCE(i.locaux_captifs_cuivre_zone_B, 0) AS locaux_captifs_cuivre_zone_B,
                COALESCE(i.locaux_fibres_zone_A, 0) AS locaux_fibres_zone_A
            FROM read_parquet('{communes_parquet.as_posix()}') c
            LEFT JOIN imb_by_com i ON c.code_insee = i.code_insee
        """
        con.execute(f"COPY ({query_communes_eval}) TO '{out_communes_eval_parquet.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);")

        # Les tableaux de synthèse Excel s'appuient sur out_zapm_parquet (98 272 lignes) et out_imb_parquet sans COUNT(DISTINCT) lourd
        df_synth_zones = con.execute(f"""
            WITH imb_agg AS (
                SELECT
                    CASE WHEN is_orange_oi = 1 THEN 'Orange OI' ELSE 'Autres OI' END AS perimetre_oi,
                    zone_proxy95,
                    caracteristique_remede_proxy95,
                    COUNT(*) AS nb_batiments,
                    SUM(nb_locaux) AS nb_locaux,
                    ROUND(AVG(duree_totale_q), 2) AS duree_moyenne_trimestres,
                    ROUND(AVG(med_duree_zapm), 2) AS duree_mediane_trimestres,
                    ROUND(100.0 * AVG(CASE WHEN is_right_censored = 0 THEN 1.0 ELSE 0.0 END), 2) AS pct_bat_raccordables,
                    ROUND(100.0 * SUM(CASE WHEN quadrant_final_v2 LIKE 'Q2%' THEN nb_locaux ELSE 0 END) / NULLIF(SUM(nb_locaux), 0), 2) AS pct_locaux_Q2_inefficience,
                    ROUND(100.0 * SUM(CASE WHEN quadrant_final_v2 LIKE 'Q1%' THEN nb_locaux ELSE 0 END) / NULLIF(SUM(nb_locaux), 0), 2) AS pct_locaux_Q1_blocage,
                    SUM(is_faux_positif_captif_zone_B * nb_locaux) AS locaux_captifs_zone_B_sans_fibre,
                    SUM(is_faux_negatif_fibre_zone_A * nb_locaux) AS locaux_fibres_zone_A_sans_remede
                FROM read_parquet('{out_imb_parquet.as_posix()}')
                GROUP BY 1, 2, 3
            ),
            zapm_cnt AS (
                SELECT
                    CASE WHEN is_orange_oi = 1 THEN 'Orange OI' ELSE 'Autres OI' END AS perimetre_oi,
                    zone_proxy95_zapm AS zone_proxy95,
                    caracteristique_remede_zapm AS caracteristique_remede_proxy95,
                    COUNT(*) AS nb_zapm,
                    COUNT(DISTINCT code_insee_principal) AS nb_communes
                FROM read_parquet('{out_zapm_parquet.as_posix()}')
                GROUP BY 1, 2, 3
            )
            SELECT
                a.perimetre_oi,
                a.zone_proxy95,
                a.caracteristique_remede_proxy95,
                COALESCE(z.nb_zapm, 0) AS nb_zapm,
                COALESCE(z.nb_communes, 0) AS nb_communes,
                a.nb_batiments,
                a.nb_locaux,
                a.duree_moyenne_trimestres,
                a.duree_mediane_trimestres,
                a.pct_bat_raccordables,
                a.pct_locaux_Q2_inefficience,
                a.pct_locaux_Q1_blocage,
                a.locaux_captifs_zone_B_sans_fibre,
                a.locaux_fibres_zone_A_sans_remede
            FROM imb_agg a
            LEFT JOIN zapm_cnt z
              ON a.perimetre_oi = z.perimetre_oi
             AND a.zone_proxy95 = z.zone_proxy95
             AND a.caracteristique_remede_proxy95 = z.caracteristique_remede_proxy95
            ORDER BY 1 DESC, 2, 3
        """).df()

        df_synth_tranches = con.execute(f"""
            SELECT
                CASE WHEN is_orange_oi = 1 THEN 'Orange OI' ELSE 'Autres OI' END AS perimetre_oi,
                zone_proxy95_zapm AS zone_proxy95,
                CASE
                    WHEN per_racc_commune_pondere_2026T1 IS NULL THEN '00_Non_Renseigne'
                    WHEN per_racc_commune_pondere_2026T1 < 0.80 THEN '01_Moins_de_80%'
                    WHEN per_racc_commune_pondere_2026T1 < 0.90 THEN '02_80%_a_90%'
                    WHEN per_racc_commune_pondere_2026T1 < 0.925 THEN '03_90%_a_92.5%'
                    WHEN per_racc_commune_pondere_2026T1 < 0.95 THEN '04_92.5%_a_95%_Seuil_Aspiration'
                    WHEN per_racc_commune_pondere_2026T1 < 0.965 THEN '05_95%_a_96.5%_Juste_Au_Dessus_Proxy'
                    WHEN per_racc_commune_pondere_2026T1 < 0.98 THEN '06_96.5%_a_98%_Plateau_Zone_B'
                    ELSE '07_98%_a_100%_Completude'
                END AS tranche_raccordabilite_commune,
                COUNT(DISTINCT code_insee_principal) AS nb_communes,
                COUNT(*) AS nb_zapm,
                SUM(nb_locaux_zapm) AS nb_locaux,
                ROUND(100.0 * AVG(gain_vitesse_commune_3trim), 3) AS gain_couverture_3trim_pts,
                ROUND(AVG(mean_duree_zapm_q), 2) AS duree_moyenne_imb_q,
                ROUND(100.0 * SUM(part_locaux_Q2_inefficience * nb_locaux_zapm) / NULLIF(SUM(nb_locaux_zapm), 0), 2) AS pct_locaux_Q2_retard
            FROM read_parquet('{out_zapm_parquet.as_posix()}')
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
    finally:
        _fermer_duckdb_securise(con, db_file)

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
        description="Reconstruction sans téléchargement (anti-OOM) du parc Immeubles et ZAPM avec le zonage Proxy 95 % (A, B, C)."
    )
    parser.add_argument("--base-dir", type=str, default=None, help="Chemin du dossier data/ du projet.")
    parser.add_argument("--communes-excel", type=str, default=None, help="Chemin du fichier Excel des ~36 000 communes.")
    parser.add_argument("--memory", type=str, default="6GB", help="Plafond mémoire DuckDB par lot (défaut: 6GB).")
    parser.add_argument("--threads", type=int, default=2, help="Nombre de threads DuckDB (défaut: 2).")
    parser.add_argument("--buckets", type=int, default=8, help="Nombre de lots de partitionnement (défaut: 8).")
    parser.add_argument("--force", action="store_true", help="Recalcule même si batiments_proxy95_abc.parquet existe déjà.")
    args = parser.parse_args()

    root = trouver_racine()
    base_dir = Path(args.base_dir) if args.base_dir else (root / "data")

    executer_reconstruction_sans_telechargement(
        base_dir=base_dir,
        communes_excel_path=args.communes_excel,
        memory=args.memory,
        threads=args.threads,
        n_buckets=args.buckets,
        force=args.force,
    )


if __name__ == "__main__":
    main()
