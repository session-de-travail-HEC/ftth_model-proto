"""Brique 1 — Moteur Pre-Quadrant (cinematique ZAPM, Z-score robuste, anomalies).

Mathematiques (cahier des charges)
---------------------------------
Pour chaque ZAPM i :
  t0_i^ZAPM = min_{j in i}(t_etudes,j)   (lancement des etudes de la ZAPM)

Pour chaque batiment j de i (censure a droite en T_MAX) :
  D_j,i        = min(t_raccordable,j, T_MAX+1) - t0_i^ZAPM
  D_j,i^(0->1) = min(t_etudes,j, T_MAX+1) - t0_i^ZAPM
  D_j,i^(1->3) = min(t_encours,j, T_MAX+1) - min(t_etudes,j, T_MAX+1)
  D_j,i^(3->4) = min(t_raccordable,j, T_MAX+1) - min(t_encours,j, T_MAX+1)

Statistiques robustes intra-ZAPM :
  M_i   = Mediane_j(D_j,i)
  MAD_i = Mediane_j(|D_j,i - M_i|)
  RetardPur_j,i = D_j,i - M_i
  Z_j,i^robuste = (D_j,i - M_i) / max(1.4826 * MAD_i, 1.0)

Regle de classification :
  ANOMALIE_VITESSE si Z >= K (2.0) OU RetardPur >= 4 trimestres, sinon NOMINAL.

Pourquoi mediane/MAD et non moyenne/ecart-type : dans une ZAPM ou > 20 %
des batiments sont bloques longtemps, sigma explose (effet de masquage)
et le seuil mu + 2*sigma devient inatteignable. La mediane reste ancree
sur la cohorte modale d'ouverture du PM.
"""

from __future__ import annotations

from pathlib import Path

from .config import FTTHConfig
from .io_utils import (
    checkpoint_ok,
    count_parquet,
    get_duckdb_connection,
    get_logger,
    log_line,
    write_copy_parquet,
    write_grouped_buckets,
)


def run_brique1(
    config: FTTHConfig | None = None,
    base_dir: str | Path | None = None,
    force: bool = False,
    k_threshold: float | None = None,
    delay_quarters_threshold: int | None = None,
) -> dict[str, Path]:
    """Execute la Brique 1. Retourne les chemins des checkpoints parquet."""
    from .config import FTTHConfig as _C

    config = config or _C(BASE_DIR=Path(base_dir) if base_dir else Path("data"))
    if base_dir is not None:
        config.BASE_DIR = Path(base_dir)
    log = get_logger()
    base = Path(config.BASE_DIR)
    k = config.K_ROBUST_Z if k_threshold is None else k_threshold
    dq = config.MIN_EXCESS_QUARTERS if delay_quarters_threshold is None else delay_quarters_threshold
    t_max, t_cens = config.T_MAX, config.T_CENSORE_CODE
    t1 = t_max + 1

    cycles_path = base / config.OUT_BATIMENTS_CYCLES
    if not cycles_path.exists():
        imb_dir = base / "raw_data" / "01_arcep_imb_trimestriels"
        millesimes = sorted(p.name for p in imb_dir.glob("imb_t*.parquet")) if imb_dir.is_dir() else []
        step0 = cycles_path.parent
        deja = sorted(p.name for p in step0.glob("*")) if step0.is_dir() else []
        if millesimes:
            cause = (
                f"{len(millesimes)} millesime(s) Immeuble sont deja dans {imb_dir}. "
                "La cellule de telechargement ne construit pas batiments_cycles.parquet. "
                "Executez d'abord la cellule B0.1 (run_brique0) et attendez la ligne « Sortie B0 »."
            )
        else:
            cause = (
                f"Aucun imb_tXX.parquet dans {imb_dir}. "
                "La cellule 3 n'a pas encore produit les millesimes, donc la Brique 0 n'a rien a fusionner."
            )
        raise FileNotFoundError(
            "[B1] Entree Brique 0 introuvable : "
            f"{cycles_path}\n{cause}\n"
            f"Contenu de {step0} : {deja or 'dossier vide ou absent.'}"
        )
    out_zapm = base / config.OUT_ZAPM_STATS
    out_classed = base / config.OUT_PRE_CLASSIFIED
    out_anom = base / config.OUT_ANOMALIES_ONLY

    tmp_dir = base / "duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    def _connect():
        return get_duckdb_connection(
            memory=config.DUCKDB_MEMORY, threads=config.DUCKDB_THREADS,
            load_spatial=False, tmp_dir=str(tmp_dir),
        )

    con = _connect()
    cycles_sql = str(cycles_path).replace("\\", "/")
    out_zapm_sql = str(out_zapm).replace("\\", "/")
    out_classed_sql = str(out_classed).replace("\\", "/")
    log_line(
        "B1",
        f"Plafond DuckDB {config.DUCKDB_MEMORY}, {config.DUCKDB_THREADS} thread(s). "
        "Mediane par lots de PM, puis jointure en flux.",
    )

    # --- 1. t0 par ZAPM + durees D_j,i ---
    # Note : t_etudes NULL (Neant permanent) -> t0 ignore NULL ; D utilise T_MAX+1.
    # Chaque lot contient tous les batiments d'un sous-ensemble de PM, donc
    # la mediane et le MAD de ces PM sont complets.
    if force or not checkpoint_ok(out_zapm, con):
        q_zapm = f"""
        WITH base AS (
          SELECT ref_pm, nb_locaux,
            COALESCE(NULLIF(t_raccordable, {t_cens}), {t1}) AS t_end,
            t_etudes AS t_start_raw
          FROM read_parquet('{cycles_sql}')
          WHERE ref_pm IS NOT NULL AND (__BUCKET__)
        ),
        t0 AS (
          SELECT ref_pm, COALESCE(MIN(t_start_raw), {t1}) AS t0_zapm
          FROM base GROUP BY ref_pm
        ),
        dur AS (
          SELECT b.ref_pm AS ref_pm, b.nb_locaux AS nb_locaux,
                 GREATEST(b.t_end - t.t0_zapm, 0) AS duree_q, t.t0_zapm AS t0_zapm
          FROM base b JOIN t0 t ON b.ref_pm = t.ref_pm
        ),
        med AS (
          SELECT ref_pm, COUNT(*) AS nb_batiments_zapm, SUM(nb_locaux) AS nb_locaux_zapm,
                 MEDIAN(duree_q) AS med_duree_zapm, AVG(duree_q) AS mean_duree_zapm,
                 MIN(t0_zapm) AS t0_zapm
          FROM dur GROUP BY ref_pm
        )
        SELECT m.ref_pm, m.nb_batiments_zapm, m.nb_locaux_zapm,
               m.med_duree_zapm, m.mean_duree_zapm, m.t0_zapm,
               MEDIAN(ABS(d.duree_q - m.med_duree_zapm)) AS mad_duree_zapm
        FROM dur d JOIN med m ON d.ref_pm = m.ref_pm
        GROUP BY m.ref_pm, m.nb_batiments_zapm, m.nb_locaux_zapm,
                 m.med_duree_zapm, m.mean_duree_zapm, m.t0_zapm
        """
        log_line("B1", f"Calcul des medianes et MAD sur {cycles_path.name} ({cycles_path.stat().st_size / 1e6:.1f} Mo).")
        con.close()
        write_grouped_buckets(
            connect=_connect,
            render_query=lambda pred: q_zapm.replace("__BUCKET__", pred),
            out_path=out_zapm,
            hash_expr="ref_pm",
            n_buckets=max(1, int(getattr(config, "DUCKDB_AGG_BUCKETS", 8))),
            tag="B1",
            label="stats ZAPM (mediane, MAD)",
            tmp_dir=tmp_dir,
            force=force,
        )
        con = _connect()
        log_line("B1", f"zapm_stats : {count_parquet(con, str(out_zapm))} ZAPM -> {out_zapm.name}")
    else:
        log.info("[B1] Checkpoint zapm_stats existant — SKIP.")

    # --- 2. Classification NOMINAL / ANOMALIE_VITESSE (+ sous-durees) ---
    if force or not checkpoint_ok(out_classed, con):
        # Jointure vers la petite table ZAPM : pas de fenetre PARTITION BY
        # sur les dizaines de millions de batiments.
        q_bat = f"""
        WITH dur AS (
          SELECT c.*,
            z.t0_zapm AS t0_zapm,
            z.med_duree_zapm AS med_duree_zapm,
            z.mad_duree_zapm AS mad_duree_zapm,
            GREATEST(COALESCE(NULLIF(c.t_raccordable, {t_cens}), {t1}) - z.t0_zapm, 0) AS duree_totale_q,
            GREATEST(LEAST(COALESCE(c.t_etudes, {t1}), {t1}) - z.t0_zapm, 0) AS dur_0_1_q,
            GREATEST(
              LEAST(COALESCE(c.t_encours, COALESCE(c.t_etudes, {t1})), {t1})
              - LEAST(COALESCE(c.t_etudes, {t1}), {t1}), 0
            ) AS dur_1_3_q,
            GREATEST(
              COALESCE(NULLIF(c.t_raccordable, {t_cens}), {t1})
              - LEAST(COALESCE(c.t_encours, COALESCE(c.t_etudes, {t1})), {t1}), 0
            ) AS dur_3_4_q
          FROM read_parquet('{cycles_sql}') c
          JOIN read_parquet('{out_zapm_sql}') z ON c.ref_pm = z.ref_pm
        )
        SELECT dur.*,
          (duree_totale_q - med_duree_zapm) AS retard_pur_q,
          (duree_totale_q - med_duree_zapm)
            / GREATEST({config.MAD_NORMALIZER} * COALESCE(mad_duree_zapm, 0), {config.MAD_FLOOR}) AS z_score_robuste,
          CASE WHEN ((duree_totale_q - med_duree_zapm)
                       / GREATEST({config.MAD_NORMALIZER} * COALESCE(mad_duree_zapm, 0), {config.MAD_FLOOR})) >= {k}
                     OR (duree_totale_q - med_duree_zapm) >= {dq}
                THEN 'ANOMALIE_VITESSE' ELSE 'NOMINAL' END AS statut_pre_quadrant
        FROM dur
        """
        log_line("B1", "Classification de chaque batiment (durees, Z robuste, NOMINAL ou ANOMALIE).")
        write_copy_parquet(
            con, q_bat, out_classed, tag="B1", label="classification pre-quadrant",
            watch_dirs=[tmp_dir, out_classed.parent],
        )
        log_line("B1", f"pre_quadrant : {count_parquet(con, str(out_classed))} batiments -> {out_classed.name}")
    else:
        log.info("[B1] Checkpoint pre_quadrant existant — SKIP.")

    # --- 3. Extraction anomalies seules (sas vers Brique 2 / audit manuel) ---
    if force or not checkpoint_ok(out_anom):
        log_line("B1", "Extraction des seules anomalies de vitesse.")
        write_copy_parquet(
            con,
            f"SELECT * FROM read_parquet('{out_classed_sql}') WHERE statut_pre_quadrant = 'ANOMALIE_VITESSE'",
            out_anom,
            tag="B1",
            label="extraction anomalies",
        )
        log_line("B1", f"anomalies : {count_parquet(con, str(out_anom))} -> {out_anom.name}")
    else:
        log.info("[B1] Checkpoint anomalies existant — SKIP.")

    con.close()
    return {"zapm_stats": out_zapm, "pre_classified": out_classed, "anomalies": out_anom}


def compute_national_taux(pre_classified_path: str | Path) -> dict:
    """Taux nationaux tau_IMB et tau_Locaux (+ ventilation individuel/collectif).

      tau_IMB    = P(batiment en anomalie)
      tau_Locaux = sum(L_j * I_anom) / sum(L_j)
    """
    con = get_duckdb_connection(memory="4GB", threads=2, load_spatial=False)
    p = str(pre_classified_path).replace("\\", "/")
    q = f"""
    SELECT COUNT(*) AS n,
      SUM(CASE WHEN statut_pre_quadrant = 'ANOMALIE_VITESSE' THEN 1 ELSE 0 END) AS n_anom,
      SUM(nb_locaux) AS L,
      SUM(CASE WHEN statut_pre_quadrant = 'ANOMALIE_VITESSE' THEN nb_locaux ELSE 0 END) AS L_anom,
      SUM(CASE WHEN nb_locaux <= 2 THEN 1 ELSE 0 END) AS n_ind,
      SUM(CASE WHEN nb_locaux <= 2 AND statut_pre_quadrant = 'ANOMALIE_VITESSE' THEN 1 ELSE 0 END) AS n_ind_anom,
      SUM(CASE WHEN nb_locaux >= 3 THEN 1 ELSE 0 END) AS n_coll,
      SUM(CASE WHEN nb_locaux >= 3 AND statut_pre_quadrant = 'ANOMALIE_VITESSE' THEN 1 ELSE 0 END) AS n_coll_anom,
      SUM(CASE WHEN nb_locaux <= 2 THEN nb_locaux ELSE 0 END) AS L_ind,
      SUM(CASE WHEN nb_locaux <= 2 AND statut_pre_quadrant = 'ANOMALIE_VITESSE' THEN nb_locaux ELSE 0 END) AS L_ind_anom,
      SUM(CASE WHEN nb_locaux >= 3 THEN nb_locaux ELSE 0 END) AS L_coll,
      SUM(CASE WHEN nb_locaux >= 3 AND statut_pre_quadrant = 'ANOMALIE_VITESSE' THEN nb_locaux ELSE 0 END) AS L_coll_anom
    FROM read_parquet('{p}')
    """
    row = con.execute(q).fetchone()
    (n, n_anom, L, L_anom, n_ind, n_ind_anom, n_coll, n_coll_anom,
     L_ind, L_ind_anom, L_coll, L_coll_anom) = row
    con.close()
    safe = lambda a, b: (a / b) if b else 0.0
    return {
        "n_batiments": n, "n_anomalies": n_anom, "tau_IMB": safe(n_anom, n),
        "tau_Locaux": safe(L_anom, L),
        "tau_IMB_individuel": safe(n_ind_anom, n_ind),
        "tau_IMB_collectif": safe(n_coll_anom, n_coll),
        "tau_Locaux_individuel": safe(L_ind_anom, L_ind),
        "tau_Locaux_collectif": safe(L_coll_anom, L_coll),
    }
