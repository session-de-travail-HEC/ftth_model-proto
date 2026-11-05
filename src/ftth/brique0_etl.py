"""Brique 0 — ETL geomatique & temporel (fusion des 3 sources -> table condensee).

Entree : 3 sources brutes
  A. batiments physiques (BAN/BD TOPO) : existence a t=0 (etat Neant = 0)
  B. ZAPM/PM Arcep (contours + PM) : polygones ref_pm + armoires PM
  C. 32 millesimes IMB trimestriels Arcep : etat_imb(t) + ref_pm declare + motif

Sortie : ``batiments_cycles.parquet`` — 1 ligne = 1 batiment avec ses
trimestres de premier passage a chaque jalon reglementaire :

  t_etudes     = min{t | etat in {etudes, programme, en_cours, rad, raccordable}}
  t_programme  = min{t | etat in {programme, en_cours, rad, raccordable}}
  t_encours    = min{t | etat in {en_cours, rad, raccordable}}
  t_raccordable= min{t | etat = raccordable} (99 si jamais, censure a droite)
  ever_rad     = max_t I(etat = raccordable_demande)
  duree_en_rad_q = sum_t I(etat = raccordable_demande)

Regles :
  - filtrage hors ZTD (zones B_AMII/B_AMEL/C_RIP uniquement) ;
  - ancrage ref_pm = LAST(ref_pm ORDER BY trimestre), flag has_pm_reconfigured ;
  - ref_pm final = COALESCE(ref_pm_arcep_final, ref_pm_geographique) ;
  - id_imb final = COALESCE(id_imb_arcep, 'NEANT*' || id_ban).
"""

from __future__ import annotations

from pathlib import Path

from .config import FTTHConfig
from .io_utils import (
    checkpoint_ok,
    count_parquet,
    get_duckdb_connection,
    get_logger,
    parquet_columns,
    purge_tree_contents,
    write_copy_parquet,
    write_grouped_buckets,
)

# Plus d'un PM distinct, sans COUNT(DISTINCT).
# MIN/MAX sont des agregats qui debordent sur disque. COUNT(DISTINCT) gardait
# un ensemble en RAM et saturait le plafond (erreur 256 Kio a 13 Gio / 13 Gio).
# La sortie n'utilise que « plus d'un PM » : 2 signifie « 2 ou davantage ».
_N_PM_DISTINCTS_SQL = """
CASE
  WHEN COUNT(ref_pm) = 0 THEN 0
  WHEN MIN(ref_pm) IS NOT DISTINCT FROM MAX(ref_pm) THEN 1
  ELSE 2
END"""

# Aliases toleres pour la normalisation des colonnes IMB reelles.
IMB_COLUMN_ALIASES = {
    "id_imb": ["id_imb", "id_immeuble", "imb_id", "idimmeuble", "cle_imb"],
    "id_ban": ["id_ban", "cle_interop_ban", "idban", "cle_ban", "ban_id"],
    "code_insee": ["code_insee", "insee", "codeinsee", "code_commune"],
    "ref_pm": ["ref_pm", "refpm", "id_pm", "code_pm", "pm_ref", "ref_zapm"],
    "operateur_infra": ["operateur_infra", "nom_oi", "operateur", "oi", "nom_operateur"],
    "etat_imb": ["etat_imb", "etat", "statut", "statut_imb", "etat_/deployment", "etat_deploiement"],
    "nb_locaux": ["nb_locaux", "nblocaux", "nb_logements", "locaux", "nb_lignes"],
    "motif_blocage": ["motif_blocage", "motif", "motif_refus", "cause_blocage", "motif_arcep"],
    "trimestre": ["trimestre", "t", "periode", "trimestre_idx"],
    "x_l93": ["x_l93", "x", "coord_x", "lambert_x"],
    "y_l93": ["y_l93", "y", "coord_y", "lambert_y"],
}

ETAT_ALIASES = {
    "etudes": ["etudes", "etude", "etudes_realisees", "1", "e"],
    "programme": ["programme", "programmee", "programmes", "2", "p"],
    "en_cours": ["en_cours", "encours", "en-cours", "en_cours_deploiement", "3", "ec"],
    "raccordable_demande": ["raccordable_demande", "rad", "raccordable-sur-demande", "3.5", "rd"],
    "raccordable": ["raccordable", "racco", "4", "r"],
    "neant": ["neant", "neant_0", "0", "absent", "non_renseigne"],
}


def normalize_etat_sql(col: str) -> str:
    """Expression SQL normalisant un etat brut vers le vocabulaire canonique."""
    lowers = f"LOWER(TRIM(CAST({col} AS VARCHAR)))"
    cases = []
    for canon, aliases in ETAT_ALIASES.items():
        in_list = ", ".join(f"'{a}'" for a in aliases)
        cases.append(f"WHEN {lowers} IN ({in_list}) THEN '{canon}'")
    return "CASE " + " ".join(cases) + f" ELSE {lowers} END"


def resolve_column(available: list[str], candidates: list[str]) -> str | None:
    low = {c.lower(): c for c in available}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def build_imb_union_view(con, imb_glob: str, trimestre_fallback: int | None = None) -> str:
    """Cree une vue normalisee sur l'empilement des millesimes (glob parquet/csv).

    Retourne le nom de la vue. Gere l'absence de colonne ``trimestre``
    (cas d'un fichier unique) via ``trimestre_fallback``.
    """
    log = get_logger()
    cols = parquet_columns(con, imb_glob)
    if not cols:
        # Peut-etre un glob CSV.
        try:
            cols = [r[0] for r in con.execute(f"SELECT * FROM read_csv_auto('{imb_glob}') LIMIT 0").description]
        except Exception:
            cols = []
    resolved = {}
    for canon, aliases in IMB_COLUMN_ALIASES.items():
        resolved[canon] = resolve_column(cols, aliases) if cols else None
    if resolved["trimestre"] is None and trimestre_fallback is not None:
        log.warning("Colonne trimestre absente, fallback t=%s.", trimestre_fallback)

    def col(canon: str, default_sql: str = "NULL") -> str:
        c = resolved.get(canon)
        return f'"{c}"' if c else default_sql

    etat_expr = (
        normalize_etat_sql(col("etat_imb", "'neant'"))
        if resolved.get("etat_imb")
        else "'neant'"
    )
    tri_expr = col("trimestre", str(trimestre_fallback) if trimestre_fallback else "NULL")
    query = f"""
    SELECT
      CAST({col('id_imb')} AS VARCHAR) AS id_imb,
      CAST({col('id_ban')} AS VARCHAR) AS id_ban,
      CAST({col('code_insee')} AS VARCHAR) AS code_insee,
      CAST({col('ref_pm')} AS VARCHAR) AS ref_pm,
      CAST({col('operateur_infra')} AS VARCHAR) AS operateur_infra,
      {etat_expr} AS etat_imb,
      CAST({col('nb_locaux', '1')} AS INTEGER) AS nb_locaux,
      CAST({col('motif_blocage', "'AUCUN'")} AS VARCHAR) AS motif_blocage,
      CAST({tri_expr} AS INTEGER) AS trimestre,
      CAST({col('x_l93')} AS DOUBLE) AS x_l93,
      CAST({col('y_l93')} AS DOUBLE) AS y_l93
    FROM read_parquet('{imb_glob}')
    """
    # Fallback CSV si read_parquet echoue (detecte a l'execution).
    # LIMIT 0 : on verifie seulement que la vue se construit, sans compter
    # les centaines de millions de lignes des millesimes.
    try:
        con.execute(f"CREATE OR REPLACE TEMP VIEW imb_union AS {query}")
        con.execute("SELECT * FROM imb_union LIMIT 0").fetchall()
    except Exception:
        query_csv = query.replace("read_parquet(", "read_csv_auto(")
        con.execute(f"CREATE OR REPLACE TEMP VIEW imb_union AS {query_csv}")
    return "imb_union"


def _log_b0(message: str) -> None:
    """Journal visible immediatement dans une cellule Jupyter."""
    import time
    print(f"[{time.strftime('%H:%M:%S')}] [B0] {message}", flush=True)


def _sql_path(path: Path) -> str:
    return str(path).replace("\\", "/")


def _parquet_inventory(path: Path) -> dict:
    """Taille disque et nombre de lignes (metadonnees Parquet, sans relire le fichier)."""
    size = path.stat().st_size if path.is_file() else 0
    rows = None
    try:
        import pyarrow.parquet as pq
        rows = int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:
        rows = None
    return {"path": path, "octets": size, "lignes": rows}


def _fmt_mo(octets: int) -> str:
    return f"{octets / 1e6:.1f} Mo"


def _fmt_lignes(n: int | None) -> str:
    return f"{n:,}".replace(",", " ") if n is not None else "lignes inconnues"


def run_brique0(
    config: FTTHConfig | None = None,
    base_dir: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Execute la Brique 0 et retourne le chemin de ``batiments_cycles.parquet``.

    Deux chemins d'affectation spatiale :
      1. Reel (GPKG) : ST_Intersects(centroid BAT, polygone ZAPM) via DuckDB spatial.
      2. Degrade (parquet) : jointure sur ref_pm_geo pre-calcule (demo/tests,
         ou BAN deja projetee), ou jointure sur ref_pm declare Arcep.
    """
    from .config import FTTHConfig as _C

    config = config or _C(BASE_DIR=Path(base_dir) if base_dir else Path("data"))
    if base_dir is not None:
        config.BASE_DIR = Path(base_dir)
    log = get_logger()
    base = Path(config.BASE_DIR)

    import time
    t_run = time.perf_counter()
    out_path = base / config.OUT_BATIMENTS_CYCLES
    _log_b0(f"Initialisation. Dossier donnees : {base.resolve()}")
    _log_b0(f"Sortie visee : {out_path}")
    _log_b0(f"FORCE = {force}. Memoire DuckDB = {config.DUCKDB_MEMORY}, threads = {config.DUCKDB_THREADS}.")
    _log_b0(f"Fenetre temporelle t = {config.T_MIN} .. {config.T_MAX}. Zones retenues : {', '.join(config.RETAINED_ZONES)}.")

    imb_dir = base / "raw_data" / "01_arcep_imb_trimestriels"
    millesimes = sorted(imb_dir.glob("imb_t*.parquet"))
    _log_b0(f"Recherche des millesimes Immeuble dans {imb_dir}")
    if not millesimes:
        _log_b0("AUCUN imb_tXX.parquet. La cellule 3 n'a pas encore ecrit les millesimes.")
    total_lignes_imb = 0
    total_octets_imb = 0
    for i, fichier in enumerate(millesimes, start=1):
        info = _parquet_inventory(fichier)
        total_octets_imb += info["octets"]
        if info["lignes"] is not None:
            total_lignes_imb += info["lignes"]
        _log_b0(
            f"  millesime {i}/{len(millesimes)}  {fichier.name:16}  "
            f"{_fmt_lignes(info['lignes']):>16} lignes  {_fmt_mo(info['octets']):>10}"
        )
    _log_b0(
        f"Millesimes trouves : {len(millesimes)}. "
        f"Volume cumule {_fmt_mo(total_octets_imb)}, {_fmt_lignes(total_lignes_imb)} lignes."
    )
    if not millesimes:
        raise FileNotFoundError(
            f"[B0] Aucun millesime dans {imb_dir}. Lancez la cellule 3 avant B0.1."
        )

    for libelle, chemin in (
        ("zonage communal", base / config.RAW_ZONAGE_PARQUET),
        ("ZAPM parquet", base / config.RAW_ZAPM_PARQUET_FALLBACK),
        ("ZAPM gpkg", base / config.RAW_ZAPM_GPKG),
        ("BAN", base / config.RAW_BAN_PARQUET),
        ("BD TOPO gpkg", base / config.RAW_BDTOPO_GPKG),
    ):
        if chemin.is_file():
            info = _parquet_inventory(chemin) if chemin.suffix == ".parquet" else {"lignes": None, "octets": chemin.stat().st_size}
            _log_b0(f"TROUVE  {libelle:16}  {_fmt_mo(info['octets']):>10}  {_fmt_lignes(info['lignes'])}  {chemin.name}")
        else:
            _log_b0(f"ABSENT  {libelle:16}  {chemin}")

    tmp_dir = Path(config.DUCKDB_TMP_DIR) if config.DUCKDB_TMP_DIR else base / "duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    _log_b0(f"Nettoyage des temporaires DuckDB : {tmp_dir}")
    freed = purge_tree_contents(tmp_dir)
    _log_b0(f"Temporaires liberes : {_fmt_mo(freed)}.")
    n_lots = max(1, int(getattr(config, "DUCKDB_AGG_BUCKETS", 8)))
    _log_b0(
        f"Plafond DuckDB {config.DUCKDB_MEMORY}, {config.DUCKDB_THREADS} thread(s), "
        f"{n_lots} lots de batiments. "
        "Le process vise moins de 18 Go."
    )
    con = get_duckdb_connection(
        memory=config.DUCKDB_MEMORY, threads=config.DUCKDB_THREADS,
        load_spatial=True, tmp_dir=str(tmp_dir),
    )

    if not force and checkpoint_ok(out_path, con):
        n_deja = count_parquet(con, _sql_path(out_path))
        _log_b0(f"CHECKPOINT deja present : {n_deja} lignes, {_fmt_mo(out_path.stat().st_size)}. Fusion non relancee.")
        _log_b0("Pour recalculer, relancez B0.1 avec FORCE = True dans la cellule de parametres.")
        con.close()
        return out_path
    _log_b0("Pas de checkpoint exploitable : la fusion va etre calculee.")

    imb_glob = _sql_path(base / config.RAW_IMB_GLOB)
    zonage_path = base / config.RAW_ZONAGE_PARQUET
    zapm_gpkg = base / config.RAW_ZAPM_GPKG
    zapm_parquet = base / config.RAW_ZAPM_PARQUET_FALLBACK
    ban_parquet = base / config.RAW_BAN_PARQUET
    bdtopo_gpkg = base / config.RAW_BDTOPO_GPKG

    if not zonage_path.exists():
        raise FileNotFoundError(f"[B0] Referentiel zonage introuvable : {zonage_path}")
    retained = ", ".join(f"'{z}'" for z in config.RETAINED_ZONES)
    t_max, t_cens = config.T_MAX, config.T_CENSORE_CODE

    # --- Vue IMB normalisee ---
    build_imb_union_view(con, imb_glob)

    # --- ZAPM hors ZTD : GPKG reel si present, sinon fallback parquet ---
    use_spatial = False
    use_single_agg = False
    if zapm_gpkg.exists():
        try:
            con.execute(f"SELECT COUNT(*) FROM ST_Read('{zapm_gpkg}') LIMIT 1").fetchone()
            use_spatial = True
            _log_b0(f"Contours ZAPM GPKG lisibles : {zapm_gpkg.name}. Chemin spatial active.")
        except Exception as e:
            _log_b0(f"ST_Read du GPKG impossible ({e}). Bascule sur le parquet ZAPM.")

    if use_spatial:
        zapm_cte = f"""
        zapm_hors_ztd AS (
          SELECT z.ref_pm, z.operateur_infra, z.code_insee_pm,
                 ref.zone_reglementaire,
                 z.geom_polygon AS geom_zapm, z.geom_point_pm AS geom_pm
          FROM ST_Read('{zapm_gpkg}') z
          INNER JOIN read_parquet('{zonage_path}') ref
            ON z.code_insee_pm = ref.code_insee
          WHERE ref.zone_reglementaire IN ({retained})
        )"""
        if bdtopo_gpkg.exists():
            bat_src = f"ST_Read('{bdtopo_gpkg}')"
            bat_select = f"""
            batiments_affectes AS (
              SELECT b.id_ban, b.code_insee,
                     CAST(COALESCE(b.nb_locaux_ban, b.nb_logements, 1) AS INTEGER) AS nb_locaux_init,
                     z.ref_pm AS ref_pm_geo, z.operateur_infra, z.zone_reglementaire,
                     ST_Distance(ST_Centroid(b.geom), z.geom_pm) AS dist_pm_m
              FROM {bat_src} b
              INNER JOIN zapm_hors_ztd z
                ON ST_Intersects(ST_Centroid(b.geom), z.geom_zapm)
            )"""
        elif ban_parquet.exists():
            # BAN avec x/y mais sans geom : on reconstruit le point.
            bat_select = f"""
            batiments_affectes AS (
              SELECT b.id_ban, b.code_insee,
                     CAST(COALESCE(b.nb_locaux, 1) AS INTEGER) AS nb_locaux_init,
                     z.ref_pm AS ref_pm_geo, z.operateur_infra, z.zone_reglementaire,
                     ST_Distance(ST_Point(b.x_l93, b.y_l93), z.geom_pm) AS dist_pm_m
              FROM read_parquet('{ban_parquet}') b
              INNER JOIN zapm_hors_ztd z
                ON ST_Intersects(ST_Point(b.x_l93, b.y_l93), z.geom_zapm)
              WHERE b.x_l93 IS NOT NULL AND b.y_l93 IS NOT NULL
            )"""
        else:
            raise FileNotFoundError("[B0] Ni BD TOPO GPKG ni BAN parquet trouves.")
    else:
        # --- Mode degrade (demo / hors-ligne) : pas de jointure spatiale ---
        if zapm_parquet.exists() and ban_parquet.exists():
            _log_b0("Chemin retenu : BAN + parquet ZAPM (jointure sur ref_pm, sans polygone).")
            zapm_cte = f"""
            zapm_hors_ztd AS (
              SELECT z.ref_pm, z.operateur_infra, z.code_insee_pm,
                     ref.zone_reglementaire, z.x_pm_l93, z.y_pm_l93
              FROM read_parquet('{zapm_parquet}') z
              INNER JOIN read_parquet('{zonage_path}') ref
                ON z.code_insee_pm = ref.code_insee
              WHERE ref.zone_reglementaire IN ({retained})
            )"""
            ban_cols = [c.lower() for c in parquet_columns(con, str(ban_parquet))]
            if "ref_pm_geo" in ban_cols:
                bat_select = f"""
                batiments_affectes AS (
                  SELECT b.id_ban, b.code_insee,
                         CAST(COALESCE(b.nb_locaux, 1) AS INTEGER) AS nb_locaux_init,
                         b.ref_pm_geo AS ref_pm_geo,
                         COALESCE(z.operateur_infra, 'NON_RENSEIGNE') AS operateur_infra,
                         COALESCE(z.zone_reglementaire, 'C_RIP') AS zone_reglementaire,
                         CAST(COALESCE(b.dist_pm_m,
                           SQRT(POWER(COALESCE(b.x_l93, 0) - COALESCE(z.x_pm_l93, 0), 2)
                                + POWER(COALESCE(b.y_l93, 0) - COALESCE(z.y_pm_l93, 0), 2)), 0) AS DOUBLE) AS dist_pm_m,
                         CAST(COALESCE(b.part_aerien_troncon, 0.0) AS DOUBLE) AS part_aerien_troncon,
                         CAST(COALESCE(b.dist_voisin_m, 25.0) AS DOUBLE) AS dist_voisin_m
                  FROM read_parquet('{ban_parquet}') b
                  LEFT JOIN zapm_hors_ztd z ON b.ref_pm_geo = z.ref_pm
                )"""
            else:
                # BAN sans affectation : rattachement via le ref_pm declare Arcep (LAST).
                bat_select = f"""
                dernier_pm_arcep AS (
                  SELECT id_ban, LAST(ref_pm ORDER BY trimestre) AS ref_pm_last
                  FROM imb_union WHERE ref_pm IS NOT NULL GROUP BY id_ban
                ),
                batiments_affectes AS (
                  SELECT b.id_ban, b.code_insee,
                         CAST(COALESCE(b.nb_locaux, 1) AS INTEGER) AS nb_locaux_init,
                         d.ref_pm_last AS ref_pm_geo,
                         COALESCE(z.operateur_infra, 'NON_RENSEIGNE') AS operateur_infra,
                         COALESCE(z.zone_reglementaire, 'C_RIP') AS zone_reglementaire,
                         0.0 AS dist_pm_m, 0.0 AS part_aerien_troncon, 25.0 AS dist_voisin_m
                  FROM read_parquet('{ban_parquet}') b
                  LEFT JOIN dernier_pm_arcep d ON b.id_ban = d.id_ban
                  LEFT JOIN zapm_hors_ztd z ON d.ref_pm_last = z.ref_pm
                  WHERE d.ref_pm_last IS NOT NULL
                )"""
        else:
            # Chemin donnees reelles : les millesimes IPE portent deja pm_ref.
            # La zone vient du referentiel communal (commune du PM, sinon du batiment).
            # La distance est euclidienne en Lambert-93 vers le centroide ZAPM.
            _log_b0("Chemin retenu : IPE Arcep (pm_ref declare + zone communale, hors ZTD).")
            _log_b0("Distance au PM : euclidienne Lambert-93 vers le centroide ZAPM, si les coordonnees existent.")
            if zapm_parquet.exists():
                zapm_cte = f"""
                zapm_hors_ztd AS (
                  SELECT z.ref_pm, z.operateur_infra, z.code_insee_pm,
                         ref.zone_reglementaire AS zone_pm,
                         z.x_pm_l93, z.y_pm_l93
                  FROM read_parquet('{zapm_parquet}') z
                  LEFT JOIN read_parquet('{zonage_path}') ref
                    ON z.code_insee_pm = ref.code_insee
                )"""
                dist_sql = """CASE WHEN b.x_l93 IS NOT NULL AND z.x_pm_l93 IS NOT NULL
                    THEN SQRT(POWER(b.x_l93 - z.x_pm_l93, 2) + POWER(b.y_l93 - z.y_pm_l93, 2))
                    ELSE 0.0 END"""
                zapm_join = "LEFT JOIN zapm_hors_ztd z ON b.ref_pm_geo = z.ref_pm"
                zone_sql = "COALESCE(z.zone_pm, ref.zone_reglementaire, 'INCONNU')"
                oi_sql = "COALESCE(NULLIF(b.operateur_imb, ''), z.operateur_infra, 'NON_RENSEIGNE')"
            else:
                zapm_cte = "zapm_hors_ztd AS (SELECT NULL::VARCHAR AS ref_pm WHERE FALSE)"
                dist_sql = "0.0"
                zapm_join = ""
                zone_sql = "COALESCE(ref.zone_reglementaire, 'INCONNU')"
                oi_sql = "COALESCE(NULLIF(b.operateur_imb, ''), 'NON_RENSEIGNE')"
            # Une seule agregation par batiment : l'ancien code relisait les
            # 33 millesimes une deuxieme fois pour l'historique des jalons.
            use_single_agg = True
            if zapm_parquet.exists():
                dist_sql = """CASE WHEN a.x_last IS NOT NULL AND z.x_pm_l93 IS NOT NULL
                    THEN SQRT(POWER(a.x_last - z.x_pm_l93, 2) + POWER(a.y_last - z.y_pm_l93, 2))
                    ELSE 0.0 END"""
                zapm_join = "LEFT JOIN zapm_hors_ztd z ON a.ref_pm_arcep_final = z.ref_pm"
                zone_sql = "COALESCE(z.zone_pm, ref.zone_reglementaire, 'INCONNU')"
                oi_sql = "COALESCE(NULLIF(a.operateur_imb, ''), z.operateur_infra, 'NON_RENSEIGNE')"
            bat_select = f"""
            agg AS (
              SELECT id_ban,
                arg_max(id_imb, trimestre) AS id_imb_arcep,
                arg_max(ref_pm, trimestre) AS ref_pm_arcep_final,
                {_N_PM_DISTINCTS_SQL} AS n_pm_distincts,
                MAX(nb_locaux) AS nb_locaux_arcep,
                MIN(CASE WHEN etat_imb IN ('etudes','programme','en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_etudes,
                MIN(CASE WHEN etat_imb IN ('programme','en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_programme,
                MIN(CASE WHEN etat_imb IN ('en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_encours,
                MIN(CASE WHEN etat_imb = 'raccordable' THEN trimestre END) AS t_racc_obs,
                MAX(CASE WHEN etat_imb = 'raccordable_demande' THEN 1 ELSE 0 END) AS ever_rad,
                SUM(CASE WHEN etat_imb = 'raccordable_demande' THEN 1 ELSE 0 END) AS duree_en_rad_q,
                arg_max(motif_blocage, trimestre) AS motif_blocage_arcep,
                arg_max(code_insee, trimestre) AS code_insee,
                CAST(COALESCE(MAX(nb_locaux), 1) AS INTEGER) AS nb_locaux_init,
                arg_max(ref_pm, trimestre) AS ref_pm_geo,
                arg_max(operateur_infra, trimestre) AS operateur_imb,
                arg_max(x_l93, trimestre) AS x_last,
                arg_max(y_l93, trimestre) AS y_last
              FROM imb_union
              WHERE id_ban IS NOT NULL
                AND (__BUCKET__)
              GROUP BY id_ban
            ),
            batiments_affectes AS (
              SELECT a.id_ban, a.code_insee, a.nb_locaux_init, a.ref_pm_geo,
                {oi_sql} AS operateur_infra,
                {zone_sql} AS zone_reglementaire,
                CAST({dist_sql} AS DOUBLE) AS dist_pm_m,
                0.0 AS part_aerien_troncon,
                25.0 AS dist_voisin_m,
                a.id_imb_arcep, a.ref_pm_arcep_final, a.n_pm_distincts,
                a.nb_locaux_arcep, a.t_etudes, a.t_programme, a.t_encours,
                a.t_racc_obs, a.ever_rad, a.duree_en_rad_q, a.motif_blocage_arcep
              FROM agg a
              {zapm_join}
              LEFT JOIN read_parquet('{zonage_path}') ref ON a.code_insee = ref.code_insee
              WHERE a.ref_pm_arcep_final IS NOT NULL
                AND {zone_sql} IN ({retained})
            )"""

    has_extra_cols = "part_aerien_troncon" in bat_select

    if use_single_agg:
        query = f"""
        WITH {zapm_cte},
        {bat_select}
        SELECT
          g.id_ban AS id_ban,
          COALESCE(g.id_imb_arcep, 'NEANT*' || g.id_ban) AS id_imb,
          g.ref_pm_geo AS ref_pm,
          g.code_insee AS code_insee,
          CASE WHEN SUBSTR(g.code_insee, 1, 2) IN ('97','98') THEN SUBSTR(g.code_insee, 1, 3)
               ELSE SUBSTR(g.code_insee, 1, 2) END AS code_dept,
          g.zone_reglementaire AS zone_reglementaire,
          COALESCE(NULLIF(g.nb_locaux_arcep, 0), g.nb_locaux_init, 1) AS nb_locaux,
          g.t_etudes AS t_etudes, g.t_programme AS t_programme, g.t_encours AS t_encours,
          COALESCE(g.t_racc_obs, {t_cens}) AS t_raccordable,
          CASE WHEN COALESCE(g.t_racc_obs, {t_cens}) = {t_cens} THEN 1 ELSE 0 END AS is_right_censored,
          COALESCE(g.ever_rad, 0) AS ever_rad,
          COALESCE(g.duree_en_rad_q, 0) AS duree_en_rad_q,
          COALESCE(g.motif_blocage_arcep, 'AUCUN') AS motif_blocage_arcep,
          g.operateur_infra AS operateur_infra,
          CAST(COALESCE(g.dist_pm_m, 0) AS DOUBLE) AS dist_pm_m,
          CASE WHEN COALESCE(g.n_pm_distincts, 1) > 1 THEN 1 ELSE 0 END AS has_pm_reconfigured,
          CAST(COALESCE(g.part_aerien_troncon, 0.0) AS DOUBLE) AS part_aerien_troncon,
          CAST(COALESCE(g.dist_voisin_m, 25.0) AS DOUBLE) AS dist_voisin_m
        FROM batiments_affectes g
        """
    else:
        query = f"""
    WITH {zapm_cte},
    {bat_select},
    historique AS (
      SELECT id_ban,
        LAST(id_imb ORDER BY trimestre) AS id_imb_arcep,
        LAST(ref_pm ORDER BY trimestre) AS ref_pm_arcep_final,
        {_N_PM_DISTINCTS_SQL} AS n_pm_distincts,
        MAX(nb_locaux) AS nb_locaux_arcep,
        MIN(CASE WHEN etat_imb IN ('etudes','programme','en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_etudes,
        MIN(CASE WHEN etat_imb IN ('programme','en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_programme,
        MIN(CASE WHEN etat_imb IN ('en_cours','raccordable_demande','raccordable') THEN trimestre END) AS t_encours,
        MIN(CASE WHEN etat_imb = 'raccordable' THEN trimestre END) AS t_racc_obs,
        MAX(CASE WHEN etat_imb = 'raccordable_demande' THEN 1 ELSE 0 END) AS ever_rad,
        SUM(CASE WHEN etat_imb = 'raccordable_demande' THEN 1 ELSE 0 END) AS duree_en_rad_q,
        LAST(motif_blocage ORDER BY trimestre) AS motif_blocage_arcep
      FROM imb_union
      WHERE id_ban IS NOT NULL
      GROUP BY id_ban
    )
    SELECT
      g.id_ban AS id_ban,
      COALESCE(h.id_imb_arcep, 'NEANT*' || g.id_ban) AS id_imb,
      COALESCE(h.ref_pm_arcep_final, g.ref_pm_geo) AS ref_pm,
      g.code_insee AS code_insee,
      CASE WHEN SUBSTR(g.code_insee, 1, 2) IN ('97','98') THEN SUBSTR(g.code_insee, 1, 3)
           ELSE SUBSTR(g.code_insee, 1, 2) END AS code_dept,
      g.zone_reglementaire AS zone_reglementaire,
      COALESCE(NULLIF(h.nb_locaux_arcep, 0), g.nb_locaux_init, 1) AS nb_locaux,
      h.t_etudes AS t_etudes, h.t_programme AS t_programme, h.t_encours AS t_encours,
      COALESCE(h.t_racc_obs, {t_cens}) AS t_raccordable,
      CASE WHEN COALESCE(h.t_racc_obs, {t_cens}) = {t_cens} THEN 1 ELSE 0 END AS is_right_censored,
      COALESCE(h.ever_rad, 0) AS ever_rad,
      COALESCE(h.duree_en_rad_q, 0) AS duree_en_rad_q,
      COALESCE(h.motif_blocage_arcep, 'AUCUN') AS motif_blocage_arcep,
      g.operateur_infra AS operateur_infra,
      CAST(COALESCE(g.dist_pm_m, 0) AS DOUBLE) AS dist_pm_m,
      CASE WHEN COALESCE(h.n_pm_distincts, 1) > 1 THEN 1 ELSE 0 END AS has_pm_reconfigured
      {", CAST(COALESCE(g.part_aerien_troncon, 0.0) AS DOUBLE) AS part_aerien_troncon, CAST(COALESCE(g.dist_voisin_m, 25.0) AS DOUBLE) AS dist_voisin_m" if has_extra_cols else ", 0.0 AS part_aerien_troncon, 25.0 AS dist_voisin_m"}
    FROM batiments_affectes g
    LEFT JOIN historique h ON g.id_ban = h.id_ban
    WHERE COALESCE(h.ref_pm_arcep_final, g.ref_pm_geo) IS NOT NULL
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _log_b0("Debut de la fusion. Etapes internes : pivoter les etats, ancrer le PM, exclure les ZTD, ecrire le parquet.")
    _log_b0(f"Entree estimee : {_fmt_lignes(total_lignes_imb)} lignes imb sur {len(millesimes)} fichiers.")
    _log_b0("DuckDB ecrit le parquet seulement a la fin de chaque lot. Un point d'etape s'affiche toutes les 15 s.")
    _log_b0("Le changement de PM est detecte par min/max, pas par un ensemble distinct garde en RAM.")
    t_fusion = time.perf_counter()
    if use_single_agg and n_lots > 1:
        # La connexion d'inventaire ne sert plus : un lot = une connexion,
        # fermee avant le lot suivant, pour rendre la RAM au systeme.
        con.close()
        imb_glob_local = imb_glob

        def _connect():
            c = get_duckdb_connection(
                memory=config.DUCKDB_MEMORY, threads=config.DUCKDB_THREADS,
                load_spatial=True, tmp_dir=str(tmp_dir),
            )
            build_imb_union_view(c, imb_glob_local)
            return c

        write_grouped_buckets(
            connect=_connect,
            render_query=lambda pred: query.replace("__BUCKET__", pred),
            out_path=out_path,
            hash_expr="id_ban",
            n_buckets=n_lots,
            tag="B0",
            label="fusion batiments_cycles",
            tmp_dir=tmp_dir,
            force=force,
        )
        con = _connect()
    else:
        if "__BUCKET__" in query:
            query = query.replace("__BUCKET__", "TRUE")
        write_copy_parquet(
            con, query, out_path,
            tag="B0",
            label="fusion batiments_cycles",
            watch_dirs=[tmp_dir, out_path.parent],
        )
    elapsed = time.perf_counter() - t_fusion
    n = count_parquet(con, _sql_path(out_path))
    taille = out_path.stat().st_size if out_path.is_file() else 0
    rythme = (n / elapsed) if elapsed > 0 else 0
    _log_b0(f"Fusion terminee en {elapsed:.1f} s ({elapsed / 60:.1f} min).")
    _log_b0(f"Sortie : {n} batiments, {_fmt_mo(taille)}, {rythme:,.0f} batiments/s.".replace(",", " "))
    _log_b0(f"Duree totale B0 (inventaire + fusion) : {time.perf_counter() - t_run:.1f} s.")
    _log_b0(f"Fichier : {out_path}")
    con.close()
    return out_path


def validate_brique0_output(path: str | Path) -> dict:
    """Controles d'integrite de la sortie Brique 0 (cles, jalons monotones, ZTD)."""
    p = str(path).replace("\\", "/")
    con = get_duckdb_connection(memory="4GB", threads=2, load_spatial=False)
    checks: dict = {}
    checks["n_lignes"] = con.execute(f"SELECT COUNT(*) FROM read_parquet('{p}')").fetchone()[0]
    checks["n_batiments_uniques"] = con.execute(f"SELECT COUNT(DISTINCT id_ban) FROM read_parquet('{p}')").fetchone()[0]
    checks["n_zapm"] = con.execute(f"SELECT COUNT(DISTINCT ref_pm) FROM read_parquet('{p}')").fetchone()[0]
    checks["part_censures"] = con.execute(f"SELECT AVG(is_right_censored) FROM read_parquet('{p}')").fetchone()[0]
    checks["jalons_non_monotones"] = con.execute(
        f"""SELECT COUNT(*) FROM read_parquet('{p}')
        WHERE (t_programme IS NOT NULL AND t_etudes IS NOT NULL AND t_programme < t_etudes)
           OR (t_encours IS NOT NULL AND t_programme IS NOT NULL AND t_encours < t_programme)"""
    ).fetchone()[0]
    checks["zones"] = con.execute(f"SELECT DISTINCT zone_reglementaire FROM read_parquet('{p}')").fetchall()
    con.close()
    return checks
