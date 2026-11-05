"""Utilitaires IO : connexions DuckDB, dossiers, checkpoints parquet, journal."""

from __future__ import annotations

import logging
import math
import shutil
import threading
import time
from pathlib import Path

logger = logging.getLogger("ftth")


def log_line(tag: str, message: str) -> None:
    """Ligne horodatee, affichee tout de suite dans Jupyter (stdout, flush)."""
    print(f"[{time.strftime('%H:%M:%S')}] [{tag}] {message}", flush=True)


def folder_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for fichier in path.rglob("*"):
        if fichier.is_file():
            try:
                total += fichier.stat().st_size
            except OSError:
                pass
    return total


class _Pulse:
    """Imprime le temps ecoule et la taille des dossiers surveilles toutes les 15 s."""

    def __init__(self, tag: str, label: str, watch: list[Path], interval: float = 15.0):
        self.tag = tag
        self.label = label
        self.watch = watch
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.started = 0.0

    def __enter__(self) -> "_Pulse":
        self.started = time.perf_counter()
        log_line(self.tag, f"{self.label} — demarre. Un point d'etape toutes les {self.interval:.0f} s.")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        elapsed = time.perf_counter() - self.started
        if exc_type is None:
            log_line(self.tag, f"{self.label} — termine en {elapsed:.1f} s ({elapsed / 60:.1f} min).")
        else:
            log_line(self.tag, f"{self.label} — interrompu apres {elapsed:.1f} s : {exc}")

    def _run(self) -> None:
        previous = 0
        while not self._stop.wait(self.interval):
            elapsed = time.perf_counter() - self.started
            total = sum(folder_bytes(p) for p in self.watch)
            debit = (total - previous) / self.interval / 1e6
            previous = total
            details = []
            for chemin in self.watch:
                details.append(f"{chemin.name} {folder_bytes(chemin) / 1e6:.1f} Mo")
            log_line(
                self.tag,
                f"{self.label} — en cours {elapsed:.0f} s — "
                + " — ".join(details)
                + f" — variation {debit:+.1f} Mo/s",
            )


def get_logger() -> logging.Logger:
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def ensure_dirs(*paths: str | Path) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def get_duckdb_connection(
    memory: str = "12GB",
    threads: int = 2,
    load_spatial: bool = True,
    load_httpfs: bool = False,
    db_path: str = ":memory:",
    tmp_dir: str | None = None,
):
    """Connexion DuckDB out-of-core avec extensions optionnelles.

    Plafond aligne sur un VPS 2 coeurs / 20 Go : 2 threads, 12 Go suivis
    par DuckDB, ordre d'insertion non conserve (evite de materialiser
    tout le resultat en RAM). Le debordement va dans ``tmp_dir``.

    Les extensions sont installees au mieux : en environnement sans acces
    reseau, l'installation peut echouer et on degrade gracieusement
    (la Brique 0 bascule alors sur jointure non-spatiale).
    """
    import duckdb

    log = get_logger()
    con = duckdb.connect(database=db_path)
    try:
        con.execute(f"SET threads = {int(threads)};")
    except Exception:
        pass
    try:
        con.execute(f"SET memory_limit = '{memory}';")
    except Exception:
        pass
    try:
        # Indispensable sur les gros COPY : sinon DuckDB bufferise le resultat.
        con.execute("SET preserve_insertion_order = false;")
    except Exception:
        pass
    try:
        con.execute("SET allocator_background_threads = false;")
    except Exception:
        pass
    if tmp_dir:
        try:
            Path(tmp_dir).mkdir(parents=True, exist_ok=True)
            cible = str(tmp_dir).replace("\\", "/")
            con.execute(f"SET temp_directory = '{cible}';")
        except Exception as e:
            log.warning("SET temp_directory ignore : %s", e)
    if load_spatial:
        try:
            con.execute("INSTALL spatial; LOAD spatial;")
        except Exception as e:
            log.warning("Extension DuckDB 'spatial' indisponible (%s).", e)
    if load_httpfs:
        try:
            con.execute("INSTALL httpfs; LOAD httpfs;")
        except Exception as e:
            log.warning("Extension DuckDB 'httpfs' indisponible (%s).", e)
    try:
        con.execute("SET enable_progress_bar = false")
    except Exception:
        pass
    return con


def purge_tree_contents(path: Path) -> int:
    """Supprime le contenu d'un dossier et retourne les octets liberes."""
    if not path.exists():
        return 0
    freed = 0
    for enfant in list(path.iterdir()):
        try:
            if enfant.is_file() or enfant.is_symlink():
                freed += enfant.stat().st_size
                enfant.unlink()
            elif enfant.is_dir():
                freed += folder_bytes(enfant)
                shutil.rmtree(enfant)
        except OSError as exc:
            log_line("IO", f"temporaire non supprime {enfant} : {exc}")
    return freed


def _is_oom(exc: BaseException) -> bool:
    nom = type(exc).__name__.lower()
    texte = str(exc).lower()
    return "outofmemory" in nom or "out of memory" in texte


def _hash_predicate(expr: str, bits: int, value: int) -> str:
    span = 1 << bits
    return f"((hash({expr}) % {span}) + {span}) % {span} = {int(value)}"


def write_grouped_buckets(
    *,
    connect,
    render_query,
    out_path: Path,
    hash_expr: str,
    n_buckets: int,
    tag: str,
    label: str,
    tmp_dir: Path | None = None,
    force: bool = False,
    max_splits: int = 3,
) -> None:
    """Agregat par lots de hash, puis concatenation en flux.

    Chaque lot est un GROUP BY sur une fraction des cles. S'il depasse
    le plafond RAM, il est relance en deux sous-lots. Les lots deja
    ecrits sont repris apres une interruption. ``render_query`` recoit
    un predicat SQL booleen a placer la ou le gabarit contient ``__BUCKET__``.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, int(n_buckets))
    bits0 = 0 if n == 1 else max(1, math.ceil(math.log2(n)))
    parts_dir = out_path.parent / f".{out_path.stem}_lots"
    if force and parts_dir.exists():
        shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    def part_file(bits: int, value: int) -> Path:
        return parts_dir / f"part_{bits:02d}_{value:05d}.parquet"

    def fichier_ok(path: Path) -> bool:
        return path.is_file() and path.stat().st_size > 0

    def covered(bits: int, value: int, depth: int = 0) -> bool:
        if fichier_ok(part_file(bits, value)):
            return True
        if depth >= max_splits:
            return False
        return (
            covered(bits + 1, value, depth + 1)
            and covered(bits + 1, value + (1 << bits), depth + 1)
        )

    def collect_leaves(bits: int, value: int, depth: int, acc: list[Path]) -> None:
        if fichier_ok(part_file(bits, value)):
            acc.append(part_file(bits, value))
            return
        if depth >= max_splits:
            return
        collect_leaves(bits + 1, value, depth + 1, acc)
        collect_leaves(bits + 1, value + (1 << bits), depth + 1, acc)

    def run_one(bits: int, value: int, depth: int) -> None:
        if covered(bits, value):
            log_line(tag, f"{label} — lot deja sur disque, reprise sans recalcul ({value + 1}/{1 << bits}).")
            return
        pred = "TRUE" if bits == 0 else _hash_predicate(hash_expr, bits, value)
        dest = part_file(bits, value)
        partial = parts_dir / f"writing_{bits:02d}_{value:05d}.parquet"
        if partial.exists():
            partial.unlink(missing_ok=True)
        span = 1 << bits
        log_line(tag, f"{label} — lot {value + 1}/{span}.")
        con = connect()
        decouper = False
        try:
            surveilles = [parts_dir]
            if tmp_dir is not None:
                surveilles.append(tmp_dir)
            write_copy_parquet(
                con, render_query(pred), partial,
                tag=tag, label=f"{label} lot {value + 1}/{span}",
                watch_dirs=surveilles,
            )
            partial.replace(dest)
        except Exception as exc:
            if partial.exists():
                partial.unlink(missing_ok=True)
            if _is_oom(exc) and depth < max_splits and bits < 12:
                decouper = True
            else:
                raise
        finally:
            try:
                con.close()
            except Exception:
                pass
            if tmp_dir is not None:
                purge_tree_contents(tmp_dir)
        if decouper:
            log_line(
                tag,
                f"{label} — lot {value + 1}/{span} depasse le plafond RAM. "
                "Il est relance en deux lots plus petits.",
            )
            run_one(bits + 1, value, depth + 1)
            run_one(bits + 1, value + (1 << bits), depth + 1)

    initial = [(0, 0)] if bits0 == 0 else [(bits0, v) for v in range(1 << bits0)]
    log_line(tag, f"{label} — {len(initial)} lot(s) prevus, plafond memoire de la connexion DuckDB.")
    for bits, value in initial:
        run_one(bits, value, 0)

    feuilles: list[Path] = []
    for bits, value in initial:
        collect_leaves(bits, value, 0, feuilles)
    if not feuilles:
        raise RuntimeError(f"{label} : aucun lot n'a ete ecrit dans {parts_dir}")
    glob = str(parts_dir / "part_*.parquet").replace("\\", "/")
    if out_path.exists():
        out_path.unlink()
    log_line(tag, f"{label} — assemblage de {len(feuilles)} lot(s) vers {out_path.name}.")
    con = connect()
    try:
        write_copy_parquet(
            con,
            f"SELECT * FROM read_parquet('{glob}', union_by_name = true)",
            out_path,
            tag=tag,
            label=f"{label} assemblage",
            watch_dirs=[out_path.parent],
        )
    finally:
        try:
            con.close()
        except Exception:
            pass
    shutil.rmtree(parts_dir, ignore_errors=True)


def duckdb_has_spatial(con) -> bool:
    try:
        con.execute("SELECT ST_Point(0, 0);").fetchone()
        return True
    except Exception:
        return False


def count_parquet(con, path: str) -> int:
    try:
        cible = str(path).replace("\\", "/")
        return int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{cible}')").fetchone()[0])
    except Exception:
        return 0


def parquet_columns(con, path: str) -> list[str]:
    try:
        rows = con.execute(f"SELECT * FROM read_parquet('{path}') LIMIT 0").description
        return [r[0] for r in rows]
    except Exception:
        return []


def checkpoint_ok(path: str | Path, con=None) -> bool:
    p = Path(path)
    if not p.exists():
        return False
    # Accepte fichier unique ou dossier partitionne (glob interne).
    if p.is_dir():
        return any(p.glob("*.parquet"))
    if p.suffix != ".parquet":
        return p.stat().st_size > 0
    if p.stat().st_size == 0:
        return False
    if con is not None:
        try:
            n = con.execute(f"SELECT COUNT(*) FROM read_parquet('{str(p).replace(chr(92), '/')}')").fetchone()[0]
            return int(n) > 0
        except Exception:
            return False
    return True


def write_copy_parquet(
    con,
    query: str,
    out_path: str | Path,
    tag: str = "SQL",
    label: str = "ecriture parquet",
    watch_dirs: list[Path] | None = None,
) -> None:
    """Ecrit un parquet et imprime un point d'etape tant que le COPY tourne."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cible = str(out).replace("\\", "/")
    surveilles = [out.parent]
    if watch_dirs:
        surveilles.extend(watch_dirs)
    with _Pulse(tag, label, surveilles):
        con.execute(f"COPY ({query}) TO '{cible}' (FORMAT PARQUET, COMPRESSION ZSTD);")
    if out.is_file():
        log_line(tag, f"{label} — fichier {out.name} : {out.stat().st_size / 1e6:.1f} Mo.")
