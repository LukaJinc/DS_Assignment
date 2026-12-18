"""Local Delta store (delta-rs, no Spark). Partitioned tables carry a string column `as_of_date` (YYYY-MM-DD) and are written one partition at a
time with a predicate overwrite, so rebuilding a date is idempotent and never touches the other dates."""
import pandas as pd
from deltalake import DeltaTable, write_deltalake
from .config import STORE


def iso(d) -> str: return pd.Timestamp(d).date().isoformat()
def path(name: str) -> str: return str(STORE / name)
def exists(name: str) -> bool: return DeltaTable.is_deltatable(path(name))
def version(name: str):
    return DeltaTable(path(name)).version() if exists(name) else None


def write_full(name: str, df: pd.DataFrame) -> int:
    """Replace a whole (unpartitioned) table; the previous content stays reachable through its earlier Delta version."""
    write_deltalake(path(name), df, mode="overwrite", schema_mode="overwrite")
    return version(name)


def write_partition(name: str, as_of, df: pd.DataFrame) -> int:
    """Replace the rows of ONE as_of_date. New columns are merged in (older partitions hold them empty until they are rebuilt)."""
    d = iso(as_of); df = df.copy(); df["as_of_date"] = d
    if exists(name):
        write_deltalake(path(name), df, mode="overwrite", predicate=f"as_of_date = '{d}'", schema_mode="merge")
    else:
        write_deltalake(path(name), df, mode="overwrite", partition_by=["as_of_date"])
    return version(name)


def append_new(name: str, df: pd.DataFrame, key: tuple[str, ...]) -> tuple[int, int]:
    """Append only the rows whose key is not in the table yet. Rows already there are never changed or removed (for records that are decided once, such as pilot arms).
    Returns (Delta version, rows added)."""
    if exists(name):
        have = pd.MultiIndex.from_frame(DeltaTable(path(name)).to_pandas(columns=list(key)))
        df = df[~pd.MultiIndex.from_frame(df[list(key)]).isin(have)]
    if df.empty: return version(name), 0
    write_deltalake(path(name), df, mode="append", schema_mode="merge")
    return version(name), len(df)


def read(name: str, as_of=None, columns=None, version: int | None = None) -> pd.DataFrame:
    dt = DeltaTable(path(name), version=version)
    return dt.to_pandas(partitions=[("as_of_date", "=", iso(as_of))] if as_of is not None else None, columns=columns)


def count(name: str, as_of=None) -> int | None:
    if not exists(name): return None
    return len(read(name, as_of, columns=["as_of_date"] if as_of is not None else None))
