"""Memory-aware table readers and chunk iterators."""
from __future__ import annotations
from pathlib import Path
from collections.abc import Iterator
import pandas as pd

def iter_csv_chunks(path: str | Path, chunksize: int = 250_000, **kwargs) -> Iterator[pd.DataFrame]:
    if chunksize < 1: raise ValueError("chunksize must be positive")
    yield from pd.read_csv(path, chunksize=chunksize, **kwargs)

def parquet_columns(path: str | Path) -> list[str]:
    try:
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(path).schema.names)
    except ImportError:
        return list(pd.read_parquet(path).columns)

def iter_parquet_batches(path: str | Path, batch_size: int = 250_000) -> Iterator[pd.DataFrame]:
    if batch_size < 1: raise ValueError("batch_size must be positive")
    import pyarrow.parquet as pq
    parquet=pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size):
        yield batch.to_pandas()

def inspect_table(path: str | Path) -> dict:
    p=Path(path); ext=p.suffix.lower()
    result={"path":str(p),"format":ext.lstrip("."),"size_bytes":p.stat().st_size}
    if ext==".csv":
        sample=pd.read_csv(p,nrows=1000)
        result.update(columns=list(sample.columns),sample_rows=len(sample))
    elif ext==".parquet":
        import pyarrow.parquet as pq
        pf=pq.ParquetFile(p)
        result.update(columns=pf.schema.names,row_count=pf.metadata.num_rows)
    else:
        df=pd.read_excel(p,nrows=1000) if ext in {".xls",".xlsx"} else pd.read_feather(p)
        result.update(columns=list(df.columns),sample_rows=len(df))
    return result
