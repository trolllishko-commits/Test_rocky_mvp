import pandas as pd
from rocky_advanced.core.streaming import iter_csv_chunks

def test_csv_chunk_iteration(tmp_path):
    p=tmp_path/"values.csv"
    pd.DataFrame({"x":range(7)}).to_csv(p,index=False)
    chunks=list(iter_csv_chunks(p,chunksize=3))
    assert [len(c) for c in chunks]==[3,3,1]
