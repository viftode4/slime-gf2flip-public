import sys, importlib.util, numpy as np
spec=importlib.util.spec_from_file_location("j","jahs_ingest_v2.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
f=m.load_mapped(sys.argv[1])
print("shape",f.shape,"index names",list(f.index.names),"levels",[len(l) for l in f.index.levels])
print("level dtypes",[str(l.dtype) for l in f.index.levels],"epoch range",f.index.levels[2].min(),f.index.levels[2].max())
print("columns",[c for c in f.columns][:60], "ncols",len(f.columns))
for c in m.OPERATIONS:
    col=f[c]; print(c,"dtype",col.dtype,"ndim",getattr(col,"ndim",None), "unique", np.unique(col.to_numpy()[:2000000])[:12])
print("task levels",list(f.index.levels[0][:20]))
