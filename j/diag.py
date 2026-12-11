import sys, importlib.util, numpy as np
spec=importlib.util.spec_from_file_location("j","jahs_ingest_v2.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
f=m.load_mapped(sys.argv[1])
t,mi,e=f.index.codes
b=np.r_[0,np.flatnonzero((t[1:]!=t[:-1])|(mi[1:]!=mi[:-1]))+1]; n=len(f); ends=np.r_[b[1:],n]
print("runs",len(b),"rows",n,"run len min/max",(ends-b).min(),(ends-b).max())
ops=np.stack([f[c].to_numpy() for c in m.OPERATIONS],1)
nan=np.isnan(ops).any(1)
print("rows with any op NaN",int(nan.sum()),"all-op NaN rows",int(np.isnan(ops).all(1).sum()))
cnt=np.add.reduceat(nan.astype(np.int64),b)
L=ends-b
print("runs: no NaN",int((cnt==0).sum()),"all NaN",int((cnt==L).sum()),"partial NaN",int(((cnt>0)&(cnt<L)).sum()))
print("runs first-row NaN",int(nan[b].sum()))
part=(cnt>0)&(cnt<L)
if part.any():
    i=np.flatnonzero(part)[:5]; print("partial examples: nan positions within run",[ (int(cnt[k]),int(L[k]),np.flatnonzero(nan[b[k]:ends[k]])[:5].tolist()) for k in i])
# among runs with no NaN: constant within run?
ok=cnt==0
const=np.ones(len(b),bool)
for j in range(6):
    mx=np.maximum.reduceat(ops[:,j],b); mn=np.minimum.reduceat(ops[:,j],b)
    const&=(mx==mn)|~ok
print("runs no-NaN and nonconstant ops",int((ok&~const).sum()))
cells=np.unique(ops[b[ok]],axis=0); print("distinct complete cells among runs",len(cells))
print("task ids with any complete run", int(len(np.unique(t[b[ok]]))))
