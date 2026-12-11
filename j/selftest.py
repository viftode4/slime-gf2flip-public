import pickle, numpy as np, pandas as pd, importlib.util
spec=importlib.util.spec_from_file_location("j","jahs_ingest_v2.py");m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
idx=pd.MultiIndex.from_product([range(1,31),range(1,2501),range(1,201)],names=["taskid","model_idx","Epoch"])
df=pd.DataFrame(np.random.rand(len(idx),1),index=idx,columns=pd.MultiIndex.from_tuples([("valid","acc")]))
pickle.dump(df,open("t.pkl","wb"),protocol=5)
f=m.load_mapped("t.pkl"); print("SELFTEST_EQUAL",f.equals(df),len(df)*8)
