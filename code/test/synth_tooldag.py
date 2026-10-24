import json, numpy as np
rng=np.random.default_rng(0); d=64; u=rng.normal(size=d); v=rng.normal(size=d)
def make(kind, path):
    X=[]; trajs=[]
    for t in range(160):
        n=int(rng.integers(4,9)); B=set()
        for j in range(1,n):
            for i in range(j):
                if rng.random()<0.2: B.add((i,j))
        key=rng.normal(size=(n,d)); vec=np.zeros((n,7,d))
        for c in range(n):
            base=rng.normal(size=d)
            if kind=="relational":
                if any(i==c for i,j in B): base+=1.0*key[c]            # source carries its own key
                for (i,j) in B:
                    if j==c: base+=1.0*key[i]                          # child carries its parent's key
            if kind=="node":
                if any(i==c for i,j in B): base+=0.8*u                 # 'my output is reused'
                if any(j==c for i,j in B): base+=0.8*v                 # 'I reuse something'
            vec[c]=base
        X.append(vec.astype('float16'))
        trajs.append({"instance_id":f"t{t%80}","arm":"T","n_calls":n,"keep":list(range(n)),"tools":["grep"]*n,
                      "A":[list(e) for e in sorted(B)],"B":[list(e) for e in sorted(B)],"TR":[],"n_tok":0})
    np.savez_compressed(path, X=np.array(X,dtype=object), meta=json.dumps({"model":kind,"layers":[0]*7,"L":7,"check":{},"trajs":trajs}))
for k in ("relational","node","null"): make(k,f'/tmp/tdp/syn_{k}.npz')
