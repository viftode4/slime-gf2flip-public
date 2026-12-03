#!/usr/bin/env python3
"""verify_mm.py NxMxP file: lines 'a b c' hex; A bit a*M+b, B bit b*P+c, C bit a*P+c. Prints rank if exact GF(2) scheme."""
import sys
N,M,P=map(int,sys.argv[1].split('x'))
rows=[tuple(int(x,16) for x in l.split()) for l in open(sys.argv[2]) if l.strip()]
S={}
for a,b,c in rows:
    for i in range(N*M):
        if a>>i&1:
            for j in range(M*P):
                if b>>j&1: S[(i,j)]=S.get((i,j),0)^c
for i in range(N*M):
    for j in range(M*P):
        x,y=divmod(i,M); y2,z=divmod(j,P)
        want=(1<<(x*P+z)) if y==y2 else 0
        if S.get((i,j),0)!=want: print("FAIL",i,j); sys.exit(1)
print(len(rows))
