import gzip, pickletools, sys
class F:
    def __init__(s,f): s.f=f
    def read(s,n=-1):
        if n>200_000_000: print("BIGREAD",n,"at_uncompressed_pos",s.f.tell(),flush=True); raise SystemExit
        return s.f.read(n)
    def readline(s): return s.f.readline()
    def tell(s): return s.f.tell()
g=gzip.open(sys.argv[1],"rb")
head=g.read(64); print("head",head[:64].hex()); g.seek(0)
n=0
try:
    for op,arg,pos in pickletools.genops(F(g)):
        n+=1
        if n<=60 or (isinstance(arg,(bytes,str)) and len(arg)>1000000): print(pos,op.name,(arg if not isinstance(arg,(bytes,str)) or len(arg)<80 else "len=%d"%len(arg)),flush=True)
        if n>400000: break
except MemoryError: print("MemoryError after ops",n,"pos",g.tell())
print("ops",n,"pos",g.tell())
