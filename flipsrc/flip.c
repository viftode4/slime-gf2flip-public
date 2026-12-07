// Flip-graph search for bilinear rank of multiplication in GF(2^n) = GF(2)[x]/f.
// usage: flip n fpoly(hex, incl. x^n) target seed maxflips [plateau] [seedfile]
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
typedef uint64_t u64;
#define MAXR 1200
static int n; static u64 f;
static uint32_t A[MAXR],B[MAXR],C[MAXR]; static int R;
static u64 rs;
static inline u64 rnd(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return rs; }
static uint32_t T[32][32]; // T[i][j] = x^i*x^j mod f as bitmask over k
static char mode='f'; static u64 P[64];
static void build(void){
  u64 *p=P; p[0]=1; for(int e=1;e<2*n;e++){ u64 q=p[e-1]<<1;
    if(mode=='f'){ if(q>>n&1) q^=f; } else if(mode=='t'){ q&=(1ull<<n)-1; } else if(mode=='c'){ if(q>>n&1) q^=(1ull<<n)|1; }
    p[e]=q; }
  for(int i=0;i<n;i++)for(int j=0;j<n;j++) T[i][j]=(uint32_t)p[i+j];
}
static int verify(void){
  static uint32_t S[32][32]; memset(S,0,sizeof S);
  for(int r=0;r<R;r++) for(int i=0;i<n;i++) if(A[r]>>i&1) for(int j=0;j<n;j++) if(B[r]>>j&1) S[i][j]^=C[r];
  for(int i=0;i<n;i++)for(int j=0;j<n;j++) if(S[i][j]!=T[i][j]) return 0; return 1;
}
static void del(int r){ R--; A[r]=A[R];B[r]=B[R];C[r]=C[R]; }
// try reductions involving term r; return 1 if rank dropped
static int reduce(int r){
  if(!A[r]||!B[r]||!C[r]){ del(r); return 1; }
  for(int s=0;s<R;s++){ if(s==r) continue;
    if(A[s]==A[r]&&B[s]==B[r]){ C[s]^=C[r]; del(r); if(s==R) s=r; if(!C[s]) del(s); return 1; }
    if(A[s]==A[r]&&C[s]==C[r]){ B[s]^=B[r]; del(r); if(s==R) s=r; if(!B[s]) del(s); return 1; }
    if(B[s]==B[r]&&C[s]==C[r]){ A[s]^=A[r]; del(r); if(s==R) s=r; if(!A[s]) del(s); return 1; }
  }
  return 0;
}
static int bestR; static uint32_t BA[MAXR],BB[MAXR],BC[MAXR];
static void save(void){ bestR=R; memcpy(BA,A,R*4);memcpy(BB,B,R*4);memcpy(BC,C,R*4); }
static void load(void){ R=bestR; memcpy(A,BA,R*4);memcpy(B,BB,R*4);memcpy(C,BC,R*4); }
static void init(void){ R=0; for(int i=0;i<n;i++)for(int j=0;j<n;j++){A[R]=1u<<i;B[R]=1u<<j;C[R]=T[i][j];R++;} }
int main(int argc,char**argv){
  n=atoi(argv[1]); mode=argv[2][0]; if(mode=='f') f=strtoull(argv[2]+2,0,16); int target=atoi(argv[3]); rs=strtoull(argv[4],0,10)*2654435761ULL+88172645463325252ULL;
  double maxf=atof(argv[5]); long plateau=argc>6?atol(argv[6]):(long)n*n*n*2000;
  build(); init();
  if(argc>7){ FILE*sf=fopen(argv[7],"r"); unsigned a,b; unsigned long long c; R=0; // seed: hex a b c; c over 2n-1 product bits, reduced by this mode
    if(!sf){ perror(argv[7]); return 2; }
    while(fscanf(sf,"%x %x %llx",&a,&b,&c)==3){ uint32_t cc=0; for(int k=0;k<2*n-1;k++) if(c>>k&1) cc^=(uint32_t)P[k]; A[R]=a;B[R]=b;C[R]=cc;R++; }
    fclose(sf); fprintf(stderr,"seed %s rank %d verified=%d\n",argv[7],R,verify()); if(!verify()) return 2;
    while(1){int any=0; for(int r=0;r<R;r++) if(reduce(r)){any=1;break;} if(!any)break;} }
  save();
  long since=0; int overall=R; double flips=0; time_t t0=time(0);
  while(flips<maxf){
    // pick a random pair sharing a factor in a random mode
    int i=rnd()%R, m=rnd()%3; uint32_t *X=m==0?A:m==1?B:C, *Y=m==0?B:m==1?C:A, *Z=m==0?C:m==1?A:B;
    int cand[MAXR],nc=0; for(int j=0;j<R;j++) if(j!=i&&X[j]==X[i]) cand[nc++]=j;
    flips++; since++;
    if(nc){ int j=cand[rnd()%nc]; if(rnd()&1){int t=i;i=j;j=t;}
      // x⊗y_i⊗z_i + x⊗y_j⊗z_j = x⊗(y_i+y_j)⊗z_i + x⊗y_j⊗(z_j+z_i)
      Y[i]^=Y[j]; Z[j]^=Z[i];
      int dropped=0; if(reduce(i)) dropped=1; else if(j<R && reduce(j)) dropped=1;
      if(dropped){ while(1){int any=0; for(int r=0;r<R;r++) if(reduce(r)){any=1;break;} if(!any)break;}
        if(R<bestR){ save(); since=0; if(R<overall){overall=R; fprintf(stderr,"n=%d rank %d at %.3g flips (%lds) ok=%d\n",n,R,flips,(long)(time(0)-t0),verify()); fflush(stderr);} }
        if(R<=target) break; }
    }
    if(since>plateau){ // plus transition from best: split a term
      since=0; if(R>bestR+2) load();
      int a=rnd()%R, b=rnd()%R; if(a==b) continue; int mm=rnd()%3;
      uint32_t *P=mm==0?A:mm==1?B:C; if(P[a]==P[b]) continue;
      // a-term: P[a]⊗.. = P[b]⊗.. + (P[a]^P[b])⊗..
      A[R]=A[a];B[R]=B[a];C[R]=C[a]; P[R]=P[a]^P[b]; P[a]=P[b]; R++;
    }
  }
  load(); printf("n=%d f=%llx rank=%d verified=%d flips=%.3g\n",n,(unsigned long long)f,R,verify(),flips);
  char fn[64]; sprintf(fn,"sol_%c%d_r%d.txt",mode,n,R); FILE*o=fopen(fn,"w"); for(int r=0;r<R;r++) fprintf(o,"%x %x %x\n",A[r],B[r],C[r]); fclose(o);
}
