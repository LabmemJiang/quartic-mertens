"""Emit an optional PARI/GP audit to stdout. Keep the generated input outside the repo."""
import argparse
from flint import ctx
from fields import fields, primes, split, check
from verify import galois

HEADER = r"""
default(new_galois_format,1);
localtypes(K,P) = apply(p->vecsort(apply(q->q.f,idealprimedec(K,p))),P);
audit(r,bound,N,ng,rows) = {
  my(tab=Map(), seen=Map(), cnt=vector(5), P=primes([2,71]), ni=0, np=0);
  if(#rows!=N,error("incomplete polynomial list"));
  for(k=1,5,
    my(W=nflist([4,k],[1,bound],r));
    cnt[k]=#W;
    for(j=1,#W,
      my(f=W[j],K=nfinit(f),u=[K.disc,localtypes(K,P)]);
      if(K.sign[2]!=r || abs(K.disc)>bound || polgalois(f)[3]!=k,error("list ", f));
      if(mapisdefined(tab,u),error("duplicate local key ", u));
      mapput(tab,u,[f,k])
    )
  );
  if(#tab!=ng,error("nflist size ",cnt));
  for(j=1,N,
    my(row=rows[j], f=Pol(row[1]), K=nfinit(f), u=[row[2],row[4]], e=row[5]);
    if(K.sign[2]!=r || K.disc!=row[2] || polgalois(f)[3]!=row[3],error("invariant ",f));
    if(localtypes(K,P)!=row[4],error("splitting ",f));
    if(Vec(factor(K.index)[,1])!=e || localtypes(K,e)!=row[6],error("index ",f));
    if(#e,ni++;np+=#e);
    if(!mapisdefined(tab,u),error("unmatched ",f));
    my(rec=mapget(tab,u), g=rec[1], A=nfisisom(f,g));
    if(row[3]!=rec[2] || A==0,error("nonisomorphic ",f));
    if(subst(f,x,Mod(A[1],g))!=0,error("embedding ",f));
    mapput(seen,u,1)
  );
  if(#seen!=#tab,error("missed field"));
  print("PASS r2=",r," polys=",N," classes=",cnt," index>1=",ni," index pairs=",np)
};
"""


def emit(r):
    bound, n, ng = [(200000,4951,2030),(40000,6549,2349),(40000,6955,2617)][r]
    group = ['C4','V4','D4','A4','S4']
    ctx.prec = 144
    print(HEADER)
    print('{audit(%d,%d,%d,%d,[' % (r,bound,n,ng))
    count = 0
    for F in fields(r):
        D,pol,local,_ = F
        ps = sorted(local)
        def types(pr):
            return [list(split(F,p)) for p in pr]
        row = [list(reversed(pol)),D*(-1)**r,group.index(galois(F,r))+1,
               types(primes(71)),ps,types(ps)]
        print(',' if count else '',row,sep='')
        count += 1
    check(count==n,'count')
    print(']);}')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('r2',type=int,choices=(0,1,2))
    emit(ap.parse_args().r2)
