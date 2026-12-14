"""Run with python -B verify.py. No temporary files or network access."""
import argparse
import csv
from collections import Counter, defaultdict
from math import isqrt
from pathlib import Path

from flint import arb, ctx, fmpz_poly, nmod_poly

from fields import check, coeffs, fields, irreducible, maximal, primes, split, square
from finite import corrections, test
from zeros import data, residues, witness
from constants import constants

ROOT = Path(__file__).resolve().parent
# Distinct polynomials, groups of local data, x=1, other small x, listed x, zeros
EXPECTED = ((4951,2030,1233,666,95,36),
            (6549,2349,1473,699,137,40),
            (6955,2617,2391,196,24,6))


def load_cases(r):
    large = defaultdict(list)
    phases = {}
    with (ROOT/'large.csv').open(encoding='utf8') as fp:
        for q in csv.DictReader(fp):
            if int(q['r2'])==r:
                large[int(q['Delta'])*(-1)**r].append(int(q['x']))
    with (ROOT/'phases.csv').open(encoding='utf8') as fp:
        for q in csv.DictReader(fp):
            if int(q['r2'])==r:
                D = int(q['Delta'])*(-1)**r
                check(D>0 and D not in phases,q)
                phases[D] = q
    check(len(phases)==EXPECTED[r][-1],r)
    check(sum(map(len,large.values()))==EXPECTED[r][-2],r)
    return large,phases


def polynomial(q):
    return tuple(int(q['a'+str(i)]) for i in range(4))+(1,)


def galois(field,r):
    D,p,_,sub = field
    delta = D*(-1)**r
    if not sub:
        return 'A4' if square(delta) else 'S4'
    if square(delta):
        return 'V4'
    check(p[1]==p[3]==0,field)
    return 'C4' if square(delta*(p[2]**2-4*p[0])) else 'D4'


def mobius(field,n):
    mu = [0,1]+[0]*(n-1)
    _,pol,local,_ = field
    for p in primes(n):
        if p*p<=n or p in local:
            degs = split(field,p)
        else:
            # Only linear factors matter. Count distinct roots even at ramified p.
            f = nmod_poly(list(pol),p)
            X = nmod_poly([0,1],p)
            degs = (1,)*f.gcd(X.pow_mod(p,f)-X).degree()
        for d in degs:
            m = p**d
            for k in range(n//m*m,0,-m):
                mu[k] -= mu[k//m]
    return mu


def listed(r,F,z,candidates):
    if not candidates:
        return False
    fun = corrections(r,F,z,256)
    target = 1+arb(1)/(1000*F[0])
    mu = mobius(F,max(candidates))
    for x in candidates:
        M = sum(mu[:x+1])
        add = fun(x)
        if any(abs(v+add)>target*arb(x).sqrt() for v in (M,M-mu[x])):
            return True
    return False


def finite(r):
    large,phases = load_cases(r)
    ctx.prec = 144
    groups = defaultdict(list)
    for F in fields(r):
        D = F[0]
        n = max(512,isqrt(270*D)+1)
        key = (D,tuple(split(F,p) for p in primes(n)))
        groups[key].append(F)
    print('r2',r,'polynomials',sum(map(len,groups.values())),'groups',len(groups),flush=True)
    counts = Counter()
    by_group = Counter()
    residual = set()
    for (D,_),group in sorted(groups.items()):
        F = group[0]
        n = max(512,isqrt(270*D)+1)
        z,mu = coeffs(F,n)
        result = test(r,F,z,mu,min(n,2048))
        if result:
            check(abs(result[-1])>1+arb(1)/(1000*D),('finite margin',D,result))
            kind = 'unit' if result[0]==1 else 'other'
        elif all(listed(r,f,z,large.get(D)) for f in group):
            kind = 'listed'
        else:
            check(D in phases,('no witness',r,F))
            q = phases[D]
            check(polynomial(q) in [f[1] for f in group],('missing representative',r,F))
            T = int(q['T'])
            ref = data(F,T)
            for f in group:
                check(galois(f,r)==q['group'],('closure',f))
                if f!=F:
                    check(data(f,T)==ref,('different L coefficients',f))
            check(D not in residual,('multiple local data',D))
            residual.add(D)
            kind = 'zeros'
        counts[kind] += len(group)
        by_group[kind] += 1
    check(residual==set(phases),('phase coverage',r,residual))
    order = ('unit','other','listed','zeros')
    result = (sum(counts.values()),len(groups),*(by_group[x] for x in order))
    print('r2',r,'finite',result,'polynomials by method',tuple(counts[x] for x in order),flush=True)
    check(result==EXPECTED[r],result)


def zero_checks(r,part,parts):
    _,phases = load_cases(r)
    ctx.prec = 232
    ctx.cap = 2
    total = 0
    for i,(D,q) in enumerate(sorted(phases.items())):
        if i%parts!=part:
            continue
        p = polynomial(q)
        f = fmpz_poly(list(p))
        check(irreducible(f),('reducible representative',p))
        roots = f.complex_roots()
        check(len(roots)==4 and all(z.imag==0 or abs(z.imag)>0 for z,_ in roots)
              and sum(z.imag>0 for z,_ in roots)==r,('signature',p,r))
        disc,local = maximal(f)
        check(disc==D,('discriminant',p))
        F = D,p,local,q['group'] not in ('A4','S4')
        T,bound = int(q['T']),int(q['bound_milli'])
        n,pairs = residues(r,D,T,data(F,T))
        check(n==int(q['NL']) and len(pairs)-n==int(q['NZ']),('counts',D,n,len(pairs)))
        value = witness(T,pairs,q['y'])
        check(abs(bound)>1000 and (value if bound>0 else -value)>arb(abs(bound))/1000,
              ('phase',D,value,bound))
        print('r2',r,'Delta',q['Delta'],'T',T,'NL',n,'NZ',len(pairs)-n,'S',value.str(14),flush=True)
        total += 1
    print('r2',r,'phase tests passed',total,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--r2',type=int,choices=range(3))
    parser.add_argument('--stage',choices=('all','finite','zeros','constants'),default='all')
    parser.add_argument('--part',type=int,default=0)
    parser.add_argument('--parts',type=int,default=1)
    args = parser.parse_args()
    check(0<=args.part<args.parts and (args.parts==1 or args.stage=='zeros'),'parts')
    ctx.prec = 144
    constants()
    print('analytic bounds passed',flush=True)
    for r in (range(3) if args.r2 is None else [args.r2]):
        if args.stage in ('all','finite'):
            finite(r)
        if args.stage in ('all','zeros'):
            zero_checks(r,args.part,args.parts)
    print('All selected checks passed.',flush=True)


if __name__=='__main__':
    main()
