"""Optional independent inputs for the quartic Mertens checks. No downloads."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile
from flint import arb, acb, acb_series, ctx, dirichlet_char, fmpz_poly
from fields import BOUNDS, check, coeffs, fields, maximal, primes, split
from finite import xi

ROOT = Path(__file__).resolve().parent


def bordeaux(path):
    # Compare by signed discriminant and full splitting data through p=71.
    def key(F):
        return F[0],tuple(split(F,p) for p in primes(71))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    check(digest=='8dd3393ce6b3cfcf599f094f7b22bdffe17c3ba25deb912513d54676bd7cfe92',digest)
    with tarfile.open(path,'r:gz') as archive:
        for r in range(3):
            our = {key(F) for F in fields(r)}
            external = set()
            for row in archive.extractfile(f'nftables/T4{4-2*r}.gp'):
                disc,p,_,_ = json.loads(row)
                if abs(disc)>BOUNDS[r]:
                    continue
                pol = tuple(reversed(p))
                D,local = maximal(fmpz_poly(list(pol)))
                check(disc==D*(-1)**r,disc)
                record = key((D,pol,local,False))
                check(record not in external,record)
                external.add(record)
            check(our==external,('Bordeaux',r,len(our-external),len(external-our)))
            print('r2',r,'Bordeaux records',len(our),flush=True)


def biquadratic(row,params):
    D = int(row['Delta'])
    p = tuple(int(row[f'a{i}']) for i in range(4))+(1,)
    T,NL,NZ = (int(row[k]) for k in ('T','NL','NZ'))
    check(row['group']=='V4' and (D,p) in ((1600,(9,0,-26,0,1)),(2304,(4,0,-28,0,1))),row)
    chars = [dirichlet_char(q,k) for q,k in params]
    check(all(c.is_primitive() and c.is_real() and c.parity()==0 for c in chars),'characters')
    s = acb_series([1,1])
    H = s*(1+(s-1)*s.zeta(deflate=1))*(s*(arb(D).log()/2-2*arb.pi().log())).exp()*(s/2).gamma()**4
    for c in chars:
        H *= s.dirichlet_l(c)
    disc,local = maximal(fmpz_poly(list(p)))
    check(D==disc,D)
    vals = xi(0,D,coeffs((D,p,local,True),1000)[0])
    check(all(H[j].real.overlaps(a) for j,a in enumerate(vals)),'Xi coefficients')
    check(arb(T).zeta_nzeros().unique_fmpz()==NZ,'Riemann count')
    roots = [z.imag for z in acb.zeta_zeros(1,NZ)]
    for c in chars:
        def positive(t):
            v = c.hardy_z(t).real
            check(not v.contains(0),('sign',D,t))
            return v>0
        old = positive(arb(0))
        for j in range(T*16):
            lo,hi = arb(j)/16,arb(j+1)/16
            new = positive(hi)
            if new!=old:
                for _ in range(52):
                    mid = (lo+hi)/2
                    if positive(mid)==old:
                        lo = mid
                    else:
                        hi = mid
                roots.append(arb((lo+hi)/2,(hi-lo)/2))
            old = new
    roots.sort(key=lambda v:v.mid())
    check(len(roots)==NL+NZ and all(x<y for x,y in zip(roots,roots[1:])),'roots')
    S = arb(0)
    for t in roots:
        s = acb_series([acb(arb(1)/2,t),1])
        f = s.zeta()
        for c in chars:
            f *= s.dirichlet_l(c)
        check(not f[1].contains(0),'derivative')
        x = t/T
        S += 2*((1-x)*(x*arb.pi()).cos()+(x*arb.pi()).sin()/arb.pi())*(
            acb(0,t*arb(row['y'])).exp()/(s[0]*f[1])).real
    check(S<arb(row['bound_milli'])/1000 < -1,(D,S))
    print('V4',D,len(roots),S,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bordeaux',type=Path,help='Optional path to the corrected nftables.tgz')
    args = parser.parse_args()
    ctx.prec,ctx.cap = 150,4
    cases = {1600: [(5,4),(8,5),(40,29)], 2304: [(8,5),(12,11),(24,11)]}
    with (ROOT/'phases.csv').open(encoding='utf8') as fp:
        for row in csv.DictReader(fp):
            if row['group']=='V4':
                biquadratic(row,cases.pop(int(row['Delta'])))
    check(not cases,'missing case')
    if args.bordeaux:
        bordeaux(args.bordeaux)
