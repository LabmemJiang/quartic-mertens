"""Quartic field coverage and local factors. Python 3 and python-flint 0.9.0."""
from itertools import product
from math import isqrt, prod
from functools import lru_cache
from flint import fmpz, fmpz_poly, fmpz_mat, nmod_mat, nmod_poly, arb

BOUNDS = (200000, 40000, 40000)   # indexed by number of complex places
I = fmpz_mat(4, 4, [int(i == j) for i in range(4) for j in range(4)])


def check(ok, why):
    if not ok:
        raise ArithmeticError(why)


def irreducible(f):
    return f.factor()[1] == [(f, 1)]


def primitive_polys(r):
    bound = BOUNDS[r]
    # H < h, sum |sigma(alpha)|^2 < h+1.
    h = 50 if not r else 29
    check(27*h**3 > 16*bound, 'length bound')
    dmax = (h+1)**2//16
    cmax = isqrt((h+1)**3//4)
    for t in range(3):
        for b in range(-h,h+1):
            low = abs(3*t*t-8*b)
            if low > 4*h or (not r and 3*t*t <= 8*b):
                continue
            for c in range(0 if t==0 else -cmax,cmax+1):
                # f = x^4 - t x^3 + b x^2 + c x + d, discriminant via I,J.
                u,v = b*b+3*t*c, -9*t*b*c-27*c*c-2*b**3
                w = 72*b-27*t*t
                for d in range(-dmax,dmax+1):
                    if d==0:
                        continue
                    delta27 = 4*(u+12*d)**3-(v+w*d)**2
                    if (delta27<0) != (r==1) or not delta27:
                        continue
                    delta = abs(delta27)//27
                    if 729*delta > (2*h)**6:
                        continue
                    # For positive discriminant, check the real signature using roots below.
                    sq = prod(int(p)**(e//2) for p,e in fmpz(delta).factor() if e>1)
                    if sq*sq*bound < delta:
                        continue
                    f = fmpz_poly([d,c,b,-t,1])
                    if not irreducible(f):
                        continue
                    check(f.discriminant()*27 == delta27, f)
                    res = fmpz_poly([4*b*d-t*t*d-c*c,-t*c-4*d,-b,1])
                    if not irreducible(res):
                        continue
                    roots = f.complex_roots()
                    check(len(roots)==4 and all(z.imag==0 or abs(z.imag)>0 for z,e in roots),f)
                    if sum(z.imag>0 for z,e in roots)!=r:
                        continue
                    H = sum(abs(z-arb(t)/4)**2 for z,e in roots)
                    if 27*H**3 > 16*min(delta,bound):
                        continue
                    yield f,H,0


def fundamental(d):
    if d%4==1:
        m = d
    elif d%4==0 and (d//4)%4 in (2,3):
        m = d//4
    else:
        return False
    return all(e==1 for _,e in fmpz(abs(m)).factor())


def square(a):
    return a>=0 and isqrt(a)**2==a


def subfield_polys(r):
    bound = BOUNDS[r]
    for d in range(-isqrt(bound),isqrt(bound)+1):    # signed quadratic discriminant
        m = abs(d)
        if m<3 or (d<0 and r!=2) or not fundamental(d):
            continue
        # delta=(u+v sqrt(d))/2. Conjugating the quadratic base permits v >= 0.
        parity = d%2
        for v in range(isqrt(4*bound//(3*m*m))+1):
            for u in range(-isqrt(4*bound//(3*m)),isqrt(4*bound//(3*m))+1):
                if (u-parity*v)%2:
                    continue
                norm = (u*u-d*v*v)//4
                if not norm or (norm<0)!=(r==1):
                    continue
                if d>0 and norm>0 and (u>0)!=(r==0):
                    continue
                hsq = max(u*u,m*v*v) if d>0 else 4*norm
                if 3*m*hsq>4*bound:
                    continue
                # Existence of a square congruent to delta modulo 4 O_F.
                if not any((2*a*b+parity*b-v)%4==0 and
                           (a*a+b*((d-parity)//4)-(u-parity*v)//2)%4==0
                           for a,b in product(range(2),repeat=2)):
                    continue
                # alpha=sqrt(delta), or sqrt(delta)+k sqrt(d) to ensure primitivity.
                for k in (0,1,2):
                    A = 2*k*k*d-u
                    f = fmpz_poly([(A*A-d*v*v)//4,-2*k*v*d,A-4*k*k*d,0,1])
                    if f.discriminant():
                        break
                check(f.discriminant()!=0,(d,u,v))
                if irreducible(f):
                    yield f,arb(0),3*m*hsq


def integral_division(M, q):
    pol = M.charpoly()
    return all(pol[4-j] % q**j == 0 for j in (1,2,3,4))


def radical_vectors(T, p):
    # One representative of each line in the trace kernel.
    K,dim = nmod_mat(T,p).nullspace()
    columns = [[int(K[i,j]) for i in range(4)] for j in range(dim)]
    for j in range(dim):
        for coeff in product(range(p),repeat=j):
            yield [(columns[j][i]+sum(c*columns[l][i] for l,c in enumerate(coeff))) % p
                   for i in range(4)]


def exact_div(M,d):
    check(all(x%d==0 for x in M.entries()), 'non-integral entry')
    return fmpz_mat(4,4,[x//d for x in M.entries()])


def maximal(f):
    # Lattice basis columns B/q in the power basis. M_i/q multiply by those elements.
    delta = int(f.discriminant())
    X = fmpz_mat([[0,0,0,-f[0]],[1,0,0,-f[1]],[0,1,0,-f[2]],[0,0,1,-f[3]]])
    B,q = I,1
    M = [I,X,X**2,X**3]
    T0 = fmpz_mat([[sum((x*y)[i,i] for i in range(4)) for y in M] for x in M])
    check(T0.det()==delta,'power basis')
    index = 1
    for pp,e in fmpz(abs(delta)).factor():
        p = int(pp)
        for _ in range(e//2):
            T = exact_div(B.transpose()*T0*B,q*q)
            for z in radical_vectors(T,p):
                C = sum((x*y for x,y in zip(z,M)),fmpz_mat(4,4))
                if integral_division(C,p*q):
                    j = max(i for i in range(4) if z[i])
                    z = [(x*pow(z[j],-1,p))%p for x in z]
                    R = I*p
                    for i in range(4):
                        R[i,j] = z[i]
                    B = B*R
                    Mj = sum((x*y for x,y in zip(z,M)),fmpz_mat(4,4))
                    M = [p*x for x in M]
                    M[j] = Mj
                    index *= p
                    q *= p
                    break
            else:
                break
    D = abs(delta)//index**2
    check(D*index**2==abs(delta),'index')
    local = {}
    if index>1:
        A,b = B.inv().numer_denom()
        mats = [exact_div(A*x*B,b*q) for x in M]
        for p,_ in fmpz(index).factor():
            local[int(p)] = residue_degrees(mats,int(p))
    return D,local


def residue_degrees(mats,p):
    # Columns of Frobenius. First basis element is 1.
    check(mats[0]==I, 'basis')
    F = nmod_mat([[(nmod_mat(x,p)**p)[i,0] for x in mats] for i in range(4)],p).transpose()
    Id = nmod_mat(I,p)
    key = ((F**2).rank(),4-(F-Id).rank(),4-(F**2-Id).rank())
    return {(sum(a),len(a),sum(1+(j%2==0) for j in a)):a
            for a in [(1,),(2,),(1,1),(3,),(1,2),(1,1,1),(4,),(1,3),(2,2),(1,1,2),(1,1,1,1)]}[key]


def fields(r):
    for gen in (primitive_polys,subfield_polys):
        seen = set()
        for f,H,limit in gen(r):
            pol = tuple(map(int,f))
            if pol in seen:
                continue
            D,local = maximal(f)
            if D>BOUNDS[r] or 27*H**3>16*D or limit>4*D:
                continue
            seen.add(pol)
            yield D,pol,local,bool(limit)


def split(field,p):
    D,pol,local,sub = field
    if p in local:
        return local[p]
    return tuple(sorted(f.degree() for f,e in nmod_poly(list(pol),p).factor()[1]))


@lru_cache(None)
def primes(n):
    a = bytearray([1])*(n+1)
    for p in range(2,isqrt(n)+1):
        if a[p]:
            a[p*p::p] = bytes(n//p-p+1)
    return tuple(p for p in range(2,n+1) if a[p])


def coeffs(field,n):
    z = [0,1]+[0]*(n-1)
    mu = z[:]
    for p in primes(n):
        for d in split(field,p):
            m = p**d
            for k in range(m,n+1,m):
                z[k] += z[k//m]
            for k in range(n//m*m,0,-m):
                mu[k] -= mu[k//m]
    return z,mu
