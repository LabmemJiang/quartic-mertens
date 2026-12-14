"""Positive kernel certificates for small quartic fields, with python-flint 0.9.0."""
from flint import ctx, arb, acb, acb_series, arb_poly, acb_poly
from functools import lru_cache
from fields import check, coeffs, primes


def data(field,T):
    D = field[0]
    Q = arb(D).sqrt()/(2*arb.pi())**(arb(3)/2)
    R = Q*arb(64**2+(T+100)**2)**(arb(3)/4)
    check(T<=512 and R<10**5,(D,T,R))
    n = int((8*R).ceil().unique_fmpz())
    check(n>=8*R,n)
    z = coeffs(field,n)[0]
    for p in primes(n):
        for k in range(n//p*p,0,-p):
            z[k] -= z[k//p]
    return tuple(z)


def dirichlet(a,T):
    # L(6+ik/8) truncated to n<=N, k>=0. Bin by log n.
    size = 8192
    last = 8*(T+128)
    step = 16*arb.pi()/size
    orders = 64
    bins = {}
    for n,c in enumerate(a):
        if not c:
            continue
        x = arb(n).log()
        j = round(float(x/step))
        dx = x-j*step
        check(0<=j<size and abs(dx)*(T+128)<2,n)
        if j not in bins:
            bins[j] = [arb(0)]*orders
        row = bins[j]
        y = arb(c)/n**6
        for l in range(orders):
            row[l] += y
            y *= dx
    arg = [acb(0,-arb(k)/8) for k in range(last+1)]
    out = [acb(0)]*(last+1)
    for l in reversed(range(orders)):
        vec = [acb(0)]*size
        for j,row in bins.items():
            vec[j] = row[l]
        col = acb.dft(vec)
        out = [b+y*x/(l+1) for b,y,x in zip(col,out,arg)]
    return out


@lru_cache(None)
def kernels():
    # e^((d-i u)^2/100)/(d-i u) as a Taylor series in u.
    rows = [[] for _ in range(35)]
    i = acb(0,1)
    for k in range(1024,-1025,-1):
        d = acb(arb(11)/2,arb(k)/8)
        u,v,f = acb(0),(d*d/100).exp(),acb(0)
        for j,row in enumerate(rows):
            f = (v+i*f)/d
            row.append(f)
            u,v = v,(-i*d*v-u)/(50*(j+1))
    return [acb_poly(row) for row in rows]


def logG(r,D,s):
    pi = arb.pi()
    return s*(arb(D).log()-3*pi.log())/2+(3-r)*(s/2).lgamma()+r*((s+1)/2).lgamma()


def polynomials(r,D,T,a):
    pi = arb.pi()
    L = dirichlet(a,T)
    arr = []
    for k in range(-1024,8*T+1025):
        s = acb(6,arb(k)/8)
        g = (logG(r,D,s)-acb(0,3*pi/4)*(s-arb(1)/2)).exp()
        arr.append(g*(L[k] if k>=0 else L[-k].conjugate())/(8*pi))
    samples = acb_poly(arr)
    rows = [[] for j in range(8*T+1)]
    for kernel in kernels():
        conv = samples*kernel
        for j,row in enumerate(rows):
            row.append(conv[j+2048].real)
    return [arb_poly(row) for row in rows]


def isolate(P,T):
    err = arb(0,'1e-19')
    check(len(P)==8*T+1,('Taylor centres',T))
    roots = []
    def sign(x):
        if x>0:
            return 1
        if x<0:
            return -1
        raise ArithmeticError(('ambiguous sign',j,x))
    def segment(lo,hi,depth):
        ball = arb((lo+hi)/2,(hi-lo)/2)
        check(ball.contains(lo) and ball.contains(hi) and abs(ball)<arb('0.063'),
              ('Taylor interval',j,lo,hi,ball))
        if not (f(ball)+err).contains(0):
            return
        if (df(ball)+err).contains(0):
            check(depth>0,('bad interval',j,ball))
            mid = (lo+hi)/2
            segment(lo,mid,depth-1)
            segment(mid,hi,depth-1)
            return
        direction = sign(f(lo)+err)
        if sign(f(hi)+err)==direction:
            return
        for _ in range(43):
            mid = (lo+hi)/2
            if (f(mid)+err).contains(0):
                break
            if sign(f(mid)+err)==direction:
                lo = mid
            else:
                hi = mid
        roots.append(arb(j)/8+arb((lo+hi)/2,(hi-lo)/2))
    for j,f in enumerate(P):
        df = f.derivative()
        segment(arb(-1 if j else 0)/16,arb(1 if j<8*T else 0)/16,24)
    return roots


@lru_cache(None)
def riemann(T):
    check(abs(acb(arb(1)/2,T).zeta())>arb('0.19'),('zeta endpoint',T))
    n = int(arb(T).zeta_nzeros().unique_fmpz())
    roots = acb.zeta_zeros(1,n)
    check(len(roots)==n and all(s.real==arb(1)/2 for s in roots),('zeta zeros',T))
    return [s.imag for s in roots]


def residues(r,D,T,a):
    P = polynomials(r,D,T,a)
    err = arb(0,'1e-19')
    roots = isolate(P,T)
    allroots = [(t,True) for t in roots]+[(t,False) for t in riemann(T)]
    allroots.sort(key=lambda p:p[0].mid())
    last = arb(0)
    pairs = []
    for t,onL in allroots:
        check(last<t<T,('overlap',last,t))
        last = t
        j = round(float(t*8))
        u = t-arb(j)/8
        check(abs(u)<arb('0.063'),u)
        s = acb(arb(1)/2,t)
        v = (-logG(r,D,s)-3*arb.pi()*t/4).exp()
        if onL:
            dZ = acb(0,-1)*(P[j].derivative()(u)+err)*v*s.zeta()
        else:
            dZ = (P[j](u)+err)*v*acb_series([s,1]).zeta()[1]
        check(not dZ.contains(0), ('derivative',t))
        pairs.append((t,1/(s*dZ)))
    return len(roots),pairs


def witness(T,pairs,y):
    S = arb(0)
    pi = arb.pi()
    for t,b in pairs:
        x = t/T
        w = (1-x)*(pi*x).cos()+(pi*x).sin()/pi
        S += 2*w*(b*acb(0,t*arb(y)).exp()).real
    return S
