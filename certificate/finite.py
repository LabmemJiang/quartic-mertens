"""Rigorous quadrature for Xi at 1, trivial-zero corrections and finite tests."""
from functools import lru_cache
from math import prod
from flint import acb, arb, arb_poly, ctx
from fields import check, split, primes

@lru_cache(None)
def grid(r):
    pi = arb.pi()
    h = arb(1)/5
    tau = 2*pi/(1024*h)
    z = [acb(6,k*h) for k in range(241)]
    base = [h/(2*pi)*w*(w-1)*(w/2).gamma()**(4-2*r)*
            (w.gamma()*(-w*arb(2).log()).exp())**r for w in z]
    base[0] /= 2
    polys = {j:[] for j in range(-180,140)}
    for k in range(4-r):
        vec = [b*((w-1)**(-k-1)+(-1)**k*w**(-k-1)) for w,b in zip(z,base)]
        rows = {j:[] for j in polys}
        for l in range(35):
            f = acb.dft(vec+[acb(0)]*(1024-len(vec)))
            for j,row in rows.items():
                row.append(2*f[-j].real)
            vec = [b*acb(0,w.imag)/(l+1) for w,b in zip(z,vec)]
        for j,row in rows.items():
            polys[j].append(arb_poly(row))
    return tau,polys


@lru_cache(None)
def logn(n):
    return arb(n).log()


def xi(r,D,z):
    pi = arb.pi()
    Y = arb(D).sqrt()/pi**2
    check(len(z)>160*Y and 1<Y<46, (len(z),Y))
    tau,polys = grid(r)
    logY = Y.log()
    vals = [arb(0) for _ in range(4-r)]
    for n,a in enumerate(z):
        if a==0 or n>160*Y:
            continue
        y = logY-logn(n)
        j = int(round(float(y/tau)))
        dx = y-j*tau
        check(abs(dx)<arb('0.016'),dx)
        factor = arb(a)/n**6
        for k,P in enumerate(polys[j]):
            vals[k] += factor*P(dx)
    out = [a*Y**6+arb(0,'1e-8') for a in vals]
    check(out[0]>0,(D,out))
    return out


def at_zero(r,D,z):
    vals = xi(r,D,z)
    pi,g = arb.pi(),arb.const_euler()
    u = vals[1]/vals[0]
    B = arb(D).log()/2-1-2*g-2*pi.log()-r*arb(2).log()+u
    A = 2**(4-2*r)/vals[0]
    C = E = arb(0)
    if r<=1:
        v = 2*vals[2]/vals[0]-u*u
        C = (1+arb(r)/2)*pi**2/6-1-v
    if r==0:
        w = 6*vals[3]/vals[0]-3*u*v-u**3
        E = -2-arb(3).zeta()+w
    return A,B,C,E


def euler(field,m):
    inv2 = inv3 = arb(1)
    d2 = d3 = v3 = w3 = arb(0)
    for p in primes(m):
        for f in split(field,p):
            x = p**f
            a,b = x*x,x**3
            L = logn(p)*f
            inv2 *= 1-arb(1)/a
            inv3 *= 1-arb(1)/b
            d2 -= L/(a-1)
            d3 -= L/(b-1)
            v3 += b*L**2/(b-1)**2
            w3 -= b*(b+1)*L**3/(b-1)**3
    M = arb(m)
    L = M.log()
    check(m>=100,m)
    inv2 *= arb(1,4/M)
    inv3 *= arb(1,4/M**2)
    d2 += arb(0,8*(L+1)/M)
    d3 += arb(0,8*(L+1)/M**2)
    v3 += arb(0,8*(L+1)**2/M**2)
    w3 += arb(0,8*(L+1)**3/M**2)
    return inv2,inv3,d2,d3,v3,w3


@lru_cache(None)
def line(l):
    c = (2*arb.pi())**4
    u = arb(1)/2
    return 2*c**l*(l+u).zeta()**4/((l-u)*prod((j+u)**4 for j in range(1,l)))


def corrections(r,field,z,m=256):
    D = arb(field[0])
    A,B,C,E = at_zero(r,field[0],z)
    a = 4-2*r
    pi = arb.pi()
    c = (2*pi)**4
    inv2,inv3,d2,d3,v3,w3 = euler(field,m)
    pref = 2**r*pi**4/D.sqrt()
    k1 = (-1)**r*pref*c/D*inv2/pi**r
    k2 = pref*(c/D)**2*inv3*(2/pi)**a/pi**r/32
    l = (D/c).log()
    b1 = l+1+4*arb(2).digamma()+d2
    b2 = l+arb(1)/2+4*arb(3).digamma()+d3
    c2 = arb(1)/4+pi**2*(arb(a)/12+arb(r)/3)-4*(pi**2/6-arb(5)/4)-v3
    e2 = arb(1)/4+4*(-2*arb(3).zeta()+arb(9)/4)+w3
    err = line(3)/D**3
    def formula(x):
        t = logn(x)
        y,u = B+t,b2+t
        if r==2:
            val = A*y+k1*(b1+t)/x+k2*u/x**2
        elif r==1:
            val = A*(y*y+C)/2+k1/x+k2*(u*u+c2)/(2*x**2)
        else:
            val = A*(y**3+3*C*y+E)/6+k2*(u**3+3*c2*u+e2)/(6*x**2)
        return val+arb(0,err/(x*x*arb(x).sqrt()))
    return formula


def test(r,field,z,mu,n,m=256):
    formula = corrections(r,field,z,m)
    M = 0
    for x in range(1,n+1):
        M += mu[x]
        if mu[x]==0 and x>1:
            continue
        add = formula(x)
        for k,val in enumerate((M,) if x==1 else (M,M-mu[x])):
            if abs(val+add)>arb(x).sqrt():
                return x,k,val,(val+add)/arb(x).sqrt()
    return None
