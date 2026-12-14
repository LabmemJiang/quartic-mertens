"""One Riemann zeta zero suffices for D=725. No DFT, phase search or zero count."""
from flint import ctx, arb, acb, acb_poly, acb_series
from audit_zeros import coefficients, require


def zeta_root():
    pi = arb.pi()
    def hardy(t):
        s = acb(arb(1)/2,t)
        angle = ((s/2).lgamma()-s*pi.log()/2).imag
        return (acb(0,angle).exp()*s.zeta()).real
    a,b = arb('216.16953'),arb('216.16955')
    direction = (hardy(a)>0)-(hardy(a)<0)
    require(direction and direction*hardy(b)<0,'initial signs')
    for _ in range(148):
        c = (a+b)/2
        v = direction*hardy(c)
        if v>0:
            a = c
        elif v<0:
            b = c
        else:
            break
    gamma = arb((a+b)/2,(b-a)/2)
    require(direction*hardy(a)>0 and direction*hardy(b)<0 and gamma.contains(a)
            and gamma.contains(b) and 216<gamma<217,'sign change')
    return gamma


def main():
    ctx.prec,ctx.cap = 296,2
    t = zeta_root()
    half,pi = arb(1)/2,arb.pi()
    q = arb(725).sqrt()/(2*pi)**(arb(3)/2)
    R = q*arb(64**2+317**2)**(arb(3)/4)
    require(R<10000,'conductor')
    tail = 10**5*arb(41).exp()*10**8/8**62
    poisson = 2*10**5*arb(1).exp()*10**24/((32*pi).exp()-1)
    grid = 10**5*10**16*arb(1).exp()*(-arb(127)**2*arb('0.98')/100).exp()
    require(tail+poisson+grid<arb('1e-13'),'integration')
    scale = (arb(725).log()-3*pi.log())/2
    def G(s):
        return (s*scale+3*(s/2).lgamma()-acb(0,3*pi/4)*(s-half)).exp()
    # v=t+k/8. For each n, evaluate a polynomial at exp(-i log(n)/8).
    weights = []
    for k in range(-1024,1025):
        d = acb(arb(7)/2,arb(k)/8)
        weights.append(G(acb(4,t+arb(k)/8))*(d*d/100).exp()/d)
    width = 32
    blocks = [acb_poly(weights[k:k+width]) for k in range(0,len(weights),width)]
    H = arb(0)
    for n,c in enumerate(coefficients(725,80000)):
        if not c:
            continue
        x = arb(n).log()
        z = acb(0,-x/8).exp()
        step = z**width
        p = acb(0)
        for f in reversed(blocks):
            p = p*step+f(z)
        H += (p*acb(0,(128-t)*x).exp()).real*c/n**4
    H = H/(8*pi)+arb(0,'1e-13')
    s = acb(half,t)
    L = H/G(s)
    Zp = acb_series([s,1]).zeta()[1]*L
    v = abs(s*Zp)
    require(0<v<arb('0.9') and 1/v>arb('1.1127') and pi/(2*v)>arb('1.747'),'residue')
    print('gamma',t.str(36),'H',H.str(12))
    print('abs(rho Zp)',v.str(12),'abs(b)',(1/v).str(12),'pi abs(b)/2',(pi/(2*v)).str(12))


if __name__=='__main__':
    main()
