"""Independent Mellin inversion and rectangular zero counts, D=725 or 3981.
Uses python-flint 0.9.0. No calls to the main verifier unless --compare is set.
"""
import argparse
from math import factorial
from contextlib import redirect_stdout
import sys
from flint import arb, acb, ctx, acb_series, arb_poly, acb_poly, fmpz_poly

# Quartics in ascending order. Each new power basis is maximal.
CASES = {
    725: ([1,1,-3,-1,1], [29,0,-11,0,1], 512, 2048, 10, 1368,278,340425,-1307),
    3981: ([1,2,-4,-1,1], [-3,9,-4,-2,1], 128,1024,5,291,42,11035872,-1008),
}
N, BIN, LOCAL, TOP = 155000, 96, 64, 240


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def degree(f,p,k):
    # deg gcd(f,x^(p^k)-x) by multiplication and division over F_p.
    def mul(u,v):
        w = [0]*7
        for i,a in enumerate(u):
            for j,b in enumerate(v):
                w[i+j] += a*b
        for i in (6,5,4):
            for j in range(4):
                w[i-4+j] -= w[i]*f[j]
        return [c%p for c in w[:4]]
    u = [1]
    v = [0,1]
    m = p**k
    while m:
        if m&1:
            u = mul(u,v)
        v = mul(v,v)
        m //= 2
    u[1] = (u[1]-1)%p
    v = [c%p for c in f]
    while True:
        while u and not u[-1]:
            u.pop()
        if not u:
            return len(v)-1
        inv = pow(u[-1],-1,p)
        while len(v)>=len(u):
            a = (v[-1]*inv)%p
            for j in range(1,len(u)+1):
                v[-j] = (v[-j]-a*u[-j])%p
            v.pop()
        v,u = u,v


def coefficients(D,limit=N):
    f,g = CASES[D][:2]
    F = fmpz_poly(f)
    require(F.discriminant()==D and fmpz_poly(g)(fmpz_poly([-1,4,1,-1]))%F==0,'map')
    require(any(degree(f,p,2)==0 for p in (2,3,5,7,11,13,17,19,23,29,31)),'irreducibility')
    # log L_p = sum_k (degree(f,p,k)-1)*Y^k/k.
    a = [0,1]+[0]*(limit-1)
    prime = bytearray([1])*(limit+1)
    for p in range(2,limit+1):
        if not prime[p]:
            continue
        for j in range(p*p,limit+1,p):
            prime[j] = 0
        w,b,e = [0],[1],p
        while e<=limit:
            k = len(b)
            w.append(degree(f,p,k)-1)
            c,r = divmod(sum(w[i]*b[k-i] for i in range(1,k+1)),k)
            require(r==0,(p,k))
            b.append(c)
            for j in range(1,limit//e+1):
                if j%p:
                    a[e*j] = c*a[j]
            e *= p
    return a


def budget(D):
    _,_,T,P,d = CASES[D][:5]
    pi = arb.pi()
    Q = arb(D).sqrt()/(2*pi)**(arb(3)/2)
    eps = 1/arb(d)
    step = 2*pi/P
    J = int((23/step).floor().unique_fmpz())
    require(22<J*step<23 and (2*J+1)*step<47,'grid')
    require(4000*Q**2<10**6 and arb(2).zeta()**3<5,'strip')
    def mass(s):
        return 500*Q**s*(s*eps).exp()*factorial(3*s//2)/(pi*eps**(1+3*s//2))
    tail = mass(96)/N**94
    poisson = (mass(2)+mass(10))/((64*pi).exp()-1)
    ratio = ((arb(9)/P-eps)/8).exp()
    require(ratio<1,'tail ratio')
    grid = 1000*Q**6*(6+P)**9*(-eps*P).exp()/(16*pi*(1-ratio))
    z = arb('3.15')
    bins = 1000*P*Q**6*(6+P)**9*z.exp()*z**BIN/factorial(BIN)
    inner = 47*(tail+poisson+grid+bins)
    trunc = 2*step*mass(12)*(-10*(J+1)*step).exp()/(1-(-10*step).exp())
    require(T+1<P and 8*(-eps*P).exp()<1 and 0<eps<3*pi/4,'alias ratio')
    alias = 2*10**6*(4+P)**3*(-eps*(P-T-1)).exp()/(1-8*(-eps*P).exp())
    err = inner+trunc+alias
    require(err<arb('1e-49'),('inversion',inner,trunc,alias))
    # Actual l1 norm of the finite polynomial is checked separately.
    def rem(a,n):
        return 10**10*a.exp()*a**n/factorial(n)
    a = 23*arb('0.063')
    require(4*err+23*rem(a,LOCAL-1)<arb('1e-48'),'local derivative')
    require(err+rem(a,LOCAL)<arb('1e-48'),'local values')
    require(err+rem(arb(35),TOP)<arb('1e-48'),'top')
    print('D',D,'J',J,'analytic errors',*[v.str(5) for v in
          (tail,poisson,grid,bins,trunc,alias,err)],flush=True)
    return J,step,3*pi/4-eps


def samples(a,P,dx):
    # L_N(6+ik/8) for 0 <= k < 8P. Store already divided Taylor moments.
    M = 8*P
    moments = {}
    for n,c in enumerate(a):
        if c:
            y = arb(n).log()
            j = int((y/dx+arb(1)/2).floor().unique_fmpz())
            delta = y-j*dx
            require(0<=j<M and abs(delta)*P<arb('3.15'),'bin')
            if j not in moments:
                moments[j] = [arb(0)]*BIN
            row = moments[j]
            term = arb(c)/n**6
            for l in range(BIN):
                row[l] += term
                term *= delta/(l+1)
    ans = [acb(0)]*M
    for l in range(BIN-1,-1,-1):
        vec = [0]*M
        for j,row in moments.items():
            vec[j] = row[l]
        col = acb.dft(vec)
        for k,x in enumerate(ans):
            ans[k] = col[k]+acb(x.imag,-x.real)*k/8
    return ans


def loggamma(D,s):
    return 3*(s/2).lgamma()+s*(arb(D).sqrt()/arb.pi()**(arb(3)/2)).log()


def inverse(D,a):
    _,_,T,P = CASES[D][:4]
    M = 8*P
    J,dx,alpha = budget(D)
    L = samples(a,P,dx)
    v = [acb(0)]*M
    for k,z in enumerate(L):
        s = acb(6,arb(k)/8)
        rot = ((s-arb(1)/2)*acb(0,-alpha)).exp()
        b = loggamma(D,s).exp()*z
        v[k] += b*rot
        if k:
            v[M-k] += (b/rot).conjugate()
    transform = acb.dft(v)
    # Positive Fourier nodes, incorporating dx. Add conjugates afterwards.
    h = [transform[j]*(-11*j*dx/2).exp()/M for j in range(J+1)]
    h[0] = acb(h[0].real/2)
    require(2*sum(map(abs,h))<10**10,'Fourier norm')
    x = [acb(0,j*dx) for j in range(J+1)]
    coeff = [[] for _ in range(8*T+1)]
    # DFT centres at t=l/8. The conventional DFT has a negative sign.
    for l in range(LOCAL):
        v = acb.dft(h+[0]*(M-J-1))
        for j,row in enumerate(coeff):
            row.append(2*v[-j].real)
        h = [a*b/(l+1) for a,b in zip(h,x)]
    top = [acb(c) for c in coeff[-1]]
    h = [b*(xi*T).exp() for xi,b in zip(x,h)]
    for l in range(LOCAL,TOP):
        top.append(acb(2*sum(b.real for b in h)))
        h = [a*b/(l+1) for a,b in zip(h,x)]
    print('Fourier values at endpoints',coeff[0][0].str(8),coeff[-1][0].str(8),flush=True)
    return [arb_poly(v) for v in coeff],acb_poly(top),alpha


def argument(f):
    # Continuous change of argument along u from 3/2 to 0.
    def part(a,b,left,right,depth):
        z = f(arb((a+b)/2,(a-b)/2))
        if not z.contains(0):
            delta = (right/left).arg()
            if abs(delta)<arb.pi():
                return delta
        require(depth>0,('top',a,b,z))
        mid = (a+b)/2
        center = f(mid)
        return part(a,mid,left,center,depth-1)+part(mid,b,center,right,depth-1)
    a,b = arb(3)/2,arb(0)
    return part(a,b,f(a),f(b),24)


def counts(D,T,top,alpha):
    pi = arb.pi()
    half = arb(1)/2
    h = acb(2,T)
    err = arb(0,'1e-48')
    def value(u):
        return top(acb(0,-u))+acb(err,err)
    # |Im log L(2+it)| <= 3 log zeta(2) < pi/2.
    g = loggamma(D,h).imag-alpha*3/2
    v = value(arb(3)/2)*acb(0,-g).exp()
    require(3*arb(2).zeta().log()<pi/2 and v.real>0,'L branch')
    A = (g+v.arg()+argument(value))/pi
    # Continuously track the Riemann zeta factor on the same upper edge.
    def z(u):
        return acb(half+u,T).zeta()
    s = acb(half,T)
    theta = (s/2).lgamma().imag-T*pi.log()/2
    B = 1+(theta+z(arb(3)/2).arg()+argument(z))/pi
    require(A.unique_fmpz() is not None and B.unique_fmpz() is not None,('counts',A,B))
    n,m = int(A.unique_fmpz()),int(B.unique_fmpz())
    print('half rectangular counts',n,m,flush=True)
    return n,m


def isolate(fun,T,count,mesh,steps):
    # No monotonicity test. Exhaust the independently proved rectangular count.
    def sign(y):
        return 1 if y>0 else (-1 if y<0 else 0)
    while True:
        intervals = []
        prev = sign(fun(arb(0)))
        require(prev,'left endpoint')
        for k in range(1,mesh*T+1):
            direction = sign(fun(arb(k)/mesh))
            require(direction,('grid',k,mesh))
            if direction!=prev:
                intervals.append((arb(k-1)/mesh,arb(k)/mesh,prev))
            prev = direction
        if len(intervals)==count:
            break
        require(len(intervals)<count and mesh<4096,('sign changes',mesh,len(intervals),count))
        mesh *= 2
    roots = []
    for a,b,left in intervals:
        for _ in range(steps):
            c = (a+b)/2
            v = sign(fun(c))
            if not v:
                break
            if v==left:
                a = c
            else:
                b = c
        require(sign(fun(a))==left and sign(fun(b))==-left,('lost bracket',a,b))
        roots.append(arb((a+b)/2,(b-a)/2))
    print('mesh 1/'+str(mesh),'brackets',len(roots),'max radius',
          max(x.rad() for x in roots).str(6),flush=True)
    return roots


def at(t,polys,derivative=False):
    j = int(round(float(t)*8))
    dt = t-arb(j)/8
    require(0<=j<len(polys) and abs(dt)<arb('0.063'),'Taylor cell')
    p = polys[j]
    return (p.derivative() if derivative else p)(dt)+arb(0,'1e-48')


def hardy(t):
    s = acb(arb(1)/2,t)
    angle = (s/2).lgamma().imag-t*arb.pi().log()/2
    return (acb(0,angle).exp()*s.zeta()).real


def evaluate(D,polys,top,alpha):
    _,_,T,_,_,nl,nz,y,milli = CASES[D]
    n,m = counts(D,T,top,alpha)
    require((n,m)==(nl,nz),'unexpected counts')
    z1 = isolate(lambda t: at(t,polys),T,n,16,87)
    z2 = isolate(hardy,T,m,4,92)
    union = [(t,True) for t in z1]+[(t,False) for t in z2]
    union.sort(key=lambda z:z[0].mid())
    total = arb(0)
    last = arb(0)
    gap = arb(T)
    closest = None
    pairs = []
    for t,onL in union:
        require(last<t<T,('root overlap',last,t))
        if t-last<gap:
            closest = (last,t)
        gap = gap.min(t-last)
        last = t
        s = acb(arb(1)/2,t)
        if onL:
            d = acb(0,-at(t,polys,True))*s.zeta()
        else:
            d = at(t,polys)*acb_series([s,1]).zeta()[1]
        require(not d.contains(0),'derivative')
        b = (loggamma(D,s)+alpha*t).exp()/(s*d)
        pairs.append((t,b))
        si,co = (arb.pi()*t/T).sin_cos()
        amp = co*(T-t)/T+si/arb.pi()
        sy,cy = (t*y/1000).sin_cos()
        total += 2*amp*(cy*b.real-sy*b.imag)
    require(total<arb(milli)/1000,('sum',total))
    require(closest is not None and (closest[1]-closest[0]).overlaps(gap),'gap')
    print('closest pair',*(v.str(19) for v in closest),flush=True)
    print('D',D,'smallest gap',gap.str(10),'sum',total.str(24),flush=True)
    extra(D,z1,z2,pairs)
    return total,pairs


def extra(D,z1,z2,pairs):
    if D==3981:
        # Autocorrelation of cos(9v/4) on [-1/2,1/2], normalized at zero.
        c = arb(9)/4
        S = arb(0)
        for t,b in pairs:
            x = t/128
            w = ((1-x)*(c*x).cos()+(c*(1-x)).sin()/c)/(1+c.sin()/c)
            S += 2*w*(b*acb(0,t*11035872/1000).exp()).real
        require(S<arb('-1.0369'),'second kernel')
        print('D 3981 second kernel',S.str(24),flush=True)
        return
    norm = (2*sum(abs(b)**2 for _,b in pairs)).sqrt()
    require(norm>arb('2.2914'),'Bessel')
    print('D 725 Bessel bound',norm.str(20),flush=True)
    # Deliberately try the two clusters in which under-counting is most likely.
    def one(roots,lo,hi):
        (t,) = [t for t in roots if arb(lo)<t<arb(hi)]
        return t
    t0 = one(z1,'216.1694','216.1695')
    t1 = one(z2,'216.1695','216.1696')
    t2 = one(z1,'217.1983','217.1984')
    t3 = one(z1,'217.1991','217.1992')
    require(arb('0.0001124')<t1-t0<arb('0.0001125') and
            arb('0.0008260')<t3-t2<arb('0.0008261'),'clusters')
    require(all(v-u>arb('0.0008261') or (u is t2 and v is t3)
                for u,v in zip(z1,z1[1:])),'closest L pair')
    require((1024*t2).floor()==(1024*t3).floor(),'coarse cell')
    half = arb(1)/2
    def hardy5(t):
        s = acb(half,t)
        a = sum(c*s.zeta(arb(i)/5) for i,c in enumerate((1,-1,-1,1),1))
        theta = ((s/2).lgamma()+s/2*(arb(5)/arb.pi()).log()).imag
        return (a*arb(5)**(-s)*acb(0,theta).exp()).real
    u = arb('1e-7')
    require(hardy5(t2-u)*hardy5(t2+u)<0 and abs(hardy5(t3))>arb('0.002')
            and abs(hardy5(t0))>arb('0.42'),'mod 5')
    print('D 725 closest L pair',t2.str(18),t3.str(18),flush=True)


def compare(D,a,p,total,pairs):
    # Only here load the first implementation. Recompute it from the original orders.
    import fields
    import zeros
    _,g,T,_,d,_,_,y,_ = CASES[D]
    disc,local = fields.maximal(fmpz_poly(g))
    require(disc==D,'disc')
    ctx.prec = 232
    data = zeros.data((D,tuple(g),local,D==725),T)
    if len(data)>len(a):
        a = coefficients(D,len(data)-1)
    require(tuple(a[:len(data)])==data,'Dirichlet coefficients')
    base = zeros.polynomials(0,D,T,data)
    n,ref = zeros.residues(0,D,T,data)
    val = zeros.witness(T,ref,str(y//1000)+'.'+str(y%1000).zfill(3))
    require(val.overlaps(total) and n==CASES[D][5] and len(pairs)==len(ref),'main sum')
    for j,((t,b),(tt,bb)) in enumerate(zip(pairs,ref)):
        require(t.overlaps(tt) and b.overlaps(bb),('mismatch',j,t,b,tt,bb))
    print('D',D,'main sum',val.str(18),'matched roots and residues',len(ref),
          'coefficients',len(data)-1,flush=True)
    worst,worst1 = arb(0),arb(0)
    for j,(old,new) in enumerate(zip(base,p)):
        for k in (-1,0,1):
            if not 0<=2*j+k<=16*T:
                continue
            z = arb(k)/16
            factor = ((arb(j)/8+z)/d).exp()
            v = new(z)+arb(0,'1e-48')
            dv = new.derivative()(z)+arb(0,'1e-48')
            worst = worst.max(abs(old(z)-factor*v))
            worst1 = worst1.max(abs(old.derivative()(z)-factor*(dv+v/d)))
    require(worst<arb('1e-19') and worst1<arb('1e-19'),('centers',worst,worst1))
    print('centres and half-cell offsets',24*T+1,'H, H-prime discrepancies at most',
          worst.upper().str(6),worst1.upper().str(6),flush=True)



GP = r"""
default(realprecision,38);
test(D,f,T,y,ref,data) = {
  my(K=nfinit(f),F=if(D==725,nfinit(x^2-x-1),1));
  my(L=lfuninit(lfundiv(K,F),[T],1), R=lfuninit(F,[T],1));
  my(mz=0,mb=0,S=0);
  for(j=1,#data,
    my(v=data[j],t=v[1],s=1/2+I*t,u=s+'X+O('X^2),Z=lfun(L,u)*lfun(R,u));
    my(b=1/(s*polcoef(Z,1)),w=(1-t/T)*cos(Pi*t/T)+sin(Pi*t/T)/Pi);
    mz=max(mz,abs(polcoef(Z,0)));
    mb=max(mb,abs(b-v[2]-I*v[3]));
    S+=2*w*real(b*exp(I*y*t))
  );
  print(D," n=",#data," |Z| max=",mz," b error max=",mb," S=",S," difference=",abs(S-ref));
  if(vecmax([mz,mb,abs(S-ref)])>10^-14,error("PARI mismatch"));
  print("PARI comparison passed ",D)
};
"""


def emit_gp(D,total,pairs):
    # The decimal midpoints are for a different numerical library, not proof bounds.
    def decimal(x):
        return x.mid().str(36,radius=False)
    f,_,T,_,_,_,_,y,_ = CASES[D]
    print(GP)
    print('{test(%d,Polrev(%s),%d,%d/1000,%s,[' % (D,f,T,y,decimal(total)))
    for j,(t,b) in enumerate(pairs):
        print((',[' if j else '[')+','.join(map(decimal,(t,b.real,b.imag)))+']')
    print(']);}')


def run(D,check_main):
    ctx.prec,ctx.cap = 320,2
    a = coefficients(D)
    p,top,alpha = inverse(D,a)
    total,pairs = evaluate(D,p,top,alpha)
    if check_main:
        compare(D,a,p,total,pairs)
    return total,pairs


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--D',type=int,choices=tuple(CASES))
    cli.add_argument('--compare',action='store_true')
    cli.add_argument('--emit-gp',action='store_true',help='write optional PARI test to stdout')
    args = cli.parse_args()
    for D in ([args.D] if args.D else CASES):
        if args.emit_gp:
            with redirect_stdout(sys.stderr):
                result = run(D,args.compare)
            emit_gp(D,*result)
        else:
            run(D,args.compare)
