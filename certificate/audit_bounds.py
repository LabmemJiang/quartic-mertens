"""Verify analytic error budgets using only the Python standard library.
All comparisons are rational. The final decimal display is not used for tests.
"""
from fractions import Fraction as F
from math import ceil, factorial, floor


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def atan_bounds(q):
    s = sum(F((-1)**k,(2*k+1)*q**(2*k+1)) for k in range(6))
    return s,s+F(1,13*q**13)


lo_pi,hi_pi = F('3.14'),F(22,7)
lo_e,hi_e = F('2.718'),F('2.72')


def elementary():
    a,b = atan_bounds(5)
    c,d = atan_bounds(239)
    check(lo_pi<16*a-4*d<16*b-4*c<hi_pi,'Machin')
    e = sum(F(1,factorial(k)) for k in range(9))
    check(lo_e<e<e+F(2,factorial(9))<hi_e,'exp(1)')
    check(1+2*hi_pi<9 and (hi_pi**2/6)**3<5,'Gamma and zeta')


def gaussian():
    x,r,R = F('0.063'),F(1,4),F(5,4)
    check(F(1,16)<x<r<R and F(3,2)-R==r,'disks')
    check((100-R)**2>150*64 and (F(127,2)+r)**2<4100 and
          (F(19,2)+r)**2<100 and (F(3,2)+R)**2<100,'Gaussian peaks')
    check(200*hi_pi<(26-F(1,8))**2,'mass')
    C = 100*5*26/lo_pi
    M = 4*C*hi_e*10**10
    check(C<10**5 and M<10**16,'normalizations')
    check(6+R<F('0.07')*127 and F('1.605')**18<F('0.79')**2*lo_e**9,'grid peak')
    t = F('0.98')*254/800
    ratio = 1/(1+t+t**2/2)
    check(ratio<F('0.74') and 2/(8*(1-ratio))<26,'grid ratio')
    E1 = 10**15*hi_e**41/8**62
    E2 = 2*10**55*hi_e/(lo_e**floor(64*lo_pi)-1)
    E3 = 10**35*hi_e/lo_e**floor(F('0.98')*127**2/100)
    E4 = 10**35*hi_e**3*2**64/factorial(64)
    E = E1+E2+E3+E4
    check(E1<F('7e-24') and E2<F('1e-30') and E3<F('1e-31') and
          E4<F('1e-31') and E<F('8e-24'),'small disk')
    # Bound the differentiated *finite* sum directly. Independently bound
    # the full Taylor tail by the ratio between consecutive terms.
    finite = sum(j*x**(j-1)/r**j for j in range(1,35))
    q = x/R
    tail = 35*q**35/x/(1-F(36,35)*q)
    check(sum((x/r)**j for j in range(35))<finite<8,'coefficient errors')
    check(q**35/(1-q)<tail<600*q**35,'tail ratio')
    total = finite*E+M*tail
    check(total<F('5e-23')<F('1e-19'),'H and derivative')
    print('Gaussian budget below 5e-23, rational upper bound ~',float(total))


def fourier(D,T,P,d,Q,J):
    eps = F(1,d)
    dxlo,dxhi = 2*lo_pi/P,2*hi_pi/P
    check(D<Q**2*(2*lo_pi)**3 and 4000*Q**2<10**6,'conductor')
    a,b = atan_bounds(5)
    c,e = atan_bounds(239)
    check(2*J*(16*b-4*c)<23*P<2*(J+1)*(16*a-4*e),'node count')
    check(22<J*dxlo and J*dxhi<24 and (2*J+1)*dxhi<47,'Fourier grid')
    check(P>T+1 and eps<3*lo_pi/4,'strip')
    def B(s):
        k = 3*s//2
        return 500*Q**s*hi_e**ceil(s*eps)*factorial(k)/(lo_pi*eps**(k+1))
    tail = B(96)/155000**94
    poisson = (B(2)+B(10))/(lo_e**floor(64*lo_pi)-1)
    ratio = 1/(1+(eps-F(9,P))/8)
    check(0<ratio<1,'sample ratio')
    grid = 1000*Q**6*(6+P)**9/(16*lo_pi*(1-ratio)*lo_e**floor(eps*P))
    bins = 1000*P*Q**6*(6+P)**9*hi_e**4*F('3.15')**96/factorial(96)
    outer = 2*dxhi*B(12)/(lo_e**floor(10*(J+1)*dxlo)*(1-1/(1+10*dxlo)))
    r = 8/lo_e**floor(eps*P)
    check(0<r<1,'periodization ratio')
    alias = F(2*10**6*(4+P)**3,1)/((1-r)*lo_e**floor(eps*(P-T-1)))
    E = 47*(tail+poisson+grid+bins)+outer+alias
    check(E<({725:F('6.4e-51'),3981:F('2.3e-53')}[D])<F('1e-49'),'Mellin inversion')
    # Even allowing x <= 24 in place of 23 is sufficient.
    def rem(x,n):
        return 10**10*x**n/factorial(n)/(1-x/(n+1))
    x = 24*F('0.063')
    check(E+rem(x,64)<F('1e-48') and 4*E+24*rem(x,63)<F('1e-48')
          and E+rem(F(36),240)<F('1e-48'),'Fourier values and derivatives')
    print('D',D,'inversion below 1e-49, rational upper bound ~',float(E))


if __name__=='__main__':
    elementary()
    gaussian()
    fourier(725,512,2048,10,F('1.72'),7496)
    fourier(3981,128,1024,5,F('4.02'),3748)
