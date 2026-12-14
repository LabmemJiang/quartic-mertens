"""Directed ball checks for the explicit inequalities in the proof."""
from math import factorial
from flint import arb, arb_series, ctx
from fields import check
from finite import line


def constants():
    ctx.cap = 4
    pi,g = arb.pi(),arb.const_euler()
    L2 = arb_series([2,1]).zeta().log()
    L3 = arb_series([3,1]).zeta().log()
    check(8*pi**4/arb(2).zeta()**4>106,'A')
    check(4*L3[1]>-1 and 8*L3[2]<1,'Euler bounds at 3')
    check(pi**2/6-1>arb('0.64') and arb(3).zeta()<arb('1.21'),'real')
    check(line(2)<2200000 and line(3)<25000000,'contour')
    for r in range(3):
        D = arb(40000 if r else 200000)
        b = D.log()/2-1-2*g-2*pi.log()-r*arb(2).log()
        U = b+arb(5)/2+r+4*L2[1]
        if r==0:
            check(b>arb('1.65') and b+U/3>2,'real baseline')
            check(106*arb(4)/6>line(2)/D,'real tail')
        elif r==1:
            check((2*b-2+pi**2/4)/2>arb('0.39'),'mixed P')
            check(4*pi**3*(-2*U/3).exp()/D.sqrt()<arb('0.25'),'mixed R1')
            check(arb(1)/4+pi**2/2-4*(pi**2/6-arb(5)/4)-1>0,'mixed R2')
        else:
            check(b+U/3>arb('0.03'),'complex P')
            check((D/(2*pi)**4).log()+1+4*arb(2).digamma()+4*L2[1]>0,'complex R1')
        check((D/(2*pi)**4).log()+arb(1)/2+4*arb(3).digamma()-1>0,'w')
        check(line(3)/D**2<arb('0.02'),'line at -5/2')
    check(arb(2).zeta()**4<8,'coefficient majorant')
    # Cauchy integral for Xi and its first three Taylor coefficients.
    for r in range(3):
        def gamma_product(s):
            return (arb(s)/2).gamma()**(4-2*r)*(arb(s).gamma()/2**s)**r
        check(gamma_product(24)<3*10**30 and arb('0.2').cos()**(-48)<3,'tail')
        check(8*arb(46)**2*3*10**30*3*2*(24*arb('2.5')+arb('6.25'))/
              (pi*160**22)<arb('1e-10'),'Dirichlet truncation')
        for s in (2,10):
            B = 8*arb(46)**s*gamma_product(s)*2**(2*s)*2*(s+1)
            check(B/((40*pi).exp()-1)<arb('1e-18'),'Poisson')
        check(8*arb(46)**6*gamma_product(6)*2**12*110*(-arb(96)).exp()
              <arb('1e-17'),'sample range')
        check(8*arb(46)**6*gamma_product(6)*108*16*arb('0.768')**35/
              factorial(35)<arb('1e-18'),'finite Taylor')
    gaussian_bounds()


def gaussian_bounds():
    # The discrete sum at each fixed centre is analytic in the small disk.
    pi,e = arb.pi(),arb(1).exp()
    r,R,x = arb(1)/4,arb(5)/4,arb('0.063')
    check(arb(1)/16<x<r<R and 2-arb(1)/2-R>=r,'Cauchy disks')
    check(1+2*pi<9 and arb(2).zeta()**3<5,'G and L')
    check((150*arb(64)).sqrt()+R<100,'Gaussian maximum')
    check((arb(64)-arb(1)/2+r)**2<4100 and
          (arb(10)-arb(1)/2+r)**2<100 and (arb(2)-arb(1)/2+R)**2<100,'real part')
    check((200*pi).sqrt()+arb(1)/8<26,'Gaussian mass')
    c = 100*5*26/pi  # both lines, with the Fourier normalization
    check(c<10**5 and 4*c*e*10**10<10**16,'H on the large circle')
    check(arb(6)+R<arb('0.07')*127 and
          (arb('1.07')*150/100)**9*(-arb(150)**2/5000).exp()<arb('0.79'),
          'polynomial on the grid tail')
    u = arb('0.98')
    ratio = (-u*254/800).exp()
    check(ratio<arb('0.74') and 2/(8*(1-ratio))<26,'two discrete tails')
    tail = arb(10)**5*arb(41).exp()*10**10/8**62
    alias = 2*arb(10)**5*e*10**50/((64*pi).exp()-1)
    grid = arb(10)**5*10**30*e*(-arb(127)**2*u/100).exp()
    bins = arb(10)**5*10**30*e*arb(2).exp()*2**64/factorial(64)
    check(tail<arb('7e-24') and alias<arb('1e-30') and
          grid<arb('1e-31') and bins<arb('1e-31'),'Gaussian errors')
    check(tail+alias+grid+bins<arb('8e-24'),'small disk')
    # Bound the differentiated tail of H itself, separately from the
    # differentiated polynomial of coefficient errors on the small circle.
    q,p = x/R,x/r
    f0,f1 = 1/(1-q),(35/(1-q)+q/(1-q)**2)/x
    g0,g1 = 1/(1-p),1/(r*(1-p)**2)
    check(f0<f1<600 and g0<g1<8,'geometric sums for H and derivative')
    remainder = arb(10)**16*600*q**35
    check(remainder<arb('1e-24') and remainder+8*arb('8e-24')<arb('7e-23')
          and arb('7e-23')<arb('1e-19'),'combined H and derivative errors')
