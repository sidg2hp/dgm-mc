"""Basket controls on the filtration that reveals independent asset shocks."""
from math import comb

import numpy as np
from scipy.special import ndtr

STRIKE = np.exp(-0.05)


def call(mean, strike, vol):
    """Undiscounted expectation of (mean * unit-mean lognormal - strike)+."""
    safe = np.maximum(strike, 1e-200)
    d = np.log(mean / safe) / vol + vol / 2
    return np.where(strike > 0, mean * ndtr(d) - strike * ndtr(d-vol), mean-strike)


def standardized_moments(mass,vol,sd):
    d = len(mass)
    cumulants = np.zeros((6,d))
    raw = [np.exp(.5*j*(j-1)*vol**2) for j in range(6)]
    for j in range(1,6):
        cumulants[j] = raw[j]-sum(comb(j-1,k-1)*cumulants[k]*raw[j-k] for k in range(1,j))
    kappa = [0,0]+[np.sum(cumulants[j]*(mass/sd)**j) for j in range(2,6)]
    return np.array([0,kappa[2],kappa[3],kappa[4]+3*kappa[2]**2,
                             kappa[5]+10*kappa[3]*kappa[2]])


class Basket:
    def __init__(self, d, center, market, knots=13, *, design=None):
        if market not in {"base", "concentrated"}:
            raise ValueError("Unknown market")
        spots = center*np.exp(np.linspace(-.12, .12, d))
        weights = np.full(d, 1/d)
        if market == "base":
            self.common = .2*np.sqrt(.3)
            vol = np.full(d, .2*np.sqrt(.7))
        else:
            weights[:] = .65/(d-1)
            weights[0] = .35
            self.common = .035
            vol = np.linspace(.35,.65,d)
        if design is not None:
            heavy, narrow, volatile = design
            weights = np.full(d, .65/(d-1) if heavy else 1/d)
            if heavy:
                weights[0] = .35
            self.common = .035 if narrow else .2*np.sqrt(.3)
            vol = np.linspace(.35,.65,d) if volatile else np.full(d,.2*np.sqrt(.7))
        self._initialize(spots,weights,vol,knots)

    @classmethod
    def from_factors(cls,spots,weights,vol,common,knots=13):
        spots,weights,vol = (np.asarray(x,dtype=float) for x in (spots,weights,vol))
        if (spots.ndim!=1 or len(spots)<2 or weights.shape!=spots.shape or vol.shape!=spots.shape
            or not all(np.isfinite(x).all() and (x>0).all() for x in (spots,weights,vol))
            or not np.isclose(weights.sum(),1) or not np.isfinite(common) or common<=0):
            raise ValueError("Expected positive, normalized one-factor basket inputs")
        instance=cls.__new__(cls)
        instance.common=common
        instance._initialize(spots,weights,vol,knots)
        return instance

    def _initialize(self,spots,weights,vol,knots):
        mass = weights*spots
        variance = mass**2*np.expm1(vol**2)
        order = np.argsort(-variance, kind="stable")
        self.mass, self.vol = mass[order], vol[order]
        self.weights, self.spots = weights[order], spots[order]
        self.variance = variance[order]
        self.mean = mass.sum()
        self.sd = np.sqrt(variance.sum())
        # Centered cumulants of a sum of independent lognormals, scaled
        # before recurrence to avoid cancellation across d nearly equal means.
        self.moments = standardized_moments(self.mass,self.vol,self.sd)
        self.knots = self.mean + self.sd*np.linspace(-3,3,knots)
        self.knots = self.knots[self.knots > 0]
        self.remaining = (self.variance.sum()-np.cumsum(self.variance))/self.variance.sum()

    def amplitudes(self,z):
        return self.mass*np.exp(self.vol*z-.5*self.vol**2)

    def payoff(self,a):
        return call(a.sum(axis=1),STRIKE,self.common)

    def polynomial(self,a):
        q = (a.sum(axis=1)-self.mean)/self.sd
        return np.column_stack([q**j-self.moments[j-1] for j in range(1,6)])

    def geometric(self,z):
        # Weighted geometric payoff, integrating out the common shock.
        m = self.weights @ (np.log(self.spots)-.5*self.vol**2)
        v = np.sum((self.weights*self.vol)**2)
        price = call(np.exp(m+v/2),STRIKE,np.sqrt(self.common**2+v))
        return call(np.exp(m+z@(self.weights*self.vol)),STRIKE,self.common)-price

    def reveal(self,a,reverse=False):
        order = slice(None,None,-1) if reverse else slice(None)
        mass,vol = self.mass[order],self.vol[order]
        innovations = a[:,order]-mass
        current = self.mean+np.cumsum(innovations,axis=1)
        offset = current-a[:,order]
        var = self.variance[order]
        rem = (var.sum()-np.cumsum(var))/var.sum()
        # Sum predictable conditional innovations for each hinge and for a
        # second head modulated by the fraction of unrevealed variance.
        terms, modulated = [innovations.sum(axis=1)], [innovations@rem]
        for k in self.knots:
            delta = np.maximum(current-k,0)-call(mass,k-offset,vol)
            terms.append(delta.sum(axis=1))
            modulated.append(delta@rem)
        return np.column_stack(terms+modulated)

    def interpolant(self):
        pts = np.r_[0,self.knots,self.knots[-1]+self.sd]
        vals = np.r_[0,call(pts[1:],STRIKE,self.common)]
        slopes = np.diff(vals)/np.diff(pts)
        return np.r_[slopes[0],np.diff(slopes)]


def fit(y,x):
    centered = x-x.mean(axis=0)
    scale = np.maximum(centered.std(axis=0),1e-12)
    return np.linalg.lstsq(centered/scale,y-y.mean(),rcond=1e-7)[0]/scale
