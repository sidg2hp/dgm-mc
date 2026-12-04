"""Conditional Jensen spline under the tilted lognormal strike distribution."""
import numpy as np
from scipy.special import ndtr, ndtri

from .conditional_split import SplitControl
from .reveal import STRIKE,call


class QuantizedSplit(SplitControl):
    def __init__(self,basket,width):
        super().__init__(basket,width)
        c=basket.common
        mu=np.log(STRIKE)-c*c/2
        # Equal probability under density proportional to sqrt(strike density).
        z=c+np.sqrt(2)*ndtri(np.linspace(0,1,width+1))
        probability=np.diff(ndtr(z))
        first_moment=STRIKE*np.diff(ndtr(z-c))
        self.knots=first_moment/probability
        self.slopes=np.r_[0,probability]
        m=(np.log(self.knots)-mu)/c
        gaps=self.knots*(ndtr(m)-ndtr(z[:-1]))-STRIKE*(ndtr(m-c)-ndtr(z[:-1]-c))
        self.delta=float(np.max(gaps))


def classical(b,z,a):
    """Conditioned geometric-exercise and weighted single-call upper controls."""
    c=b.common
    g=(np.log(b.spots)-.5*b.vol**2+z*b.vol)@b.weights
    h=(g-.5*c*c-np.log(STRIKE))/c
    conditional=a.sum(axis=1)*ndtr(h+c)-STRIKE*ndtr(h)
    m=b.weights@(np.log(b.spots)-.5*b.vol**2)-c*c/2
    v=c*c+np.sum((b.weights*b.vol)**2)
    mean=b.mass@ndtr((m-np.log(STRIKE)+c*c+b.weights*b.vol**2)/np.sqrt(v))
    mean-=STRIKE*ndtr((m-np.log(STRIKE))/np.sqrt(v))
    upper=call(a/b.weights,STRIKE,c)@b.weights
    upper_mean=b.weights@call(b.spots,STRIKE,np.sqrt(c*c+b.vol**2))
    return np.column_stack([conditional-mean,upper-upper_mean])
