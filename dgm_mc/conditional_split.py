"""Two orthogonal heads for the largest-variance asset and the remaining basket."""
import numpy as np

from .reveal import STRIKE, call, standardized_moments


class SplitControl:
    def __init__(self,basket,knots=25):
        self.basket = basket
        self.bulk_mean = basket.mass[1:].sum()
        self.bulk_sd = np.sqrt(basket.variance[1:].sum())
        self.bulk_moments = standardized_moments(basket.mass[1:],basket.vol[1:],self.bulk_sd)
        self.knots = STRIKE*np.exp(np.linspace(-6,6,knots)*basket.common)
        # Secants on the transition band with exact asymptotic slopes 0 and 1.
        slopes = np.diff(call(self.knots,STRIKE,basket.common))/np.diff(self.knots)
        self.slopes = np.r_[0,np.diff(np.r_[0,slopes,1])]

    def heads(self,a):
        bulk = a[:,1:].sum(axis=1)
        total = bulk+a[:,0]
        expectation = call(self.basket.mass[0],self.knots-bulk[:,None],self.basket.vol[0])
        centered = np.maximum(total[:,None]-self.knots,0)-expectation
        linear = a[:,0]-self.basket.mass[0]
        lead = np.column_stack([linear,centered])
        q = (bulk-self.bulk_mean)/self.bulk_sd
        poly = np.column_stack([q**j-self.bulk_moments[j-1] for j in range(1,6)])
        return lead,poly
