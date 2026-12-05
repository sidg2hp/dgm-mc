import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from dgm_mc.certified import QuantizedSplit
from dgm_mc.reveal import Basket,STRIKE,call


@pytest.mark.parametrize("common", [.035,.11,.3])
def test_quantization_gap_and_mass(common):
    b=Basket.from_factors([.96,1.09],[.4,.6],[.25,.4],common)
    head=QuantizedSplit(b,25)
    mass=head.slopes[1:]
    assert np.all(mass>0)
    np.testing.assert_allclose([mass.sum(),mass@head.knots],[1,STRIKE],atol=3e-15)
    a=np.r_[np.linspace(.1,2,5001),head.knots]
    gap=call(a,STRIKE,common)-np.maximum(a[:,None]-head.knots,0)@mass
    assert gap.min()>=-1e-14
    np.testing.assert_allclose(gap.max(),head.delta,atol=2e-15)


@pytest.mark.parametrize("bulk", [.55,1.3])
def test_lead_head_integrates_to_zero_for_fixed_bulk(bulk):
    b=Basket.from_factors([.96,1.09],[.4,.6],[.25,.4],.1)
    net=QuantizedSplit(b,9)
    def value(z):
        a=np.array([[b.mass[0]*np.exp(b.vol[0]*z-.5*b.vol[0]**2),bulk]])
        return (net.heads(a)[0]@net.slopes).item()*norm.pdf(z)
    points=[(np.log((k-bulk)/b.mass[0])+.5*b.vol[0]**2)/b.vol[0] for k in net.knots if k>bulk]
    ans=quad(value,-12,12,points=[x for x in points if -12<x<12],epsabs=1e-12)[0]
    assert abs(ans)<2e-12


def test_bulk_moment_centering_by_gaussian_quadrature():
    b=Basket.from_factors([.96,1.09],[.4,.6],[.25,.4],.1)
    net=QuantizedSplit(b,9)
    x,w=np.polynomial.hermite.hermgauss(40)
    a=b.amplitudes(np.column_stack([x*0,np.sqrt(2)*x]))
    np.testing.assert_allclose(w@net.heads(a)[1]/np.sqrt(np.pi),0,atol=2e-11)



def test_prospective_width_choice_and_shared_bulk_twins():
    from dgm_mc.width_study import TARGET, choose, leading_mse

    assert choose({9: 2*TARGET, 25: TARGET, 65: 0}) == 25
    assert choose({9: 2*TARGET, 25: 2*TARGET, 65: 2*TARGET}) == 65
    b = Basket.from_factors([.96,1.09],[.4,.6],[.25,.4],.1)
    net = QuantizedSplit(b,9)
    a = b.amplitudes(np.array([[.3,-.1],[-.2,.8]]))
    assert leading_mse(net,a,a[:,0]) == pytest.approx(0,abs=1e-28)
    assert leading_mse(net,a,a[::-1,0]) > 0
