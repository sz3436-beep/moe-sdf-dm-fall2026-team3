import pytest
import torch
from moe_sdf import ModelConfig
from moe_sdf.linear_attention import LinearMoESDF


@pytest.mark.parametrize('mode', ['gaussian_shared', 'gaussian_per_expert'])
def test_factorization(mode, monkeypatch):
    torch.manual_seed(1)
    net = LinearMoESDF(torch.randn(11,3),torch.randn(11,3),
                       ModelConfig(modulation=mode,sigma_init=.7),
                       sigma_init=torch.linspace(.45,.9,11) if mode.endswith('expert') else None).double().eval()
    with torch.no_grad():
        net.alpha.normal_()
    x = torch.randn(8,3,dtype=torch.double)
    k,b,s = net.key_vectors()
    q = net.query_vector(x,s)
    torch.testing.assert_close((q@k.T+b).softmax(1),net.attention(x))
    f,parts = net(x,True)
    torch.testing.assert_close(f,(net.attention(x)*(parts['ell']+parts['residual'])).sum(1))
    cache = net.prepare(64)
    _,w,_,_ = cache
    direct = ((q@w.T).exp() @ (k@w.T+(b-k.square().sum(1)/2)[:,None]).exp().T)
    expected = ((direct/direct.sum(1,keepdim=True) @ net.values())*net.features(x)).sum(1)
    for name in ['keys','values','key_vectors','augmented_qk','attention']:
        monkeypatch.setattr(net,name,lambda *args: pytest.fail('expert access'))
    torch.testing.assert_close(net.predict_cached(x,cache),expected)
    net.train()
    with pytest.raises(ValueError):
        net.predict_cached(x,cache)


def test_training_gradients():
    net = LinearMoESDF(torch.randn(9,3),torch.randn(9,3),ModelConfig())
    x = torch.randn(7,3,requires_grad=True)
    f = net(x)
    g, = torch.autograd.grad(f.sum(),x,create_graph=True)
    (g.square().mean()+f.mean()).backward()
    assert torch.isfinite(net.alpha.grad).all()
