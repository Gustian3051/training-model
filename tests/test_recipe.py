from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch
import config
from common import build_model
from recipe import ModelEMA, make_loss, mix_batch, warmup_cosine


def test_mix_batch_disabled_returns_input(monkeypatch):
    monkeypatch.setattr(config,'MIX_PROB',0.0)
    x=torch.rand(4,3,8,8);y=torch.tensor([0,1,2,3])
    out,ya,yb,lam=mix_batch(x,y,np.random.default_rng(0))
    assert lam==1.0 and torch.equal(out,x) and torch.equal(ya,y)


def test_mix_batch_lambda_in_range_and_shape(monkeypatch):
    monkeypatch.setattr(config,'MIX_PROB',1.0)
    x=torch.rand(8,3,32,32);y=torch.arange(8)%4
    rng=np.random.default_rng(1)
    for _ in range(50):
        out,ya,yb,lam=mix_batch(x,y,rng)
        assert out.shape==x.shape and 0.0<=lam<=1.0 and torch.isfinite(out).all()


@pytest.mark.parametrize('kind',['ce','focal'])
def test_loss_finite_and_backprop(kind):
    logits=torch.randn(6,4,requires_grad=True);y=torch.tensor([0,1,2,3,0,1])
    w=torch.tensor([1.0,2.0,0.5,1.5])
    loss=make_loss(kind,w)(logits,y);loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_focal_with_gamma_zero_matches_ce(monkeypatch):
    logits=torch.randn(5,4);y=torch.tensor([0,1,2,3,1])
    f=make_loss('focal',None,smoothing=0.0,gamma=0.0)(logits,y)
    c=make_loss('ce',None,smoothing=0.0)(logits,y)
    assert torch.allclose(f,c,atol=1e-6)


def test_warmup_cosine_shape():
    p=torch.nn.Parameter(torch.zeros(1))
    opt=torch.optim.SGD([p],lr=1.0);sch=warmup_cosine(opt,100,10,0.01)
    lrs=[]
    for _ in range(100):
        lrs.append(opt.param_groups[0]['lr']);opt.step();sch.step()
    assert lrs[0]<lrs[9]<=1.0 and max(lrs)<=1.0+1e-9 and lrs[-1]<0.05


def test_ema_tracks_model():
    m=build_model(pretrained=False);ema=ModelEMA(m,decay=0.9)
    with torch.no_grad():
        for p in m.parameters():p.add_(1.0)
    for _ in range(200):ema.update(m)
    a=next(m.parameters());b=next(ema.module.parameters())
    assert torch.allclose(a,b,atol=1e-3)


@pytest.mark.parametrize('kind',['fp8','int32'])
def test_weight_only_variants_load_and_match(kind,tmp_path):
    import numpy as np, onnx, onnxruntime as ort
    from common import RawPixelModel
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'train'))
    import export_onnx_precisions as ep
    torch.manual_seed(0)
    model=RawPixelModel(torch.nn.Sequential(torch.nn.Conv2d(3,8,3,padding=1),torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(8,4))).eval()
    src=tmp_path/'m.onnx';dst=tmp_path/f'm_{kind}.onnx'
    torch.onnx.export(model,torch.rand(1,3,224,224)*255,str(src),input_names=['image'],output_names=['p'],dynamo=False)
    assert ep.make_weight_only(src,dst,kind)==2
    onnx.checker.check_model(str(dst))
    x=(np.random.default_rng(0).random((1,3,224,224))*255).astype('float32')
    a=ort.InferenceSession(str(src),providers=['CPUExecutionProvider']).run(None,{'image':x})[0]
    b=ort.InferenceSession(str(dst),providers=['CPUExecutionProvider']).run(None,{'image':x})[0]
    assert np.abs(a-b).max()<(1e-5 if kind=='int32' else 0.05)
