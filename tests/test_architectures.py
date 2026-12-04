from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
import config
from common import RawPixelModel, build_model, load_checkpoint, trunk_modules

ARCHS=list(config.ARCHITECTURES)


def test_only_mobilenet_v3_small_present():
    assert ARCHS==['mobilenet_v3_small']


@pytest.mark.parametrize('arch',ARCHS)
def test_forward_gives_four_probabilities(arch):
    model=RawPixelModel(build_model(pretrained=False,arch=arch)).eval()
    with torch.no_grad():p=model(torch.rand(2,3,224,224)*255)
    assert tuple(p.shape)==(2,4)
    assert torch.allclose(p.sum(dim=1),torch.ones(2),atol=1e-5)


@pytest.mark.parametrize('arch',ARCHS)
def test_trunk_freeze_leaves_only_head_trainable_then_unfreezes_last_blocks(arch):
    model=build_model(pretrained=False,arch=arch)
    trunk=trunk_modules(model,arch)
    n=len(trunk) if config.FINE_TUNE_LAST_N is None else config.FINE_TUNE_LAST_N
    assert len(trunk)>=n
    for block in trunk:
        for p in block.parameters():p.requires_grad=False
    trunk_ids={id(p) for b in trunk for p in b.parameters()}
    head=[p for p in model.parameters() if id(p) not in trunk_ids]
    assert head and all(p.requires_grad for p in head)          # head tidak ikut terkunci
    assert not any(p.requires_grad for b in trunk for p in b.parameters())
    for block in trunk[-n:]:
        for p in block.parameters():p.requires_grad=True
    assert any(p.requires_grad for p in trunk[-1].parameters())


@pytest.mark.parametrize('arch',ARCHS)
def test_checkpoint_roundtrip_and_arch_mismatch(arch,tmp_path):
    other='resnet50'  # nama arsitektur lain yang tidak didukung
    path=tmp_path/'m.pth'
    try:
        config.set_arch(arch)
        torch.save({'architecture':arch,'class_map':config.CLASS_MAP,
                    'model_state_dict':build_model(pretrained=False).state_dict()},path)
        model,_=load_checkpoint(path)
        assert tuple(model(torch.rand(1,3,224,224)).shape)==(1,4)
        torch.save({'architecture':other,'class_map':config.CLASS_MAP,
                    'model_state_dict':build_model(pretrained=False).state_dict()},path)
        with pytest.raises(ValueError):load_checkpoint(path)
    finally:
        config.set_arch(config.DEFAULT_ARCH)


def test_paths_are_separated_per_architecture():
    try:
        seen=set()
        for a in ARCHS:
            config.set_arch(a)
            seen.update({config.CHECKPOINT,config.ONNX_MODEL,config.TFLITE_MODEL,config.REPORTS_DIR})
        assert len(seen)==4*len(ARCHS)
    finally:
        config.set_arch(config.DEFAULT_ARCH)


def test_select_arch_reads_cli_flag_and_rejects_unknown():
    try:
        assert config.select_arch(['--arch','mobilenet_v3_small','--x'])==config.ARCH=='mobilenet_v3_small'
        assert config.select_arch(['--arch=mobilenet_v3_small'])=='mobilenet_v3_small'
        with pytest.raises(ValueError):config.select_arch(['--arch','efficientnet_b0'])
        with pytest.raises(ValueError):config.select_arch(['--arch','resnet50'])
    finally:
        config.set_arch(config.DEFAULT_ARCH)
