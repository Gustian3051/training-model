from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
import torch
import config
from common import RawPixelModel, build_model, load_checkpoint, split_files


def test_four_class_order():
    assert list(config.CLASS_MAP)==['01','02','03','04']
    assert config.CLASS_MAP['04']=='bukan_hama'


def test_raw_pixel_model_shape_probabilities():
    model=RawPixelModel(build_model(pretrained=False)).eval()
    with torch.no_grad():p=model(torch.rand(1,3,224,224)*255)
    assert tuple(p.shape)==(1,4)
    assert torch.allclose(p.sum(dim=1),torch.ones(1),atol=1e-5)


def test_fails_loudly_without_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):load_checkpoint(tmp_path/'missing.pth')


def test_fails_loudly_without_dataset(tmp_path):
    with pytest.raises(FileNotFoundError):split_files(tmp_path,'train')
