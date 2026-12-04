from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'dataset'))
import numpy as np
import pytest
from PIL import Image, ImageFilter, ImageOps
import config
import imghash
import reliability
import split_dataset


def _photo(seed):
    rng=np.random.default_rng(seed)
    base=rng.integers(0,255,(12,12,3),dtype=np.uint8)
    return Image.fromarray(base).resize((120,120),Image.Resampling.BICUBIC)


def test_near_duplicates_detected_including_mirror_and_reencode(tmp_path):
    a=_photo(1);a.save(tmp_path/'a.png')
    a.filter(ImageFilter.GaussianBlur(0.8)).save(tmp_path/'a_blur.jpg',quality=60)
    ImageOps.mirror(a).save(tmp_path/'a_flip.png')
    _photo(2).save(tmp_path/'b.png')
    paths=sorted(tmp_path.iterdir())
    pairs=imghash.near_duplicate_pairs(imghash.hash_images(paths,config.NEAR_DUP_HASH_SIZE,0),config.NEAR_DUP_MAX_DISTANCE)
    names={frozenset((paths[i].name,paths[j].name)) for i,j,_ in pairs}
    assert frozenset(('a.png','a_blur.jpg')) in names
    assert frozenset(('a.png','a_flip.png')) in names
    assert not any('b.png' in n for n in names)


def test_group_labels_connect_transitively():
    labels=imghash.group_labels(5,[(0,1,1),(1,2,1)])
    assert labels[0]==labels[1]==labels[2] and labels[3]!=labels[0] and labels[4]!=labels[3]


def test_assign_groups_never_splits_a_group_and_hits_targets():
    files=[Path(f'{g}_{k}') for g in range(30) for k in range(3 if g<5 else 1)]
    groups=[[f for f in files if f.name.startswith(f'{g}_')] for g in range(30)]
    counts=split_dataset.calculate_split_counts(len(files))
    out=split_dataset.assign_groups(groups,counts,random.Random(0))
    where={f:s for s,fs in out.items() for f in fs}
    for g in groups:
        assert len({where[f] for f in g})==1
    assert sum(len(v) for v in out.values())==len(files)
    assert all(len(out[s])>0 for s in out)


def test_class_weights_inverse_frequency():
    import torch
    from common import class_weights
    w=class_weights([0]*6+[1]*2+[2]*2+[3]*2)
    assert w[0]<w[1]==w[2]==w[3]
    assert float((w*torch.tensor([6,2,2,2])).sum())==pytest.approx(12.0)


def test_scalar_metrics_negative_rates():
    names=list(config.CLASS_MAP.values());neg=3
    y=np.array([0,0,1,2,3,3,3,3]);p=np.array([0,3,1,2,3,3,0,3])
    m=reliability.scalar_metrics(reliability.confusion(y,p,4),names,neg)
    assert m['negative_false_positive_rate']==pytest.approx(0.25)   # 1 dari 4 bukan-hama dikira hama
    assert m['pest_missed_as_negative_rate']==pytest.approx(0.25)   # 1 dari 4 hama dikira bukan-hama
    assert m['recall_penggerek_batang']==pytest.approx(0.5)


def test_bootstrap_ci_brackets_point_estimate():
    names=list(config.CLASS_MAP.values())
    rng=np.random.default_rng(0);y=rng.integers(0,4,200);p=np.where(rng.random(200)<.8,y,rng.integers(0,4,200))
    ci=reliability.bootstrap_ci(y,p,names,3,n_boot=300)
    acc=float((y==p).mean())
    assert ci['accuracy_ci95_low']<=acc<=ci['accuracy_ci95_high']


def test_temperature_reduces_nll_for_overconfident_model():
    rng=np.random.default_rng(1);n=500
    y=rng.integers(0,4,n)
    logits=rng.normal(size=(n,4));logits[np.arange(n),y]+=1.0  # tebakan lemah
    p=np.exp(logits*6);p/=p.sum(1,keepdims=True)                # dibuat terlalu percaya diri
    T=reliability.fit_temperature(p,y)
    assert T>1.5 and reliability.nll(p,y,T)<reliability.nll(p,y)


def test_threshold_picks_lowest_meeting_target_or_none():
    conf=np.array([.99,.95,.9,.8,.6,.5]);correct=np.array([1,1,1,1,0,0],dtype=float)
    r=reliability.choose_threshold(conf,correct,target_accuracy=1.0,min_coverage=.5)
    assert r['threshold']==pytest.approx(.8) and r['coverage']==pytest.approx(4/6)
    assert reliability.choose_threshold(conf,np.zeros(6),0.95,.5)['threshold'] is None
