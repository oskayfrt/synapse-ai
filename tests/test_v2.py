import torch
from PIL import Image
from synapse.api import low_margin, standard_input
from synapse.models import transform

def test_low_margin():
    assert low_margin([.388,.233,.378,.001],.88)
    assert not low_margin([.995,.002,.003,0],.88)
    assert low_margin([.5,.5,0,0],None) is None

def test_default_input_matches_training():
    im=Image.new('RGB',(312,420))
    im.paste((120,100,90),(30,20,262,301))
    assert torch.equal(transform()(im),transform(prepared=True)(standard_input(im)))

def test_flat_input_rejected():
    import pytest
    from fastapi import HTTPException
    from synapse.api import analyze
    with pytest.raises(HTTPException) as err:
        analyze(Image.new('RGB',(224,224),'gray'))
    assert err.value.status_code==422
