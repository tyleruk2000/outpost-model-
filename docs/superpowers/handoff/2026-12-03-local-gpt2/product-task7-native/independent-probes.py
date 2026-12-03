import math
from types import SimpleNamespace
import pytest
import torch
from gpt2_product.comparison import measure,probability_bytes

def test_unequal_windows_weight_targets_not_window_means():
 class Model:
  training=True
  def eval(self):self.training=False
  def train(self,value=True):self.training=value
  def __call__(self,input_ids,**kwargs):
   n=input_ids.shape[1];p=.1 if n==2 else .8
   return SimpleNamespace(logits=torch.log(torch.tensor([1-p,p])).repeat(1,n,1))
 windows=[SimpleNamespace(split='validation',ids=(0,1),labels=(0,1),targets=1),SimpleNamespace(split='validation',ids=(0,1,1,1),labels=(0,1,1,1),targets=3)]
 model=Model();value=SimpleNamespace(model=model,preparation=SimpleNamespace(windows=windows,validation_targets=4))
 loss,count,_=measure(value,[0])
 assert count==4 and loss==pytest.approx((-math.log(.1)-3*math.log(.8))/4,abs=1e-6)
 assert abs(loss-(-math.log(.1)-math.log(.8))/2)>.1
 assert model.training

def test_vector_little_endian_is_exact_and_bounded():
 assert probability_bytes(torch.tensor([.25,.75],dtype=torch.float32))==bytes.fromhex('0000803e0000403f')
