"""One synthetic PyTorch update with a frozen reference gradient ratio."""
import numpy as np
import torch

from gc_cns import auxiliary_loss, basis, control_bases, composition
from gc_cns.calibration import grad_norm, pooled_coefficients

torch.manual_seed(204)
x = torch.tensor([[0., .2], [1., -.4], [-.7, 1.], [.5, .1]])
y = torch.tensor([.2, -.4, .1, .7])
c = np.stack([composition(z) for z in [[1], [1,8], [8], [1,8]]])
q = basis(c)
qs, qr, _ = control_bases(q, 20261126, 0)
model = torch.nn.Linear(2, 1)
params = tuple(model.parameters())
model.eval()
pred = model(x).reshape(-1)
losses = {"mae":(pred-y).abs().mean(), "chemical":auxiliary_loss(pred,y,q),
          "random":auxiliary_loss(pred,y,qr),"shuffled":auxiliary_loss(pred,y,qs)}
record = {"gradient_norm":{k:grad_norm(v,params) for k,v in losses.items()},
          "rank":q.shape[1],"size":len(y)}
_,_,weights = pooled_coefficients([record])
model.train()
optimizer = torch.optim.AdamW(params, lr=.001)
optimizer.zero_grad()
prediction = model(x).reshape(-1)
loss = (prediction-y).abs().mean() + weights["chemical"]*auxiliary_loss(prediction,y,q)
loss.backward()
optimizer.step()
print("Synthetic CPU step completed", weights["chemical"], float(loss.detach()))
