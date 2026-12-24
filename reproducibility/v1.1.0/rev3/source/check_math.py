"""Independent algebraic sanity checks on finite, synthetic batches; not a rerun of training."""
import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog
rng=np.random.default_rng(204)
C=rng.uniform(size=(17,4)); C/=C.sum(1,keepdims=True)
U,s,_=np.linalg.svd(C,full_matrices=False); Q=U[:,s>1e-10*s[0]]
B,r=Q.shape; P=np.eye(B)-Q@Q.T
np.testing.assert_allclose(P,P.T,atol=1e-12)
np.testing.assert_allclose(P@P,P,atol=1e-12)
np.testing.assert_allclose(C.T@P,0,atol=1e-12)
e=rng.normal(size=B); delta=rng.normal(size=C.shape[1])
np.testing.assert_allclose(P@(e+C@delta),P@e,atol=1e-12)
_,_,pivot=qr(Q.T,pivoting=True); I=pivot[:r]; J=pivot[r:]
D=np.zeros((B-r,B))
for k,j in enumerate(J):
    D[k,j]=1; D[k,I]=-np.linalg.solve(Q[I].T,Q[j]); D[k]/=np.abs(D[k]).sum()
np.testing.assert_allclose(D@Q,0,atol=1e-12)
assert np.linalg.matrix_rank(D)==B-r
np.testing.assert_allclose(D@P,D,atol=1e-12)
np.testing.assert_allclose(D@(C@delta),0,atol=1e-12)
for p in (1,2):
    assert np.linalg.norm(D@e,ord=p)/(B-r)**(1/p)<=np.linalg.norm(D,ord=p)*(B/(B-r))**(1/p)*np.linalg.norm(P@e,ord=p)/B**(1/p)+1e-12
# Same-composition identity
a=rng.normal(size=8); dif=a[:,None]-a
np.testing.assert_allclose(np.triu(dif**2,1).sum(),len(a)*np.sum((a-a.mean())**2))
# A binary toy phase pool: reference shifts cancel and the lower envelope includes the target.
C2=np.array([[1,0],[0,1],[.5,.5],[.5,.5]])
z=np.array([0.,0.,-.6,-.4])
def hulls(z):
    return np.array([z[i]-linprog(z,A_eq=C2.T,b_eq=c,bounds=(0,None),method='highs').fun for i,c in enumerate(C2)])
np.testing.assert_allclose(hulls(z),[0,0,0,.2],atol=1e-12)
np.testing.assert_allclose(hulls(z+C2@np.array([.7,-1.2])),hulls(z),atol=1e-12)
# Exact reported null-space counts
assert 5569-87-2380==3102 and 6923-86-3492==3345
print('PASS: orthogonality, projection invariance, DBCS rank and null space, induced norms, pair identity, toy hull invariance, reported rank arithmetic.')
# Bound and reference invariance hold even when the maximizing mixture changes.
PC2=np.eye(len(C2))-C2@np.linalg.pinv(C2)
z2=z+np.array([.02,-.03,.35,-.25])
e2=z2-z
assert np.max(np.abs(hulls(z2)-hulls(z))) <= np.sqrt(2)*np.linalg.norm(PC2@e2)+1e-12
assert hulls(z)[2] < hulls(z)[3] and hulls(z2)[2] > hulls(z2)[3]
print('PASS: hull bound with changed optimizing phase.')
