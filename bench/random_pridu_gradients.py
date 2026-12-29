"""Random primal-dual solves with their implicit gradient, halves at every size against none.
python random_pridu_gradients.py cpu|card|cuda SEED SECONDS"""
import sys,time,collections,random,os,torch,mrlang as mr
from mrlang import _tape,_native
if sys.argv[1]=="card": _tape._on_card=lambda d: True
P=mr.priors
def draw(s):
    r=random.Random(s); g=torch.Generator().manual_seed(s)
    rank=r.choice([2,3,3]); sp=tuple(r.choice([8,9,12,14,16]) for _ in range(rank)); lead=r.choice([(),(),(2,),(3,)]) if rank==2 else ()
    n=lambda *z: torch.randn(z,dtype=torch.complex64,generator=g)
    maps=n(4,*sp); maps=maps/maps.abs().square().sum(0).sqrt()
    mask=(torch.rand((*lead,*sp[:-1],1),generator=g)<r.choice([.4,.7,1.])).float()
    if lead: maps=maps[:,None].expand(4,lead[0],*sp)
    if sys.argv[1]=='cuda': maps,mask=maps.cuda(),mask.cuda()
    A=mr.Sense(maps,mask=mask); shape=A.ishape; k=len(shape)
    x=n(*shape)
    for ax in range(k-rank,k): x=x.cumsum(ax)
    x=x/x.abs().max(); e=.02*n(*shape); b=A.N(x.to(maps.device))+e.to(maps.device)
    axes=sorted(r.sample(range(k-rank,k),r.randint(1,rank)))
    def one():
        w=r.choice([.003,.01,.03,.1]); q=r.random(); sc=[r.choice([.5,1.,2.]) for _ in axes] if r.random()<.3 else None
        j=(0,) if lead and len(shape)>rank and r.random()<.4 else ()
        if q<.4: return P.TotalVariation(axes,w,j,isotropic=r.random()<.7,scales=sc)
        if q<.9: return P.TotalGeneralizedVariation(axes,w,j,scales=sc)
        return P.L1(w)
    ps=[one() for _ in range(r.choice([1,1,1,2]))]
    how=dict(iters=r.choice([5,20,60]),tol=r.choice([0,1e-4]))
    return A,b,ps,how,r.choice(["","0","3"]),r.random()<.3
def solve(A,b,ps,how):
    if len(sys.argv)>5 and sys.argv[5]=="fista": return mr.fista(A.N,b,P.L1(.02),**how)
    if len(sys.argv)>5 and sys.argv[5]=="admm": return mr.admm(A.N,b,ps,rho=.5,cg_iters=5,iters=how["iters"])
    return mr.pridu(A.N,b,ps if len(ps)>1 else ps[0],**how)
C=collections.Counter(); own=_native.Rough.__new__
_tape._HALVED=0
def last(made,begin,total,_own=_tape.last):
    C["rough" if any(isinstance(v,_native.Rough) for v in total) else "whole"]+=1; return _own(made,begin,total)
_tape.last=last
def run(s,halves):
    os.environ["MRLANG_HALVES"]=str(halves); A,b,ps,how,places,both=draw(s); os.environ.pop("MRLANG_PLACES",None)
    if places: os.environ["MRLANG_PLACES"]=places
    how["tol"]=0; how["iters"]=[5,20,60,200][s%4]
    b.requires_grad_(); y=solve(A,b,ps,how); y.abs().square().sum().backward(); return y.detach(),b.grad,(tuple(b.shape),ps,how,places)
rel=lambda p,q: float((p-q).norm()/q.norm())
s,end=int(sys.argv[2]),time.time()+float(sys.argv[3]); out=[]; n=0
while time.time()<end:
    try:
        h=run(s,1); w=run(s,0); out.append((rel(h[1],w[1]),rel(h[0],w[0]),s,float(w[1].norm()),str(w[2])))
    except Exception as e: print("ERR",s,type(e).__name__,str(e)[:200],flush=True)
    n+=1; s+=1
out.sort(reverse=True); g=[o[0] for o in out]
print(sys.argv[1],n,dict(C),"gradient median %.1e, above 1e-3: %d, worst"%(g[len(g)//2],sum(x>1e-3 for x in g))); [print(o) for o in out[:5]]
