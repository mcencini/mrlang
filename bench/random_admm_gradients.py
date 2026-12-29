"""Random ADMM solves with their implicit gradient: with halves at every size, against none."""
import sys,time,random,os,collections,torch,mrlang as mr
from mrlang import _tape,_native,_splits
if sys.argv[1]=="card": _tape._on_card=lambda d: True
P=mr.priors; C=collections.Counter(); a,b_=_native.in_halves,_splits._along
def ih(x): C["points"]+=1; return a(x)
def al(p,w): r=b_(p,w); C["parts" if r is not None else "whole"]+=1; return r
_native.in_halves=ih; _splits._along=al
def draw(s):
    r=random.Random(s); g=torch.Generator().manual_seed(s)
    rank=r.choice([2,3,3]); sp=tuple(r.choice([8,9,12,14,16]) for _ in range(rank)); lead=r.choice([(),(),(2,),(3,)]) if rank==2 else ()
    n=lambda *z: torch.randn(z,dtype=torch.complex64,generator=g)
    maps=n(4,*sp); maps=maps/maps.abs().square().sum(0).sqrt()
    mask=(torch.rand((*lead,*sp[:-1],1),generator=g)<r.choice([.4,.7,1.])).float()
    if lead: maps=maps[:,None].expand(4,lead[0],*sp) if rank==2 else maps
    if sys.argv[1]=='cuda': maps,mask,GO=maps.cuda(),mask.cuda(),None
    A=mr.Sense(maps,mask=mask); shape=A.ishape; k=len(shape)
    x=n(*shape)
    for ax in range(k-rank,k): x=x.cumsum(ax)
    x=x/x.abs().max(); e=.02*n(*shape)
    b=A.N(x.to(maps.device))+e.to(maps.device)
    axes=sorted(r.sample(range(k-rank,k),r.randint(1,rank)))
    def one():
        w=r.choice([.003,.01,.03,.1]); q=r.random(); sc=[r.choice([.5,1.,2.]) for _ in axes] if r.random()<.3 else None
        j=(0,) if lead and len(shape)>rank and r.random()<.4 else ()
        if q<.45: return P.TotalVariation(axes,w,j,isotropic=r.random()<.7,scales=sc)
        if q<.9: return P.TotalGeneralizedVariation(axes,w,j,scales=sc)
        return P.L1(w)
    ps=[one() for _ in range(r.choice([1,1,1,2]))]
    how=dict(rho=r.choice([.1,.5,1.]),iters=r.choice([5,20,60]),alpha=r.choice([1.,1.6]),cg_iters=r.choice([4,10]))
    places=r.choice(["","0","3"])
    return A,b,ps,how,places,shape
def run(s,halves):
    os.environ["MRLANG_HALVES"]=str(halves); _tape._HALVED=0
    A,b,ps,how,places,shape=draw(s); os.environ["MRLANG_PLACES"]=places
    if not places: del os.environ["MRLANG_PLACES"]
    b=b.requires_grad_(); y=mr.admm(A.N,b,ps,**how); y.abs().square().sum().backward()
    return y.detach(),b.grad,(shape,ps,how,places)
rel=lambda p,q: float((p-q).norm()/q.norm())
s,end=int(sys.argv[2]),time.time()+float(sys.argv[3]); out=[]; n=0
while time.time()<end:
    try:
        h=run(s,1); w=run(s,0); out.append((rel(h[1],w[1]),rel(h[0],w[0]),s,str(w[2])))
    except Exception as e: print("ERR",s,type(e).__name__,str(e)[:200],flush=True)
    n+=1; s+=1
out.sort(reverse=True); g=[o[0] for o in out]
print(sys.argv[1],n,dict(C),"gradient median %.1e, worst"%g[len(g)//2]); [print(o) for o in out[:7]]
