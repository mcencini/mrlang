import os,sys,torch
T=os.environ["TREE"]  # the checkout; python shots_by_places.py [cuda big]
sys.path[:0]=[T+"/src",T+"/src/tests"]
import mrlang as mr; from mrlang import _places,_layout
print(mr.__file__)
def ref(maps,masks,ph,lam,b):   # exact normal in double, CG to 1e-13
    maps,ph,b=(t.to(torch.complex128) for t in (maps,ph,b)); masks=masks.double(); ax=(-3,-2,-1)
    F=lambda v:torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(v,ax),dim=ax,norm="ortho"),ax); Fi=lambda v:torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(v,ax),dim=ax,norm="ortho"),ax)
    N=lambda x:sum(p.conj()*(maps.conj()*Fi(k*F(maps*(p*x)))).sum(0) for k,p in zip(masks,ph))+lam*x
    x=torch.zeros_like(b); r=b.clone(); p=r.clone(); rs=(r.conj()*r).sum().real
    for i in range(20000):
        q=N(p); a=rs/(p.conj()*q).sum().real; x+=a*p; r-=a*q; n=(r.conj()*r).sum().real
        if n<1e-26*(b.conj()*b).sum().real: break
        p=r+n/rs*p; rs=n
    return x,N
import torch as _t
D=_t.device(sys.argv[1] if len(sys.argv)>1 else "cpu"); BIG=len(sys.argv)>2
for seed in range(4):
    g=torch.Generator().manual_seed(seed); s=[(12,16,20),(16,24,24),(20,16,32),(24,24,16)][seed]; S=[1,3,2,4][seed]
    c=lambda *t:torch.randn(*t,dtype=torch.complex64,generator=g)
    maps=c(4,*s)/8**.5; ph=torch.polar(torch.ones(S,*s),6*torch.rand(S,*s,generator=g)); from importlib import util
    sp=util.spec_from_file_location("ai",T+"/bench/around_image.py"); ai=util.module_from_spec(sp); sys.path.insert(0,T+"/bench"); sp.loader.exec_module(ai)
    s=(96,128,128) if BIG else (24,32,32) if seed<2 else (32,48,48); m2=ai.scene(s,4); maps=m2[1].to(torch.complex64); ph=torch.stack([ai.smooth(s,50+i) for i in range(S)]).to(torch.complex64); ph=ph/ph.abs(); mk0=(torch.rand(S,*s[:2],1,generator=g)<.4).float()
    mk=torch.stack([ai.lines(s,5+i).float().reshape(*s[:2],1) for i in range(S)])
    maps,ph,mk=maps.to(D),ph.to(D),mk.to(D)
    A=mr.stack([mr.Sense(maps,mask=k)@mr.Diagonal(p,s) for k,p in zip(mk,ph)]) if S>1 else mr.Sense(maps,mask=mk[0])@mr.Diagonal(ph[0],s)
    b=A.H(A(m2[0].to(D))); lam=1e-3; x,N=ref(maps,mk,ph,lam,b); rel=lambda a,b:float((a-b).norm()/b.norm())
    print("seed",seed,s,"shots",S,"normal %.1e"%rel(A.N(b)+lam*b,N(b.to(torch.complex128))))
    for how in ({"iters":100},{"iters":300},{"iters":1000}):
        r={}
        for pl in ("0","1","4"):
            os.environ["MRLANG_PLACES"]=pl; made=[]; plan=_places.plan
            def seen(*a,**k): made.append(plan(*a,**k)); return made[-1]
            _places.plan=seen; r[pl]=mr.cg(A.N,b,lam=lam,**how); _places.plan=plan; used=any(m is not None for m in made)
            res=rel(N(r[pl].to(torch.complex128)),b.to(torch.complex128)); r[pl]=(r[pl],res,used)
        print("  ",how,"places against whole %.1e %.1e;"%(rel(r["1"][0],r["0"][0]),rel(r["4"][0],r["0"][0]))," error",*["%.1e"%rel(r[p][0],x) for p in r]," residual",*["%.1e"%r[p][1] for p in r]," by places",*[r[p][2] for p in r])
