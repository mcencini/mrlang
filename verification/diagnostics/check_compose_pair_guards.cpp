// CPU-only planner correspondence for dual ramps. Does not execute any.cu or pair.cuh.
// Run against runtime/common/compose.h from PR #398 or a compatible later head:
// c++ -std=c++17 -O1 -g -fsanitize=undefined -fno-sanitize-recover=all -Wall -Wextra -Werror -I runtime verification/diagnostics/check_compose_pair_guards.cpp -o /tmp/pair_guards
#include "common/compose.h"
#include <complex>
#include <cstdlib>
#include <iostream>
#include <string>
using namespace mrlang::compose;

using C = std::complex<double>;
using Volume = std::vector<C>;
using Numbers = std::array<double,3>;
static size_t positives=0, negatives=0, descriptors=0, address_cases=0, derivatives=0;
static void check(bool yes, const char* message) {
  if (!yes) { std::cerr << "FAIL: " << message << '\n'; std::exit(1); }
}
static int64_t entries(const Triple& g) { return g[0]*g[1]*g[2]; }
static Factor factor(Factor::Kind kind, int axis, const Triple& g, bool adj=false, int flags=0) {
  Factor x{};
  x.kind=kind; x.axis=axis+1; x.flags=flags; x.adjoint=adj;
  x.in_rank=x.out_rank=4; x.in[0]=x.out[0]=2;
  for (int a=0;a<3;++a) x.in[a+1]=x.out[a+1]=g[a];
  if (kind==Factor::TRANSFORM) x.axes[axis+1]=1;
  return x;
}
struct Leg { int axis, row, other; bool gathers; };
static void append(std::vector<Factor>& ff, const Triple& g, Leg l) {
  ff.push_back(factor(Factor::TRANSFORM,l.axis,g));
  Factor r=factor(Factor::RAMP,l.axis,g,false,l.gathers?Factor::GATHERS:Factor::CHANGES);
  r.type=l.row; r.axes[0]=l.other;
  ff.push_back(r); ff.push_back(factor(Factor::TRANSFORM,l.axis,g,true));
}
static Plan plan_for(const std::vector<Factor>& f, bool phases=false) {
  Limits limits{}; limits.phases=phases;
  return plan(f.data(),int64_t(f.size()),limits);
}
static void endpoint(const Place& p,int array,int64_t image,int64_t step) {
  check(p.array==array && p.image==image && p.step==step,"image identity/step");
  check(!p.adds,"no accidental output accumulation");
}
static void pair(const Pass& p,const Triple& g,Leg spec,int input,int output) {
  check(p.kind==Pass::ROUND && p.axis==spec.axis && p.forward && !p.centred,"paired transform orientation");
  check(p.count==2 && p.rows==2 && p.matrices.size()==1,"pair cardinality, one matrix");
  check(p.in==g && p.out==g && p.length==g[spec.axis] && p.from==0 && p.to==0,"whole grid and frequency axis");
  check(p.middle.empty() && p.load.weights.empty() && p.store.weights.empty(),"no extraneous weights");
  check(p.scale[0]==1.f/float(p.length) && p.scale[1]==0.f,"two-transform normalization");
  const auto& m=p.matrices.front();
  const auto& z=m.phase;
  check(m.number==PHASES && z.axis==spec.axis && z.row==spec.row && z.other==spec.other && z.gathers==spec.gathers,"phase table identity");
  check(z.of==g && z.from==Triple{} && z.sign==1.f,"phase origin and sign");
  // Coordinates use [z,y,x]; the first number is the faster non-transform axis.
  int fast=-1,slow=-1;
  for (int a=2;a>=0;--a) if(a!=spec.axis) { if(fast<0)fast=a;else slow=a; }
  check(z.lo()==fast && z.hi()==slow,"phase axes");
  endpoint(p.load,input,0,1); endpoint(p.store,output,0,1);
  ++descriptors;
}
// Independent logical endpoint addresses: allocate one vector per volume, use
// distinct sentinel identifiers (not pointer differences), and check that actual
// plan image indices select the intended logical volume, including absent whole
// groups. This checks descriptor routing only, not Any::sides or pointer ABI.
static void chosen(const Place& group, int64_t count, const std::vector<int>& list,
                   const std::vector<int>& expected) {
  check(int64_t(expected.size())==count,"address fixture shape");
  for(int64_t c=0;c<count;++c) {
    const auto at=group.image+c*group.step;
    check(at>=0 && size_t(at)<list.size(),"address index bounds");
    check(list[size_t(at)]==expected[size_t(c)],"logical address/absence mapping");
    ++address_cases;
  }
}
static void positive(const Triple& g,std::vector<Leg> legs,int K=0,bool back=false,bool phases=false) {
  std::vector<Factor> ff;
  std::vector<float> basis(size_t(2*K),1.f);
  Factor mix{},view{};
  if(K) {
    mix.kind=Factor::MATRIX;mix.in_rank=mix.out_rank=5;
    mix.in[0]=mix.out[0]=2;mix.in[1]=1;mix.out[1]=K;mix.axis=1;
    mix.adjoint=!back;mix.strides[0]=1;mix.strides[1]=1;
    mix.data=reinterpret_cast<const char*>(basis.data());
    view.kind=Factor::VIEW;view.in_rank=5;view.out_rank=4;
    view.in[0]=view.out[0]=2;view.in[1]=1;view.adjoint=back;
    for(int a=0;a<3;++a) { mix.in[a+2]=mix.out[a+2]=g[a];view.in[a+2]=view.out[a+1]=g[a]; }
    if(!back) {ff.push_back(mix);ff.push_back(view);}
  }
  for(const Leg& l:legs)append(ff,g,l);
  if(K && back) {ff.push_back(view);ff.push_back(mix);}
  const Plan p=plan_for(ff,phases);
  if(!p.good)std::cerr << "planner refused: " << p.why << '\n';
  check(p.good && p.parts.size()==1,"valid paired product accepted as one part");
  const auto& part=p.parts.front();
  check(p.input==g && p.output==g && p.inputs==(K&&!back?2*K:2) && p.outputs==(K&&back?2*K:2),"plan endpoints");
  check(part.passes.size()==legs.size()+(K?2:0),"no lost/reordered paired transform");
  const bool held=K || legs.size()>1;
  check(part.arrays.size()==size_t(held) && p.work==(held?2*entries(g):0),"at most one paired intermediate");
  if(held)check(part.arrays[0].box==g && part.arrays[0].images==2 && part.arrays[0].offset==0,"two full work volumes");
  int64_t j=0;
  if(K&&!back)j=2;
  for(size_t n=0;n<legs.size();++n) {
    const auto& pass=part.passes[size_t(j)+n];
    pair(pass,g,legs[n],(n==0&&(!K||back))?Place::INPUT:0,
         (n+1==legs.size()&&(!K||!back))?Place::OUTPUT:0);
    // Work, load and output volumes need not be consecutive. The logical
    // order must still be 0,1, including a zero tangent/rejected output.
    const std::vector<int> work={103,17}, zero={103,-1}, discard={-1,17};
    chosen(pass.load,2,work,work);chosen(pass.store,2,work,work);
    if(pass.load.array==Place::INPUT)chosen(pass.load,2,zero,zero);
    if(pass.store.array==Place::OUTPUT)chosen(pass.store,2,discard,discard);
  }
  if(K) {
    const size_t start=back?legs.size():0;
    for(int c=0;c<2;++c) {
      const auto& pass=part.passes[start+size_t(c)];
      check(pass.kind==Pass::MATRIX && pass.matrices.size()==1,"basis group separate from pair");
      check(pass.count==(back?1:K) && pass.rows==(back?K:1),"basis input/output cardinality");
      endpoint(pass.load,back?0:Place::INPUT,back?c:c*K,back||K==1?0:1);
      endpoint(pass.store,back?Place::OUTPUT:0,back?c*K:c,!back||K==1?0:1);
      std::vector<int> many(size_t(2*K)), expected(size_t(K),0);
      for(int q=0;q<2*K;++q)many[size_t(q)]=100+9*q;
      for(int q=0;q<K;++q)expected[size_t(q)]=many[size_t(c*K+q)];
      const auto& outside=back?pass.store:pass.load;
      chosen(outside,K,many,expected);
      if(c==(back?0:1)) {
        for(int q=0;q<K;++q)many[size_t(c*K+q)]=expected[size_t(q)]=-1;
        chosen(outside,K,many,expected);
      }
    }
  }
  ++positives;
}
static void refused(const std::vector<Factor>& f) {
  for(bool phases:{false,true}) {
    const auto p=plan_for(f,phases);
    check(!p.good && p.parts.empty(),"unsupported phase-matrix pattern must decline, not silently fuse");
    ++negatives;
  }
}
static void guards(const Triple& g,int a,bool gathers) {
  std::vector<Factor> ff;append(ff,g,{a,0,1,gathers});
  Factor F=ff[0],M=ff[1],B=ff[2],bad=M;
  refused({B,M,F});refused({F,M,F});refused({M,B});refused({F,M});
  bad.axis=(a+1)%3+1;
  if(g[(a+1)%3]>1)refused({F,bad,B});
  bad=M;bad.adjoint=1;refused({F,bad,B});
  bad=B;bad.flags=Factor::CENTRED;refused({F,M,bad});
  // A nontrivial ordinary weight inserted between the transform and the
  // matrix invalidates the special three-adjacent-core path.
  float real=2.f;
  bad=factor(Factor::WEIGHTS,a,g);bad.type=REALS;bad.data=reinterpret_cast<const char*>(&real);
  refused({F,bad,M,B});refused({F,M,bad,B});
}
static int64_t index(Triple q,const Triple& g) {return (q[0]*g[1]+q[1])*g[2]+q[2];}
static Triple coordinate(int64_t i,const Triple& g) {
  return {i/(g[1]*g[2]),(i/g[2])%g[1],i%g[2]};
}
static const double pi=std::acos(-1.);
static Volume dft(const Volume& v,const Triple& g,int a,bool forward) {
  Volume out(v.size());
  for(int64_t i=0;i<entries(g);++i) {
    Triple q=coordinate(i,g);const int64_t k=q[a];
    for(int64_t j=0;j<g[a];++j) {
      q[a]=j;out[size_t(i)]+=v[size_t(index(q,g))]*std::polar(1.,(forward?-2:2)*pi*double(j*k)/double(g[a]));
    }
  }
  return out;
}
// Mathematical reference using a direct (unnormalized) DFT and independent
// integer frequency numbering; not the production fused pair implementation.
static Volume moved(const Volume& v,const Triple& g,int a,const Numbers& n) {
  Volume t=dft(v,g,a,true);
  for(int64_t i=0;i<entries(g);++i) {
    const auto q=coordinate(i,g);
    int l=-1,h=-1;for(int d=2;d>=0;--d)if(d!=a){if(l<0)l=d;else h=d;}
    const auto k=q[a]<(g[a]+1)/2?q[a]:q[a]-g[a];
    const double by=n[0]*double(q[l]-g[l]/2)+n[1]*double(q[h]-g[h]/2)+n[2];
    t[size_t(i)]*=std::polar(1.,-2*pi*double(k)*by/double(g[a]));
  }
  t=dft(t,g,a,false);for(auto& x:t)x/=double(g[a]);return t;
}
static void derivatives_of(const Triple& g,int a) {
  const Numbers n={.017,-.021,.045},rate={.073,.089,-.11};
  const double eps=1e-6;
  Volume x(size_t(entries(g))),y(x.size());
  for(size_t i=0;i<x.size();++i){x[i]={double(i%7)-3.,double(i%5)-2.};y[i]={double(i%11)-5.,double(i%3)-1.};}
  std::vector<Factor> f;append(f,g,{a,0,1,false});const Plan cp=plan_for(f);
  check(cp.good,"CHANGES derivative plan");
  const auto& p=cp.parts[0].passes[0]; const auto z=p.matrices[0].phase;
  // Evaluate the matrix descriptor with spectrum from the direct DFT, not
  // with production kernel code. Test an absent tangent as zero as well.
  for(bool missing:{false,true}) {
    Volume dx=dft(x,g,a,true),dy=missing?Volume(x.size()):dft(y,g,a,true);
    for(int64_t i=0;i<entries(g);++i) {
      const auto q=coordinate(i,g);
      const auto k=q[z.axis]<(z.of[z.axis]+1)/2?q[z.axis]:q[z.axis]-z.of[z.axis];
      const double l=double(z.from[z.lo()]+q[z.lo()]-z.of[z.lo()]/2),h=double(z.from[z.hi()]+q[z.hi()]-z.of[z.hi()]/2);
      const double t=-2*pi*double(k)*z.sign/double(z.of[z.axis]);
      dy[size_t(i)]=(dy[size_t(i)]+C(0.,t*(rate[0]*l+rate[1]*h+rate[2]))*dx[size_t(i)])*std::polar(1.,t*(n[0]*l+n[1]*h+n[2]));
    }
    const auto got=dft(dy,g,a,false);
    Numbers plus=n,minus=n;for(int j=0;j<3;++j){plus[j]+=eps*rate[j];minus[j]-=eps*rate[j];}
    Volume xp=x,xm=x;if(!missing)for(size_t i=0;i<x.size();++i){xp[i]+=eps*y[i];xm[i]-=eps*y[i];}
    xp=moved(xp,g,a,plus);xm=moved(xm,g,a,minus);
    for(size_t i=0;i<x.size();++i)check(std::abs(got[i]/double(p.length)-(xp[i]-xm[i])/(2*eps))<1e-7,"dual-ramp directional derivative reference");
    ++derivatives;
  }
  f.clear();append(f,g,{a,0,4,true});const auto gp=plan_for(f);
  check(gp.good,"GATHERS derivative plan");
  const auto phase=gp.parts[0].passes[0].matrices[0].phase;
  const auto A=dft(x,g,a,true),B=dft(y,g,a,true),moved_y=moved(y,g,a,n);
  Numbers gathered{};
  for(int64_t i=0;i<entries(g);++i) {
    const auto q=coordinate(i,g);
    const auto k=q[phase.axis]<(phase.of[a]+1)/2?q[a]:q[a]-phase.of[a];
    const double v=2*pi*double(k)*std::imag(std::conj(B[size_t(i)])*A[size_t(i)])/
        double(phase.of[a]*phase.of[a]);
    gathered[0]+=v*double(q[phase.lo()]+phase.from[phase.lo()]-phase.of[phase.lo()]/2);
    gathered[1]+=v*double(q[phase.hi()]+phase.from[phase.hi()]-phase.of[phase.hi()]/2);gathered[2]+=v;
  }
  for(int j=0;j<3;++j) {
    Numbers plus=n,minus=n;plus[j]+=eps;minus[j]-=eps;
    const auto xp=moved(x,g,a,plus),xm=moved(x,g,a,minus);
    double expected=0.;for(size_t i=0;i<x.size();++i)expected+=std::real(std::conj(moved_y[i])*(xp[i]-xm[i]))/(2*eps);
    check(std::abs(gathered[j]-expected)<2e-6,"gathered real-inner-product derivative reference");
    ++derivatives;
  }
}
int main() {
  const Triple grids[]={{2,4,8},{4,6,8},{6,2,4},{1,4,6},{4,1,2},{6,4,1}};
  for(const auto& g:grids)for(int a=0;a<3;++a) {
    if(g[a]==1)continue;
    int b=(a+1)%3;if(g[b]==1)b=(b+1)%3;
    derivatives_of(g,a);
    for(bool gathers:{false,true}) {
      guards(g,a,gathers);
      for(bool phases:{false,true}) {
        const Leg l{a,0,1,gathers},m{b,2,5,gathers},q{a,4,3,gathers};
        positive(g,{l},0,false,phases);positive(g,{l,m,q},0,false,phases);
        positive(g,{l,q},0,false,phases); // cancellation must preserve the paired middle
        for(int K:{1,3,5})positive(g,{l,m},K,gathers,phases);
      }
    }
  }
  std::cout << "accepted="<<positives<<" refused="<<negatives<<" paired-descriptors="<<descriptors
            <<" logical-address-checks="<<address_cases<<" mathematical-derivatives="<<derivatives<<"\n";
}
