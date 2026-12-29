// Host-only correspondence for compose::planes on real Factor-generated plans.
// This models descriptors, not CUDA kernels, launch/occupancy, or rounding.
// c++ -std=c++17 -O2 -Wall -Wextra -Werror -I runtime verification/diagnostics/check_compose_planes.cpp -o /tmp/check_planes
// /tmp/check_planes [seed] [random cases]
#include "common/compose.h"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <iostream>
#include <random>
#include <vector>
using namespace mrlang::compose;

struct G {
  int64_t re = 0, im = 0;
  G operator+(G b) const { return {re+b.re, im+b.im}; }
  G operator*(G b) const { return {re*b.re-im*b.im, re*b.im+im*b.re}; }
  G conj() const { return {re,-im}; }
  bool operator==(G b) const { return re==b.re && im==b.im; }
};
using Plane = std::array<G,16>;
struct Stats { size_t cases=0, parts=0, batches=0, bases=0, equal=0, addresses=0, negative=0; };
static void require(bool ok, const char* why) {
  if (!ok) { std::cerr << "FAIL: " << why << '\n'; std::exit(1); }
}
static G root(int k) {
  static const G z[]={{1,0},{0,-1},{-1,0},{0,1}};
  return z[(k%4+4)%4];
}
static G coefficient(const char* data, int64_t bytes, unsigned number) {
  require(number==COMPLEX || number==COMPLEX+1,"complex coefficient encoding");
  float v[2];
  std::memcpy(v,data+bytes,sizeof v);
  G z{int64_t(v[0]),int64_t(v[1])};
  return number==COMPLEX ? z:z.conj();
}
static Plane multiply(Plane v,const std::vector<Weight>& ws) {
  for(const Weight& w:ws) for(int y=0;y<4;++y) for(int x=0;x<4;++x)
    v[4*y+x]=v[4*y+x]*coefficient(w.data,8*(y*w.s[1]+x*w.s[2]),w.number);
  return v;
}
// Deliberately use unnormalized DFTs, with shared factor 1/16 at output.
// Both paths assume no centering and length 4, so all arithmetic is exact.
static Plane fft_axis(const Plane& v,int axis,bool fwd) {
  Plane out{};
  for(int y=0;y<4;++y) for(int x=0;x<4;++x) for(int j=0;j<4;++j) {
    const int k=axis==1?y:x;
    out[4*y+x]=out[4*y+x]+v[axis==1?4*j+x:4*y+j]*root((fwd?1:-1)*k*j);
  }
  return out;
}
static Plane fft2(const Plane& v,bool fwd) {
  Plane out{};
  for(int y=0;y<4;++y) for(int x=0;x<4;++x)
    for(int j=0;j<4;++j) for(int k=0;k<4;++k)
      out[4*y+x]=out[4*y+x]+v[4*j+k]*root((fwd?1:-1)*(y*j+x*k));
  return out;
}
struct Fixture {
  int coils,items;
  std::array<bool,3> coil_shared, item_shared;
  std::array<std::vector<float>,3> data;
  std::array<Factor,5> factors{};
  Fixture(int c,int i,std::array<bool,3> cs,std::array<bool,3> is,std::mt19937& rng):
    coils(c),items(i),coil_shared(cs),item_shared(is) {
    for(size_t a=0;a<3;++a) {
      const int count=(cs[a]?1:c)*(is[a]?1:i)*16;
      data[a].resize(2*(count+16)); // padding for valid-address perturbations
      for(float& v:data[a]) v=float(int(rng()%5)-2);
    }
    auto weight=[&](int a,bool expands) {
      Factor f{};f.kind=Factor::WEIGHTS;f.type=COMPLEX;
      f.in_rank=f.out_rank=4;
      f.in[0]=expands?1:c; f.out[0]=c;
      f.in[1]=f.out[1]=i; f.in[2]=f.out[2]=f.in[3]=f.out[3]=4;
      f.strides[0]=cs[a]?0:(is[a]?1:i)*16;
      f.strides[1]=is[a]?0:16;f.strides[2]=4;f.strides[3]=1;
      f.data=reinterpret_cast<const char*>(data[a].data());return f;
    };
    factors[0]=weight(0,true);
    Factor f=weight(1,false);f.kind=Factor::TRANSFORM;f.axes[2]=f.axes[3]=1;
    factors[1]=f;factors[2]=weight(1,false);f.adjoint=1;factors[3]=f;
    factors[4]=weight(2,true);factors[4].adjoint=1;
  }
  Plan planned() const { return plan(factors.data(),int64_t(factors.size()),Limits{}); }
  G raw(int a,int c,int i,int p) const {
    size_t off=size_t(((coil_shared[a]?0:c)*(item_shared[a]?1:items)+(item_shared[a]?0:i))*16+p);
    return {int64_t(data[a][2*off]),int64_t(data[a][2*off+1])};
  }
  Plane reference(int i,const Plane& input) const {
    Plane sum{};
    for(int c=0;c<coils;++c) {
      Plane v=input;
      for(int p=0;p<16;++p)v[p]=v[p]*raw(0,c,i,p);
      v=fft2(v,true);
      for(int p=0;p<16;++p)v[p]=v[p]*raw(1,c,i,p);
      v=fft2(v,false);
      for(int p=0;p<16;++p)sum[p]=sum[p]+v[p]*raw(2,c,i,p).conj();
    }
    return sum;
  }
};
static void shape(const Pass& p,int k) {
  require(p.kind==(k==1?Pass::INNER:Pass::LINE) && p.axis==(k==1?2:1),"LINE/INNER/LINE axes");
  require(p.forward==(k!=2) && !p.centred && p.length==4 && p.in==Triple{1,4,4} && p.out==p.in,"full grids and transform directions");
  require(p.count==1 && p.matrices.empty() && p.scale[0]==(k==1?.25f:.5f) && p.scale[1]==0,"unitary scale and coefficient count");
  for(auto w:{&p.load.weights,&p.middle,&p.store.weights})
    require(w->size()<=1,"fixture has at most one weight per slot");
}
static Plane evaluate(const Part& part,Plane v) {
  for(int k=0;k<3;++k) {
    const Pass& p=part.passes[k];shape(p,k);
    v=multiply(v,p.load.weights);
    v=fft_axis(v,p.axis,p.forward);
    if(k==1) { v=multiply(v,p.middle);v=fft_axis(v,p.axis,false); }
    else require(p.middle.empty(),"outer LINE middle absent");
    v=multiply(v,p.store.weights);
  }
  return v;
}
// Independently reconstruct the addresses and image indices that a batch reads
// from only its first two item/coil steps. Compare every real descriptor field
// used by this model; this does not call detail::places_of or detail::even.
static Part reconstruct(const Part& a,const Part& b,const Part& c,const Part& actual,
                        int64_t item,int64_t coil,Stats& stats) {
  Part result=a;
  const auto affine=[&](int64_t x,int64_t y,int64_t z,int64_t actual) {
    const int64_t v=x+item*(y-x)+coil*(z-x);++stats.addresses;
    require(v==actual,"affine address/index mismatch");return v;
  };
  const auto weights=[&](std::vector<Weight>& x,const std::vector<Weight>& y,
                         const std::vector<Weight>& z,const std::vector<Weight>& actual) {
    require(x.size()==actual.size() && y.size()==x.size() && z.size()==x.size(),"weight counts");
    for(size_t j=0;j<x.size();++j) {
      require(x[j].s==actual[j].s && x[j].number==actual[j].number && x[j].step==actual[j].step,"weight structural fields");
      const auto addr=[](const Weight& w){return int64_t(reinterpret_cast<intptr_t>(w.data));};
      x[j].data=reinterpret_cast<const char*>(intptr_t(affine(addr(x[j]),addr(y[j]),addr(z[j]),addr(actual[j]))));
    }
  };
  for(size_t k=0;k<3;++k) {
    Pass& d=result.passes[k];const Pass& e=b.passes[k],&f=c.passes[k],&g=actual.passes[k];
    shape(d,int(k));shape(g,int(k));
    d.load.image=affine(d.load.image,e.load.image,f.load.image,g.load.image);
    d.store.image=affine(d.store.image,e.store.image,f.store.image,g.store.image);
    require(d.load.array==g.load.array && d.store.array==g.store.array && d.more==g.more,"array identities");
    weights(d.load.weights,e.load.weights,f.load.weights,g.load.weights);
    weights(d.middle,e.middle,f.middle,g.middle);
    weights(d.store.weights,e.store.weights,f.store.weights,g.store.weights);
  }
  require(actual.passes.back().store.adds==(coil>0),"first-coil overwrite, later coil add");
  result.passes.back().store.adds=coil>0;
  return result;
}
static std::vector<Part> checked_batches(const Plan& p,const std::vector<Planes>& batches,Stats& s) {
  require(!batches.empty(),"valid geometry must be batched");
  std::vector<Part> rebuilt(p.parts.size());std::vector<int> seen(p.parts.size());
  for(const Planes& b:batches) {
    require(b.items>0 && b.coils>0,"positive batch extents");
    auto index=[&](int64_t c,int64_t i) {
      const int64_t j=b.first+c*b.coil+i*b.item;
      require(j>=0 && j<int64_t(p.parts.size()),"batch index within part table");return size_t(j);
    };
    const Part& first=p.parts[index(0,0)],&next_item=p.parts[index(0,b.items>1)],&next_coil=p.parts[index(b.coils>1,0)];
    for(int64_t i=0;i<b.items;++i)for(int64_t c=0;c<b.coils;++c) {
      const size_t j=index(c,i);require(++seen[j]==1,"partition overlap");
      const Part& q=p.parts[j];
      require(q.passes.front().load.image==p.parts[index(0,i)].passes.front().load.image &&
              q.passes.back().store.image==p.parts[index(0,i)].passes.back().store.image,"coils share source/destination image");
      rebuilt[j]=reconstruct(first,next_item,next_coil,q,i,c,s);
    }
  }
  for(int n:seen) require(n==1,"exact partition coverage");
  s.batches+=batches.size();return rebuilt;
}
static void valid(Fixture& f,bool item_major,Stats& s) {
  Plan p=f.planned();require(p.good && p.parts.size()==size_t(f.items*f.coils) && p.inputs==f.items && p.outputs==f.items,"valid planned Factor chain");
  // The actual planner here produces coil-major. Item-major is a test-only
  // permutation of independent parts, preserving each image's coil order.
  for(int c=0;c<f.coils;++c)for(int i=0;i<f.items;++i) {
    const Part& q=p.parts[c*f.items+i];
    require(q.passes.size()==3 && q.passes.front().load.image==i && q.passes.back().store.image==i,"actual planner part order");
  }
  if(item_major) {
    std::vector<Part> ordered;
    for(int i=0;i<f.items;++i)for(int c=0;c<f.coils;++c)ordered.push_back(p.parts[c*f.items+i]);
    p.parts=std::move(ordered);
  }
  const auto batches=planes(p);require(batches.size()==1 && batches[0].items==f.items && batches[0].coils==f.coils,"affine plans use one batch");
  auto rebuilt=checked_batches(p,batches,s);
  // One image's complete real/imag basis, repeated for each image. The
  // numerator from reconstructed descriptors must equal direct 2D DFT action
  // from the original Factor data (common denominator 16).
  for(int i=0;i<f.items;++i)for(int j=0;j<32;++j) {
    Plane x{};x[j/2]=j%2?G{0,1}:G{1,0};Plane actual{};
    for(int c=0;c<f.coils;++c) {
      const Part& q=rebuilt[item_major?i*f.coils+c:c*f.items+i];
      Plane v=evaluate(q,x);
      for(int k=0;k<16;++k)actual[k]=actual[k]+v[k];
    }
    const Plane expected=f.reference(i,x);
    for(int k=0;k<16;++k)require(actual[k]==expected[k],"exact reconstructed operator vs original Factors");
    ++s.bases;s.equal+=32;
  }
  ++s.cases;s.parts+=p.parts.size();
}
static void negatives(std::mt19937& rng,Stats& s) {
  Fixture f(3,5,{false,false,false},{false,false,false},rng);const Plan base=f.planned();
  require(planes(base).size()==1,"negative fixture baseline");
  // Each coil-specific edit defeats all possible item partitions.
  auto reject=[&](Plan p,const char* why) { require(planes(p).empty(),why);++s.negative; };
  Plan p=base;for(int c=1;c<3;++c)p.parts[c*5].passes[0].load.image=c;reject(p,"reject different coil source image");
  p=base;p.parts[5].passes[2].store.adds=false;reject(p,"reject later-coil overwrite");
  p=base;p.parts[0].passes[2].store.adds=true;reject(p,"reject first-coil add");
  p=base;p.parts[10].passes[1].middle[0].data+=8;reject(p,"reject nonaffine coil address");
  p=base;p.parts[5].passes[0].load.weights[0].s[1]=0;reject(p,"reject differing weight stride");
  p=base;p.parts[5].passes[1].length=2;reject(p,"reject differing inner pass length");
  p=base;for(Part& q:p.parts)q.passes[0].store.weights.push_back(q.passes[0].load.weights[0]);reject(p,"reject weights varying along rows between transforms");
  p=base;p.parts[5].passes[2].store.image=1;reject(p,"reject differing coil destination");
  p=base;p.parts[0].passes[1].count=2;reject(p,"reject multi-coefficient root pass");
  p=base;p.parts[0].passes[0].to=1;reject(p,"reject partial k-space transition");
  // Piecewise affinity along items is legal. The first 3 and last 3
  // images have different base offsets, but each batch remains affine.
  Fixture split(3,6,{false,false,false},{false,false,false},rng);p=split.planned();
  for(int c=0;c<3;++c)for(int i=3;i<6;++i)p.parts[c*6+i].passes[1].middle[0].data+=8;
  const auto batches=planes(p);require(batches.size()==2 && batches[0].items==3 && batches[1].items==3,"piecewise affine split");
  checked_batches(p,batches,s);
}
int main(int argc,char** argv) {
  const unsigned seed=argc>1?unsigned(std::stoul(argv[1])):173;
  const int count=argc>2?std::stoi(argv[2]):64;
  std::mt19937 rng(seed);Stats s;negatives(rng,s);
  for(int n=0;n<count;++n) {
    const int coils=1+int(rng()%5),items=1+int(rng()%7);
    std::array<bool,3> cs{},is{};
    for(int j=0;j<3;++j) {cs[j]=rng()%2;is[j]=rng()%2;}
    Fixture f(coils,items,cs,is,rng);
    valid(f,false,s);valid(f,true,s);
  }
  std::cout<<"seed="<<seed<<" cases="<<s.cases<<" parts="<<s.parts<<" batches="<<s.batches<<" exact_bases="<<s.bases<<" quadrature_checks="<<s.equal<<" affine_checks="<<s.addresses<<" rejected="<<s.negative<<'\n';
}
