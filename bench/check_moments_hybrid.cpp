// Standalone state-representation controls for #230; not native ABI or GPU tests.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include <array>

// Keep only the output means in double; round each normalized pair to Pair.
template <class Pair> struct State {
  int n = 0;
  std::array<double, 2> mean{};
  std::array<Pair, 3> pair{};
  void merge(const State &b) {
    if (!b.n) return;
    if (!n) { *this = b; return; }
    const double wa = double(n) / (n+b.n), wb = double(b.n)/(n+b.n);
    const double dx = b.mean[0]-mean[0], dy = b.mean[1]-mean[1];
    const double d[] = {dx*dx,dx*dy,dy*dy};
    for (int k=0;k<3;++k)
      pair[k] = Pair(wa*pair[k]+wb*b.pair[k]+wa*wb*d[k]);
    mean[0] += wb*dx; mean[1] += wb*dy; n += b.n;
  }
  void add(float x,float y) { State b; b.n=1; b.mean={x,y}; merge(b); }
  float covariance(int k) const { return float(double(pair[k])*n/(n-1)); }
};
using Row=std::array<float,2>;
template<class Pair> float centered(const std::vector<Row>& v,int k,size_t cut) {
  State<Pair> a,b;
  for(size_t i=0;i<cut;++i) a.add(v[i][0],v[i][1]);
  for(size_t i=cut;i<v.size();++i) b.add(v[i][0],v[i][1]);
  a.merge(b); return a.covariance(k);
}
long double oracle(const std::vector<Row>& v,int i,int j) {
  long double a=0,b=0,s=0;
  for(auto r:v) {a+=r[i];b+=r[j];}
  a/=v.size(); b/=v.size();
  for(auto r:v) s+=(r[i]-a)*(r[j]-b);
  return s/(v.size()-1);
}
template<class Pair> float products(const std::vector<Row>& v) {
  Pair p=0; int n=0;
  for(auto r:v) {++n; p=Pair((double(n-1)*p+double(r[0])*r[1])/n);}
  return float(p);
}
int main() {
  int checks=0;
  // Population variance is 2^-150, unbiased sample variance is 2^-149.
  const float d=std::ldexp(1.0f,-74), tiny=std::numeric_limits<float>::denorm_min();
  const std::vector<Row> small{{0,0},{d,-d}};
  for(size_t cut=1;cut<=small.size();++cut) {
    for(int k=0;k<3;++k) {
      const float ref=float(oracle(small,k==2,k!=0));
      const float h=centered<float>(small,k,cut), w=centered<double>(small,k,cut);
      assert(std::abs(ref)==tiny && h==0 && w==ref);
      std::printf("subnormal pair=%d cut=%zu hybrid=%a wide=%a ref=%a\n",k,cut,h,w,ref);
      ++checks;
    }
  }
  // A small but normal cross moment disappears during a rounded running mean.
  const std::vector<Row> cross{{1,1},{1,std::ldexp(1.0f,-25)},{1,-1}};
  const float ref=std::ldexp(1.0f,-25)/3;
  const float h=products<float>(cross), w=products<double>(cross);
  assert(h==0 && w==ref);
  std::printf("probe cross hybrid=%a wide=%a ref=%a\n",h,w,ref); ++checks;
  // Ordinary signed cross covariance and diagonal controls at every partition.
  const std::vector<Row> ordinary{{1,2},{2,-1},{4,3},{-1,4},{0,0}};
  for(size_t cut=1;cut<=ordinary.size();++cut) for(int k=0;k<3;++k) {
    const float ref=float(oracle(ordinary,k==2,k!=0));
    assert(std::abs(centered<float>(ordinary,k,cut)-ref)<1e-6f);
    assert(std::abs(centered<double>(ordinary,k,cut)-ref)<1e-6f);
    ++checks;
  }
  std::printf("%d controls passed\n",checks);
}
