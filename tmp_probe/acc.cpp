#include <Accelerate/Accelerate.h>
#include <complex>
#include <vector>
#include <chrono>
#include <cstdio>
#include <algorithm>
using C=std::complex<float>;
template<class F> double best(F f,int n=40){double b=1e9;for(int i=0;i<n;i++){auto t=std::chrono::steady_clock::now();f();b=std::min(b,std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count());}return b;}
int main(){
 for(int n:{240,256,320,512}){
  std::vector<C> x(n*n),w(n*n); for(int i=0;i<n*n;i++)x[i]=C(i%7-3,i%5-2);
  auto keep=x; auto s=vDSP_DFT_Interleaved_CreateSetup(nullptr,n,vDSP_DFT_FORWARD,vDSP_DFT_Interleaved_ComplextoComplex);
  auto P=[&](C*p){return (DSPComplex*)p;};
  double oop=best([&]{for(int r=0;r<n;r++)vDSP_DFT_Interleaved_Execute(s,P(&x[r*n]),P(&w[r*n]));});
  auto ref=w; double ip=best([&]{x=keep;for(int r=0;r<n;r++)vDSP_DFT_Interleaved_Execute(s,P(&x[r*n]),P(&x[r*n]));})-best([&]{x=keep;});
  double err=0;for(int i=0;i<n*n;i++)err=std::max<double>(err,std::abs(ref[i]-x[i]));
  double ncopy=best([&]{std::copy(w.begin(),w.end(),x.begin());});
  double tr8=best([&]{for(int c=0;c<n;c+=8)for(int r=0;r<n;r++)for(int k=0;k<8;k++)w[(c+k)*n+r]=x[r*n+c+k];});
  double tr16=best([&]{for(int c=0;c<n;c+=16)for(int r=0;r<n;r++)for(int k=0;k<16;k++)w[(c+k)*n+r]=x[r*n+c+k];});
  double mt=best([&]{vDSP_mtrans((float*)x.data(),2,(float*)w.data(),2,n,n);vDSP_mtrans((float*)x.data()+1,2,(float*)w.data()+1,2,n,n);});
  std::vector<double> d(n*n);double mtd=best([&]{vDSP_mtransD((double*)x.data(),1,d.data(),1,n,n);});
  printf("n %d us per n*n: rows out of place %.1f in place %.1f (err %.1e) copy %.1f gather8 %.1f gather16 %.1f mtrans %.1f mtransD %.1f\n",n,oop,ip,err,ncopy,tr8,tr16,mt,mtd);
  if((n&(n-1))==0){int l=__builtin_ctz(n);auto f=vDSP_create_fftsetup(l,kFFTRadix2);std::vector<float> re(n*n),im(n*n),t(65536);DSPSplitComplex z{re.data(),im.data()},b{t.data(),t.data()+16384};
   double split=best([&]{vDSP_ctoz(P(x.data()),2,&z,1,n*n);}); double join=best([&]{vDSP_ztoc(&z,1,P(w.data()),2,n*n);});
   double r=best([&]{vDSP_ctoz(P(keep.data()),2,&z,1,n*n);vDSP_fftm_zip(f,&z,1,n,l,n,1);})-split;
   double c=best([&]{vDSP_ctoz(P(keep.data()),2,&z,1,n*n);vDSP_fftm_zip(f,&z,n,1,l,n,1);})-split;
   double d2=best([&]{vDSP_ctoz(P(keep.data()),2,&z,1,n*n);vDSP_fft2d_zip(f,&z,1,0,l,l,1);})-split;
   double d2t=best([&]{vDSP_ctoz(P(keep.data()),2,&z,1,n*n);vDSP_fft2d_zipt(f,&z,1,0,&b,l,l,1);})-split;
   printf("   split %.1f join %.1f fftm rows %.1f fftm cols %.1f fft2d %.1f fft2d_t %.1f\n",split,join,r,c,d2,d2t);}
 }}
