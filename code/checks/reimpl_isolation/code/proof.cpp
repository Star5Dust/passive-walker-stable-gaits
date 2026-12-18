#include <cstdio>
#include <cmath>
#include <algorithm>
#include <vector>
#include <chrono>
#include <cstdlib>
using namespace std;
void fail(const char*s){fprintf(stderr,"FAIL %s\n",s);exit(1);}
struct I{
 double l,h;
 I(double x=0):l(x),h(x){}
 I(double a,double b):l(a),h(b){}
 double m()const{return (l+h)*.5;}
 double w()const{return h-l;}
 double mag()const{return max(abs(l),abs(h));}
};
I pad(double a,double b){double e=4e-16*max(abs(a),abs(b))+1e-300;return {a-e,b+e};}
I operator+(I a,I b){return pad(a.l+b.l,a.h+b.h);}
I operator-(I a){return {-a.h,-a.l};}
I operator-(I a,I b){return a+-b;}
I operator*(I a,I b){
 double x=a.l*b.l,y=a.l*b.h,z=a.h*b.l,t=a.h*b.h;
 return pad(min(min(x,y),min(z,t)),max(max(x,y),max(z,t)));
}
I inv(I a){if(!(a.l>0||a.h<0))fail("zero");return pad(1/a.h,1/a.l);}
I operator*(I a,double b){return a*I(b);}
I operator/(I a,I b){return a*inv(b);}
I sqrroot(I a){if(!(a.l>0))fail("sqrt");return pad(sqrt(a.l),sqrt(a.h));}
I meet(I a,I b){I c(max(a.l,b.l),min(a.h,b.h));if(!(c.l<=c.h))fail("empty");return c;}
I hull(I a,I b){return {min(a.l,b.l),max(a.h,b.h)};}
I sym(double w){return {-w,w};}
I dec(double d){return pad(d,d);}
// v = range, d = partials in x,r,k, c = range at center
struct J{
 I v,d[3],c;
 J(double a=0):v(a),c(a){}
 J(I a):v(a),c(a){}
};
J operator+(J a,J b){a.v=a.v+b.v;a.c=a.c+b.c;for(int i=0;i<3;i++)a.d[i]=a.d[i]+b.d[i];return a;}
J operator-(J a){a.v=-a.v;a.c=-a.c;for(auto &u:a.d)u=-u;return a;}
J operator-(J a,J b){return a+-b;}
J operator*(J a,J b){for(int i=0;i<3;i++)a.d[i]=a.d[i]*b.v+a.v*b.d[i];a.v=a.v*b.v;a.c=a.c*b.c;return a;}
J operator*(J a,I b){a.v=a.v*b;a.c=a.c*b;for(auto &u:a.d)u=u*b;return a;}
J operator*(J a,double b){return a*I(b);}
J inv(J a){a.v=inv(a.v);a.c=inv(a.c);for(auto &u:a.d)u=-u*a.v*a.v;return a;}
J rootJ(J a){a.v=sqrroot(a.v);a.c=sqrroot(a.c);for(auto &u:a.d)u=u/(I(2)*a.v);return a;}
struct Box{
 I b[3];
 J var(int i){J a(b[i]);a.c=b[i].m();a.d[i]=1;return a;}
 I dev(int i){return b[i]-b[i].m();}
 J fix(J a){I t=a.c;for(int i=0;i<3;i++)t=t+a.d[i]*dev(i);a.v=meet(t,a.v);return a;}
};
J series(J t,int n){ // sum (-t)^j/(2j+n)!
 if(t.v.mag()>4)throw 1;
 double f=1;for(int i=2;i<=20+n;i++)f*=i;
 // Enlarge the degree-10 coefficient for BOTH value and derivative
 // (tail weights 1 and j/10 respectively). Hold coefficient constant.
 J a(pad(1/f,1/f)+sym(2e-15));
 for(int j=9;j>=0;j--){int k=2*j+n; f=1;for(int i=2;i<=k;i++)f*=i;
 a=J(pad(1/f,1/f))-t*a;}
 return a;
}
constexpr int N=11;
// l=y+v, m=y-v, q=p-y/2, u=q'
struct Y{J l,m,q,u;};
Y operator+(Y a,Y b){return {a.l+b.l,a.m+b.m,a.q+b.q,a.u+b.u};}
Y operator*(Y a,I t){return {a.l*t,a.m*t,a.q*t,a.u*t};}
Y fix(Box &b,Y a){return {b.fix(a.l),b.fix(a.m),b.fix(a.q),b.fix(a.u)};}
J y(Y a){return (a.l+a.m)*.5;}
J v(Y a){return (a.l-a.m)*.5;}
J H(Y a,J d){return a.q-y(a)*1.5-d*2;}
J V(Y a){return a.u-v(a)*1.5;}
J conv(J*a,J*b,int n){J t;for(int j=0;j<=n;j++)t=t+a[j]*b[n-j];return t;}
void coeff(Y a,J z,Y *w,int n,Y*rem=nullptr){
 J F[N],C[N],D[N],B[N],A[N],S[N],vel[N],pvel[N];
 J b=y(a),p=a.q+b*.5,t=z*b*b,r=z*p*p;
 F[0]=-b*t*series(t,3);C[0]=t*series(t,2);
 D[0]=p*r*series(r,3);B[0]=r*series(r,2);
 w[0]=a;if(rem)rem[0]=Y{};
 for(int i=0;i<n;i++){
  Y e=w[i];J Y0=y(e);vel[i]=v(e);pvel[i]=e.u+vel[i]*.5;
  if(i){
   I h=inv(I(i));
   F[i]=-conv(C,vel,i-1)*h; D[i]=conv(B,pvel,i-1)*h;
   C[i]=B[i]=0;
   for(int j=0;j<i;j++){
    C[i]=C[i]+(y(w[j])+F[j])*vel[i-1-j];B[i]=B[i]+S[j]*pvel[i-1-j];}
   C[i]=C[i]*z*h;B[i]=B[i]*z*h;
  }
  S[i]=e.q+Y0*.5-D[i];A[i]=C[i]+z*conv(vel,vel,i);
  J G=F[i]*.5+D[i]+conv(A,S,i);
  if(rem){auto h=rem[i];rem[i+1]=Y{h.l+F[i],-h.m-F[i],h.u,G-h.q}*inv(I(i+1));}
  w[i+1]=Y{e.l+F[i],-e.m-F[i],e.u,G-e.q}*inv(I(i+1));
 }
}
bool inside(I a,I b){return a.l>=b.l&&a.h<=b.h;}
bool enclose(J &a,J b){
 bool ok=true;
 auto ext=[&](I &x,I t){if(!inside(t,x)){ok=false;x=hull(t,x);x=x+sym(.35*x.w()+1e-12);}};
 ext(a.v,b.v);ext(a.c,b.c);for(int i=0;i<3;i++)ext(a.d[i],b.d[i]);return ok;
}
Y eval(Y*w,I t){Y a=w[N];for(int i=N-1;i>=0;i--)a=w[i]+a*t;return a;}
constexpr double dt=.25;
Y step(Y a,J z,Y*w){
 Y e=a,r[N+1];
 for(int i=0;;i++){
  if(i>10)throw 2;
  coeff(e,z,r,1);Y f=a+r[1]*I(0,dt);
  if(enclose(e.l,f.l)&enclose(e.m,f.m)&enclose(e.q,f.q)&enclose(e.u,f.u))break;
 }
 coeff(e,z,r,N);Y rem[N+1];coeff(a,z,w,N-1,rem);w[N]=rem[N]=r[N];
 I c=0,s=0,m=0,h=1;
 for(int i=0;i<N;i++){m=m+(i%2?-h:h);if(i%2)s=s+(i%4==1?h:-h);else c=c+(i%4==0?h:-h);h=h*I(dt)/I(i+1);}
 Y ans=eval(rem,dt);ans.l=eval(w,dt).l;ans.m=ans.m+a.m*m;ans.q=ans.q+a.q*c+a.u*s;ans.u=ans.u+a.u*c-a.q*s;return ans;
}
struct Map{J X,R;double margin=100;};
long calls=0;
Map compute(Box b){
 calls++;
 J x=b.var(0),r=b.var(1),k=b.var(2),z=k*x*x,d=k*dec(.018)*inv(x),a=1-d;
 J t=z*a*a,vel=-rootJ(r*2+a*a*series(t,2)*2);
 J l=(a*a*t*series(t,4)*2-r*2)*inv(a-vel);
 Y e=fix(b,{l,a-vel,2-a*.5,(z*series(z*4,2)*4-.5)*vel});
 Map out;
 int state=0;I T;Y W[N+1];bool first=true;
 for(int j=0;j<20;j++){
  Y next=step(e,z,W);
  int M=j<10?2:8;for(int m=0;m<M;m++){
   double lo=m*dt/M,hi=lo+dt/M;
   Y f=eval(W,I(lo,hi));J h=b.fix(H(f,d)),u=b.fix(V(f));
   double mg;

   // Certify consecutive signs V+, H+, V-, H-, V+.
   if(state==0&&u.v.l>0)mg=u.v.l;
   else if(state<=1&&h.v.l>0){state=1;mg=h.v.l;}
   else if(state<=2&&u.v.h<0){state=2;mg=-u.v.h;}
   else if(state>=2&&state<=3&&h.v.h<0){state=3;mg=-h.v.h;}
   else if(state>=3&&u.v.l>0){
    state=4;mg=u.v.l;
    I seg(lo,hi);
    for(int it=0;it<4;it++){
     J mid=b.fix(H(eval(W,seg.m()),d));
     I q=I(seg.m())-mid.v/u.v;
     if(q.h<seg.l||q.l>seg.h){seg=I(1,0);break;}
     seg=meet(seg,q);
    }
    if(seg.h>=seg.l){
     Y f1=eval(W,seg);J h1=b.fix(H(f1,d)),u1=b.fix(V(f1)),a1=b.fix(y(f1)),v1=b.fix(v(f1));
     J L=-a1-d;
     for(int i=0;i<3;i++)L.d[i]=L.d[i]+v1.v*h1.d[i]/u1.v;
     if(first){out.X=L;first=false;}else{
      out.X.v=hull(out.X.v,L.v);for(int i=0;i<3;i++)out.X.d[i]=hull(out.X.d[i],L.d[i]);}
     I sc=seg;
     for(int it=0;it<6;it++){
      I q=I(sc.m())-H(eval(W,sc.m()),d).c/u.c;
      if(q.h<sc.l||q.l>sc.h){sc=I(1,0);break;}
      sc=meet(sc,q);
     }
     if(sc.h>=sc.l){
      I val=(-y(eval(W,sc))-d).c;
      if(T.h==0)out.X.c=val;else out.X.c=hull(out.X.c,val);T=1;
     }
    }
    if(b.fix(H(eval(W,hi),d)).v.l>0){
     if(first||T.h==0)throw 3;
     J L=b.fix(out.X);
     if(L.v.l<=0)throw 4;
     J zz=z*L*L;
     J loss=zz*series(zz*16,2)*8*(r+(L+d)*(L+d)*series(z*(L+d)*(L+d),2));
     J gain=d*L*series(zz,1)*series(k*k*k*dec(.018)*dec(.018),1)*2;
     out.R=b.fix((r+gain-loss)*inv(L*L));out.X=b.fix(x*L);
     out.margin=min(out.margin,mg);return out;
    }
   }else throw 5;
   out.margin=min(out.margin,mg);
  }
  e=fix(b,next);
 }
 throw 6;
}
I K(.366880805432735,1.342529026217840),K0(.366880805432735,.366880805432738);
Box domain{{dec(.19)+I(0,dec(.13).h),hull(dec(.016),dec(.109)),K}};
double least=100;
int leaves=0;
void A(Box b,int depth){
 try{
 auto o=compute(b);least=min(least,o.margin);leaves++;return;
 }catch(int i){if(depth>32)fail("A");}
 int j=0;double best=0;
 double scale[]={.022,.008,.18};
 for(int i=0;i<3;i++)if(b.b[i].w()/scale[i]>best){best=b.b[i].w()/scale[i];j=i;}
 Box a=b;a.b[j].h=b.b[j].l=b.b[j].m();A(a,depth+1);A(b,depth+1);
}
auto start=chrono::steady_clock::now();
double sec(){return chrono::duration<double>(chrono::steady_clock::now()-start).count();}
struct Cell{int x,r;};
struct Grid{
 int n;I k;vector<double>x,r;
 Grid(int n,I k):n(n),k(k){
 for(int i=0;i<=n;i++){x.push_back(i==n?domain.b[0].h:domain.b[0].l+i*.13/n);
 r.push_back(i==n?domain.b[1].h:domain.b[1].l+i*.093/n);}
 }
 Box box(Cell c){return {{I(x[c.x],x[c.x+1]),I(r[c.r],r[c.r+1]),k}};}
};
struct Node{vector<int>to,from;int group=-1;bool seen=false;};
void dfs(vector<Node>&a,int i,vector<int>&order){
 if(a[i].seen)return;a[i].seen=true;
 for(int j:a[i].to)dfs(a,j,order);
 order.push_back(i);
}
void color(vector<Node>&a,int i,int g,vector<int>&members){
 if(a[i].group>=0)return;a[i].group=g;members.push_back(i);
 for(int j:a[i].from)color(a,j,g,members);
}
int lower(vector<double>&a,double x){return max(0,int(lower_bound(a.begin(),a.end(),x)-a.begin())-1);}
int upper(vector<double>&a,double x){return min(int(a.size())-2,int(upper_bound(a.begin(),a.end(),x)-a.begin())-1);}
double dist;
vector<Cell> prune(Grid&g,vector<Cell>&c,bool cycles){
 int n=g.n,N=int(c.size());vector<int> id(n*n,-1);
 vector<Node>a(N);
 for(int i=0;i<N;i++)id[c[i].x*n+c[i].r]=i;
 int errors=0;
 for(int i=0;i<N;i++){
  Box b=g.box(c[i]);I X,R;
  try{auto o=compute(b);X=o.X.v;R=o.R.v;}
  catch(int){errors++;X=domain.b[0];R=domain.b[1];}
  int u=upper(g.x,X.h),v=upper(g.r,R.h);
  for(int j=lower(g.x,X.l);j<=u;j++)for(int l=lower(g.r,R.l);l<=v;l++){
   int h=id[j*n+l];if(h>=0){a[i].to.push_back(h);a[h].from.push_back(i);}
  }
 }
 vector<Cell> keep;
 if(cycles){
 vector<int>ord;
 for(int i=0;i<N;i++)dfs(a,i,ord);
 for(auto t=ord.rbegin();t!=ord.rend();t++)if(a[*t].group<0){
  vector<int>m;color(a,*t,*t,m);
  if(m.size()==1&&find(a[*t].to.begin(),a[*t].to.end(),*t)==a[*t].to.end())continue;
  Box b=g.box(c[*t]);
  for(int j:m){keep.push_back(c[j]);for(int i=0;i<2;i++)b.b[i]=hull(b.b[i],g.box(c[j]).b[i]);}
  if(n==4096){
   bool ok=(inside(b.b[0],I(.25305,.25343))&&inside(b.b[1],I(.04421,.04443)))||
   (inside(b.b[0],I(.24544,.24581))&&inside(b.b[1],I(.09695,.09711)));
   if(!ok)fail("C cover");}
  if(n==4096)printf(" SCC %zu [%g,%g] [%g,%g]\n",m.size(),b.b[0].l,b.b[0].h,b.b[1].l,b.b[1].h);
 }
 }else{
 vector<int>in(N),out(N),q;
 for(int i=0;i<N;i++){in[i]=int(a[i].from.size());out[i]=int(a[i].to.size());if(!in[i]||!out[i])q.push_back(i);}
 while(!q.empty()){int i=q.back();q.pop_back();if(a[i].seen)continue;a[i].seen=true;
 for(int j:a[i].to)if(!--in[j])q.push_back(j);
 for(int j:a[i].from)if(!--out[j])q.push_back(j);}
 for(int i=0;i<N;i++)if(!a[i].seen)keep.push_back(c[i]);
 }
 int d[4]={n,n,n,n};
 for(auto p:keep){d[0]=min(d[0],p.x);d[1]=min(d[1],n-p.x-1);d[2]=min(d[2],p.r);d[3]=min(d[3],n-1-p.r);}
 printf("n%d k%.5g N%d err%d keep%zu dist %d %d %d %d calls %ld time %.3f\n",n,g.k.m(),N,errors,keep.size(),d[0],d[1],d[2],d[3],calls,sec());fflush(stdout);
 dist=1;
 for(auto p:keep)for(int j=0;j<2;j++){
  I t=g.box(p).b[j];
  dist=min({dist,(I(t.l)-dec(j?.016:.19)).l,(dec(j?.109:.32)-I(t.h)).l});}
 return keep;
}
vector<Cell> split(vector<Cell>&c){
 vector<Cell>b;for(auto p:c)for(int i=0;i<4;i++)b.push_back({2*p.x+i/2,2*p.r+i%2});return b;
}

double Bmin=1;
void B(I k,int n,vector<Cell> c){
 Grid g(n,k);auto a=prune(g,c,false);
 if(dist>0){printf("B PASS [%.17g,%.17g] margin %.12g\n",k.l,k.h,dist);fflush(stdout);Bmin=min(Bmin,dist);return;}
 if(n>=256)fail("B unresolved");
 auto sub=split(a);
 if((n==32&&k.w()>.09)||(n==128&&k.w()>.035)){
 B(I(k.l,k.m()),2*n,sub);B(I(k.m(),k.h),2*n,sub);
 }else B(k,2*n,sub);
}
vector<Cell> all(){vector<Cell>c;for(int i=0;i<256;i++)c.push_back({i/16,i%16});return c;}
void isolation(int i){
 double a=i==0?K.l:K.l+i*K.w()/8,b=i==7?K.h:K.l+(i+1)*K.w()/8;
 B(I(a,b),16,all());printf("B %d min %.12g seconds %.4f\n",i,Bmin,sec());
}
struct Mat{I a,b,c,d;};
Mat matrix(Map o){return {o.X.d[0],o.X.d[1],o.R.d[0],o.R.d[1]};}
Mat operator*(Mat m,Mat n){return {m.a*n.a+m.b*n.c,m.a*n.b+m.b*n.d,m.c*n.a+m.d*n.c,m.c*n.b+m.d*n.d};}
I det(Mat m){return m.a*m.d-m.b*m.c;}
Mat inverse(Mat m){I h=inv(det(m));return {m.d*h,-m.b*h,-m.c*h,m.a*h};}
Mat sub(Mat m){return {I(1)-m.a,-m.b,-m.c,I(1)-m.d};}
double norm(Mat m){return max((I(m.a.mag())+m.b.mag()).h,(I(m.c.mag())+m.d.mag()).h);}
void local(bool saddle){
 Box b=saddle?Box{{I(.24544,.24581),I(.09695,.09711),K0}}:Box{{I(.25305,.25343),I(.04421,.04443),K0}};
 Mat s=saddle?Mat{1,-.633,.246,1}:Mat{1,0,-.484,.372};
 Mat m=inverse(s)*matrix(compute(b))*s;
 printf("local %d [%g,%g] [%g,%g] [%g,%g] [%g,%g]\n",saddle,m.a.l,m.a.h,m.b.l,m.b.h,m.c.l,m.c.h,m.d.l,m.d.h);
 if(!saddle){
  I p=m.a-.229,q=m.b-.591,r=m.c+.591,t=m.d-.229;
  I bound=sqrroot(I(.229)*I(.229)+I(.591)*I(.591))+sqrroot(I(p.mag())*p.mag()+I(q.mag())*q.mag()+I(r.mag())*r.mag()+I(t.mag())*t.mag()+1e-30);
  printf("Euclidean norm <= %.12g\n",bound.h);if(!(bound.h<1))fail("attractor");
 }else{
  I u=I(m.a.mag())+m.b.mag(),v=m.d-m.c.mag();
  printf("stable row <= %.12g unstable gap >= %.12g\n",u.h,v.l);
  if(!(u.h<1&&v.l>1))fail("saddle");
 }
}
void tube(int n,bool saddle){
 double x=saddle?.245628:.253241,r=saddle?.097027:.044313;
 double low=100,high=100,mininc=1,bound=1,maxnorm=0,join=1;
 Box prev{};
 for(int i=0;i<n;i++){
  I k=saddle?I(i?K.l+i*K.w()/n:K.l,i+1==n?K.h:K.l+(i+1)*K.w()/n):K0;
  auto o=compute(Box{{x,r,k.m()}});
  Mat C=inverse(sub(matrix(o)));
  I a=o.X.c-x,b=o.R.c-r;
  x+=(C.a*a+C.b*b).m();r+=(C.c*a+C.d*b).m();
  double h=saddle?.000055:.00001;
  Box w{{I(x-h,x+h),I(r-h,r+h),k}};
  if(!i){
   Box base=saddle?Box{{I(.24544,.24581),I(.09695,.09711),K0}}:Box{{I(.25305,.25343),I(.04421,.04443),K0}};
   if(!inside(w.b[0],base.b[0])||!inside(w.b[1],base.b[1]))fail("start");
  }
  auto f=compute(w);Mat m=matrix(f),D=sub(C*sub(m));
  I dk=w.dev(2);
  I u=f.X.c-w.b[0].m()+f.X.d[2]*dk,v=f.R.c-w.b[1].m()+f.R.d[2]*dk;
  I xx=I(w.b[0].m())+C.a*u+C.b*v+D.a*w.dev(0)+D.b*w.dev(1);
  I rr=I(w.b[1].m())+C.c*u+C.d*v+D.c*w.dev(0)+D.d*w.dev(1);
  auto gap=[](I t,I z){return min((I(t.l)-z.l).l,(I(z.h)-t.h).l);};
  mininc=min({mininc,gap(xx,w.b[0]),gap(rr,w.b[1])});
  maxnorm=max(maxnorm,norm(D));
  if(i)join=min({join,gap(prev.b[0],w.b[0]),gap(prev.b[1],w.b[1])});
  prev=Box{{xx,rr,k}};
  bound=min({bound,gap(w.b[0],I(dec(.19).h,dec(.32).l)),gap(w.b[1],I(dec(.016).h,dec(.109).l))});
  low=min(low,det(m).l);high=min(high,-det(sub(m)).h);
  if(!i||i==n-1)printf("tube %d i%d x[%.10g,%.10g] r[%.10g,%.10g]\n",saddle,i,xx.l,xx.h,rr.l,rr.h);
 }
 printf("tube n%d inc %.12g join %.12g norm %.12g border %.12g det %.12g -char1 %.12g time %.4f\n",n,mininc,join,maxnorm,bound,low,high,sec());
 if(!(mininc>0&&join>0&&maxnorm<1&&bound>0&&(!saddle||(low>0&&high>0))))fail("tube");
}
int main(int argc,char**argv){
 try{
 if(argc==2&&argv[1][0]>='0'&&argv[1][0]<='7'&&!argv[1][1]){isolation(atoi(argv[1]));return 0;}
 if(argc!=1)fail("expected no arguments or a digit 0..7");
 A(domain,0);printf("A leaves %d margin %.12g calls %ld seconds %.4f\n",leaves,least,calls,sec());
 tube(1,false);tube(1024,true);local(false);local(true);
 auto c=all();for(int n=16;n<=4096;n*=2){Grid g(n,K0);auto a=prune(g,c,true);c=split(a);}
 printf("ACD PASS seconds %.4f\n",sec());
 }catch(int i){printf("error %d\n",i);fail("unresolved");}
}


