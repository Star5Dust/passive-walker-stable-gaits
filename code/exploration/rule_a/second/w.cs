using System;
using System.IO;
using System.IO.Compression;
using System.Collections.Generic;
using System.Linq;
public class W{
const double lo=.0165,hi=.028;
static double S(double g){return Math.Pow(g/.018,1.0/3);}
static double sq(double a){return a*a;}
static double[] a=new double[24],b=new double[24],c=new double[24],d=new double[24],f=new double[24],h=new double[24],v=new double[24];
static double ev(double[] z,int n,double t){double y=z[n];while(n>0)y=y*t+z[--n];return y;}
static double dv(double[] z,int n,double t){double y=n*z[n];while(n>1)y=y*t+(--n)*z[n];return y;}
static double angle,reset,t1,T,down,up;
static void map(double x,double r,double g,out double X,out double R,bool early=false,double dt=.16,int N=16){
 double s=S(g),A=s*x,E=r*A*A;
 a[0]=A;a[1]=-Math.Sqrt(2*(E+2*sq(Math.Sin((A-g)*.5))));b[0]=2*A;b[1]=(1-Math.Cos(2*A))*a[1];
 bool first=true;X=R=double.NaN;
 for(int l=0;l*dt<6;l++){
 c[0]=Math.Sin(a[0]-g);d[0]=Math.Cos(a[0]-g);f[0]=Math.Sin(b[0]);h[0]=Math.Cos(b[0]);
 for(int i=0;i<=N-2;i++){
 double C=0,D=0,F=0,H=0,V=0;
 for(int j=1;j<=i;j++){
 double m=j*a[j],n=j*b[j];C+=m*d[i-j];D-=m*c[i-j];F+=n*h[i-j];H-=n*f[i-j];}
 if(i>0){c[i]=C/i;d[i]=D/i;f[i]=F/i;h[i]=H/i;}
 for(int j=0;j<=i;j++)V+=(j+1)*a[j+1]*(i-j+1)*a[i-j+1];
 v[i]=V-d[i];double B=c[i];for(int j=0;j<=i;j++)B+=v[j]*f[i-j];
 a[i+2]=c[i]/((i+1)*(i+2));b[i+2]=B/((i+1)*(i+2));}
 double y=ev(a,N,dt),z=ev(b,N,dt);
 if(first?z<=2*y:z>=2*y){
 double t=dt;for(int j=0;j<9;j++){double delta=(ev(b,N,t)-2*ev(a,N,t))/(dv(b,N,t)-2*dv(a,N,t));t-=delta;if(Math.Abs(delta)<2e-15)break;}
 if(!(t>=0&&t<=dt+1e-12))return;
 double B=-ev(a,N,t),der=dv(b,N,t)-2*dv(a,N,t);
 if(first){angle=-B;down=der;t1=l*dt+t;first=false;if(early)return;}
 else{T=l*dt+t;up=der;X=B/s;double k=Math.Cos(2*B);
 R=(k*k*(E+2*sq(Math.Sin((B+g)/2)))-2*sq(Math.Sin((B-g)/2)))/(B*B);
 reset=(.5*sq(k*dv(a,N,t))+Math.Cos(B-g)-1)/(B*B);return;}}
 a[0]=y;b[0]=z;a[1]=dv(a,N,dt);b[1]=dv(b,N,dt);}
}
static string row(params object[] z){return string.Join(",",z.Select(o=>o is double?((double)o).ToString("G17"):o.ToString()));}
static void check(){
 double err=0,er=0,ea=0,D=0,U=10;Random rand=new Random(392);
 for(int i=0;i<16064;i++){
 double x=.19+.13*(i<16000?i%40/39.0:rand.NextDouble()),r=.016+.093*(i<16000?i/40%40/39.0:rand.NextDouble()),g=lo+(hi-lo)*(i<16000?i/1600/9.0:rand.NextDouble()),X,R,Y,Z;
 map(x,r,g,out X,out R);double A=angle;
 if(!(down<0&&up>0&&t1>0&&T>t1&&X>0))throw new Exception(row(i,x,r,g));
 D=Math.Min(D,-down);U=Math.Min(U,up);er=Math.Max(er,Math.Abs(reset-R));
 if(i%251==0||i>=16000){map(x,r,g,out Y,out Z,false,.0625,19);ea=Math.Max(ea,Math.Abs(A-angle));err=Math.Max(err,Math.Max(Math.Abs(X-Y),Math.Abs(R-Z)));}}
 Console.WriteLine(row(err,er,ea,U));}
static double u(double x,double r,double s,out double t){
 double z=(s-1.065)/.095;t=x-(.2507425+z*(-.0006493-.0000267*z));double k=Math.Max(-.0045,Math.Min(.023,t));
 return r-(.04024655+z*(-.0010749-.0000474*z))+k*(.54747+z*(-.06766+z*(.01353+z*(-.00742+.00352*z))))-k*k*(10.45+z*(-3.45+z*(1.55-.55*z)))/(1+k*(24+z*(-6.5+2.5*z)));}
static double[] read(ZipArchive zip,string name){
 var e=zip.GetEntry(name+".npy");var y=new double[(e.Length-128)/8];using(var br=new BinaryReader(e.Open())){br.ReadBytes(128);Buffer.BlockCopy(br.ReadBytes(y.Length*8),0,y,0,y.Length*8);}return y;}
static double[] P,C,H;
static int[,,] Q=new int[16,64,8];static List<int[]> ex=new List<int[]>(),pairs=new List<int[]>();
static void load(){
 using(var zip=ZipFile.OpenRead("snapshot/code/thm1/logs/map.npz")){
 P=read(zip,"p");C=read(zip,"c");H=read(zip,"w");var K=read(zip,"keys").Select(y=>(int)BitConverter.DoubleToInt64Bits(y)).ToArray();
 for(int i=0;i<K.Length;i+=6){int dx=16/K[i+3],dr=64/K[i+4],ds=8/K[i+5];
 for(int j=0;j<dx;j++)for(int k=0;k<dr;k++)for(int l=0;l<ds;l++)Q[K[i]*dx+j,K[i+1]*dr+k,K[i+2]*ds+l]=i/6;}}
 for(int i=0;i<=4;i++)for(int j=0;j<=i;j++)for(int k=0;k<=i-j;k++)ex.Add(new[]{j,k,i-j-k});
 int[] fac={1,1,2,6,24};
 for(int i=0;i<35;i++)for(int j=0;j<=i;j++){int[] m=new int[3];int p=1;for(int k=0;k<3;k++){m[k]=ex[i][k]-ex[j][k];if(m[k]<0){p=0;break;}p*=fac[ex[i][k]]/(fac[m[k]]*fac[ex[j][k]]);}
 if(p>0)pairs.Add(new[]{i,j,ex.FindIndex(o=>o.SequenceEqual(m)),p});}}
static void powers(double[] w,double x,double r,double s){
 w[0]=1;int m=1;for(int i=1;i<=4;i++){double X=1;for(int j=0;j<=i;j++){double R=X;for(int k=0;k<=i-j;k++){double M=R;for(int l=i-j-k;l>0;l--)M*=s;w[m++]=M;R*=r;}X*=x;}}}
static double[] A0=new double[35],B0=new double[35],Z0=new double[35];
class Cell{
 public int i,j,L,U,M,V,id,low;public bool ok,on,keep;
 public Cell(int x,int r){i=x;j=r;}
 public void box(int n,int l){
 int q=Q[i*16/n,j*64/n,l/8],m=q*3;double s=.97+.19*(l+.5)/64,ds=.095/64;
 powers(A0,(.19+.13*(i+.5)/n-C[m])/H[m],(.016+.093*(j+.5)/n-C[m+1])/H[m+1],(s-C[m+2])/H[m+2]);
 powers(B0,(.065/n+1e-14)/H[m],(.0465/n+1e-14)/H[m+1],(ds+1e-14)/H[m+2]);
 double y=0,dy=0;
 for(int k=0;k<2;k++){int p=q*82+k*41;Array.Clear(Z0,0,35);foreach(var o in pairs)Z0[o[1]]+=P[p+o[0]]*A0[o[2]]*o[3];
 double e=P[p+40]+1e-11;for(int t=1;t<35;t++)e+=Math.Abs(Z0[t])*B0[t];
 if(k==0){y=Z0[0];dy=e;L=Math.Max(0,(int)Math.Floor((y-e-.19)*n/.13));U=Math.Min(n,(int)Math.Ceiling((y+e-.19)*n/.13));}
 else{M=Math.Max(0,(int)Math.Floor((Z0[0]-e-.016)*n/.093));V=Math.Min(n,(int)Math.Ceiling((Z0[0]+e-.016)*n/.093));
 double t0,uu=u(y,Z0[0],s,out t0),k0=Math.Max(-.0045,Math.Min(.023,t0));
 ok=.016+.093*j/n-1e-10<.05||uu-e-.013*ds-.9*(dy+.008*ds+1e-10)-(1.4*Math.Abs(k0)+200*k0*k0)*ds-1e-9<.00032;}}}
}
static Cell[,] cells;static int count;static Stack<Cell> stack=new Stack<Cell>();
static void visit(Cell p){
 p.id=p.low=++count;p.on=true;stack.Push(p);
 for(int i=p.L;i<p.U;i++)for(int j=p.M;j<p.V;j++){var q=cells[i,j];if(q==null)continue;if(q.id==0){visit(q);p.low=Math.Min(p.low,q.low);}else if(q.on)p.low=Math.Min(p.low,q.id);}
 if(p.id==p.low){bool keep=stack.Peek()!=p||(p.i>=p.L&&p.i<p.U&&p.j>=p.M&&p.j<p.V);Cell q;do{q=stack.Pop();q.on=false;q.keep=keep;}while(q!=p);}}
static List<Cell> cyc(List<Cell> list,int n){cells=new Cell[n,n];foreach(var p in list){cells[p.i,p.j]=p;p.id=0;}foreach(var p in list)if(p.id==0)visit(p);return list.Where(p=>p.keep).ToList();}
static void grid(){
 var tracks=File.ReadLines("tables/path.csv").Concat(File.ReadLines("tables/search.csv")).Where(t=>char.IsDigit(t[0])).Select(t=>t.Split(',')).ToArray();var logs=File.ReadAllLines("snapshot/code/thm1/logs/d4.txt");
 using(var file=new StreamWriter("tables/grid.csv")){
 file.WriteLine("slice,g0,g1,n,negative,min,i,j,x,r,gamma,full_min,hit,median_dist,max_dist,mincell_dist");
 for(int l=0;l<64;l++){
 var list=new List<Cell>();for(int i=0;i<64;i++)for(int j=0;j<64;j++)list.Add(new Cell(i,j));
 for(int n=64;n<=512;n*=2){foreach(var p in list)p.box(n,l);list=cyc(list,n);
 if(n<512){var next=new List<Cell>();foreach(var p in list)for(int i=0;i<2;i++)for(int j=0;j<2;j++)next.Add(new Cell(2*p.i+i,2*p.j+j));list=next;}}
 list=cyc(list.Where(p=>p.ok).ToList(),512);
 if(list.Count!=int.Parse(logs[l].Split(' ')[1]))throw new Exception(row(l,list.Count));
 double g0=.018*Math.Pow(.97+.19*l/64,3),g1=.018*Math.Pow(.97+.19*(l+1)/64,3),best=1,full=1;string where="";var neg=new HashSet<Cell>();
 foreach(double g in new[]{g0,g1,.018*Math.Pow(.97+.19*(l+.5)/64,3),Math.Max(lo,g0),Math.Min(hi,g1)}.Distinct()){
 var cache=new Dictionary<int,double>();
 foreach(var p in list)for(int k=0;k<5;k++){
 int i=2*p.i+(k==4?1:2*(k%2)),j=2*p.j+(k==4?1:2*(k/2)),key=i*1025+j;
 double x=.19+.13*i/1024,r=.016+.093*j/1024,y,z,val;
 if(!cache.TryGetValue(key,out val)){angle=double.NaN;map(x,r,g,out y,out z,true);cache[key]=val=angle;if(double.IsNaN(val))throw new Exception();}
 full=Math.Min(full,val);if(g<lo||g>hi)continue;
 if(val<0)neg.Add(p);if(val<best){best=val;where=row(p.i,p.j,x,r,g);}}}
 var distances=new List<double>();double dd=1;
var pts=tracks.Where(t=>double.Parse(t[1])>=g0&&double.Parse(t[1])<=g1).Select(t=>t[11].Split(' ').Select(double.Parse).ToArray()).ToList();
foreach(var p in neg){double dist=1;
 foreach(var z in pts)for(int i=0;i<z.Length;i+=2){
 double xx=Math.Max(0,Math.Abs(z[i]-(.19+.13*(p.i+.5)/512))-.065/512);
 double rr=Math.Max(0,Math.Abs(z[i+1]-(.016+.093*(p.j+.5)/512))-.0465/512);
 dist=Math.Min(dist,Math.Sqrt(xx*xx+rr*rr));}
 distances.Add(dist);if(where.StartsWith(row(p.i,p.j)+","))dd=dist;}
distances.Sort();file.WriteLine(row(l,g0,g1,list.Count,neg.Count,best,where,full,distances.Count(vv=>vv==0),neg.Count>0?row(distances[neg.Count/2],distances.Last(),dd):",,"));file.Flush();}}}
static bool inside(double x,double r){return x>.19&&x<.32&&r>.016&&r<.109;}
static void fast(double x,double r,double g,out double X,out double R){
 double s=S(g);int q=Q[(int)((x-.19)*16/.13),(int)((r-.016)*64/.093),Math.Max(0,Math.Min(7,(int)((s-.97)*8/.19)))],m=3*q;
 powers(A0,(x-C[m])/H[m],(r-C[m+1])/H[m+1],(s-C[m+2])/H[m+2]);X=R=0;
 for(int i=0;i<35;i++){X+=P[82*q+i]*A0[i];R+=P[82*q+41+i]*A0[i];}}
static double[] solve(double[,] A,int n){
 for(int i=0;i<n;i++){int p=i;for(int j=i+1;j<n;j++)if(Math.Abs(A[j,i])>Math.Abs(A[p,i]))p=j;
 if(Math.Abs(A[p,i])<1e-15)return null;
 for(int k=i;k<=n;k++){double v=A[i,k];A[i,k]=A[p,k];A[p,k]=v;}
 for(int j=i+1;j<n;j++){double v=A[j,i]/A[i,i];for(int k=i;k<=n;k++)A[j,k]-=v*A[i,k];}}
 double[] z=new double[n];for(int i=n-1;i>=0;i--){double v=A[i,n];for(int j=i+1;j<n;j++)v-=A[i,j]*z[j];z[i]=v/A[i,i];}return z;}
static double dot(double[] x,double[] y){double s=0;for(int i=0;i<x.Length;i++)s+=x[i]*y[i];return s;}
static double[] add(double[] x,double[] y,double t){var z=(double[])x.Clone();for(int i=0;i<x.Length;i++)z[i]+=t*y[i];return z;}
static double[] unit(double[] z){double m=Math.Sqrt(dot(z,z));return z.Select(x=>x/m).ToArray();}
static double residual,tr,det,min,px,pr;static int index;static string word;static bool inW;
static bool member(double[] z){
 int n=z.Length-1;double s=S(z[n]);word="";
 for(int i=0;i<n;i+=2){word+=z[i+1]<.05?"0":"1";if(!inside(z[i],z[i+1]))return false;}
 for(int i=0;i<n;i+=2)if(z[i+1]>=.05){
 int eps=0;for(int k=0;k<n/2;k++){int j=(i+2+2*k)%n;double t,U=u(z[j],z[j+1],s,out t);
 if(Math.Abs(U)>.00032){eps=(k%2==0?1:-1)*Math.Sign(U);break;}if(k==0&&(t<=-.0045||t>=.023))break;}
 if(eps!=-1)return false;}return true;}
static void eval(double x,double r,double g,out double X,out double R,bool cheap){
 if(cheap)fast(x,r,g,out X,out R);else map(x,r,g,out X,out R);}
static double[,] system(double[] z,bool cheap,bool gamma,bool accurate){
 int n=z.Length-1;double g=z[n];if(!(g>.015&&g<.029))return null;
 var J=new double[n+1,n+2];residual=0;min=1;double a0=1,b0=0,c0=0,d0=1;det=1;
 for(int i=0;i<n;i+=2){
 int j=(i+2)%n;double x=z[i],r=z[i+1],X,R;if(!inside(x,r))return null;
 eval(x,r,g,out X,out R,cheap);if(!(X>0))return null;
 if(angle<min){min=angle;index=i/2;px=x;pr=r;}
 J[i,n+1]=z[j]-X;J[i+1,n+1]=z[j+1]-R;
 residual=Math.Max(residual,Math.Max(Math.Abs(z[j]-X),Math.Abs(z[j+1]-R)));
 for(int k=0;k<(gamma?3:2);k++){
 double e=accurate?2e-7:2e-8,dx=k==0?e:0,dr=k==1?e:0,dg=k==2?e:0,Y,B,U=X,V=R;
 if(cheap&&!inside(x+dx,r+dr))return null;
 eval(x+dx,r+dr,g+dg,out Y,out B,cheap);
 if(accurate)eval(x-dx,r-dr,g-dg,out U,out V,cheap);
 int m=k==2?n:i+k;J[i,m]=(Y-U)/(accurate?2*e:e);J[i+1,m]=(B-V)/(accurate?2*e:e);}
 double A=J[i,i],D=J[i+1,i+1],F=J[i,i+1],G=J[i+1,i];
 det*=A*D-F*G;double aa=A*a0+F*c0,bb=A*b0+F*d0;c0=G*a0+D*c0;d0=G*b0+D*d0;a0=aa;b0=bb;
 J[i,j]--;J[i+1,j+1]--;}
 tr=a0+d0;return J;}
static bool correct(double[] z,bool cheap=false,double[] tangent=null){
 int n=z.Length-1;var start=(double[])z.Clone();
 for(int k=0;k<(cheap?14:10);k++){
 var J=system(z,cheap,tangent!=null,false);if(J==null)return false;
 if(residual<(cheap?1e-8:8e-14)){if(!cheap)inW=member(z);return true;}
 if(tangent==null)J[n,n]=1;else for(int j=0;j<=n;j++){J[n,j]=tangent[j];J[n,n+1]+=tangent[j]*(start[j]-z[j]);}
 var dz=solve(J,n+1);if(dz==null)return false;
 double alpha=Math.Min(1,.017/dz.Max(o=>Math.Abs(o)));for(int j=0;j<=n;j++)z[j]+=alpha*dz[j];}
 return false;}
static IEnumerable<string> words(int q){
 for(int i=0;i<(1<<q);i++){string w=Convert.ToString(i,2).PadLeft(q,'0');
 if(Enumerable.Range(1,q-1).Any(j=>string.CompareOrdinal((w+w).Substring(j,q),w)<=0))continue;
 if(Enumerable.Range(0,q).Any(j=>w[j]=='1'&&((w+w).IndexOf('1',j+1)-j)%2!=0))continue;yield return w;}}
static Dictionary<string,double[]> right(){
 var result=new Dictionary<string,double[]>();
 using(var file=new StreamWriter("tables/right.csv")){
 file.WriteLine("word,i,x,r,angle,t1,T,u,epsNextCheck,residual");
 for(int q=1;q<=12;q++)foreach(string w in words(q)){
 double[] z=new double[2*q+1];z[2*q]=hi;bool found=false;
 foreach(double R in new[]{.072,.062,.076,.055})foreach(double L in new[]{.037,.033,.041,.029}){
 if(found)continue;
 for(int i=0;i<q;i++){z[2*i]=w[i]=='0'?.257:.234;z[2*i+1]=w[i]=='0'?L:R;}
 if(correct(z,true)&&correct(z)&&inW&&word==w)found=true;}
 if(!found){Console.WriteLine("missing "+w);continue;}
 result.Add(w,z);
 for(int i=0;i<q;i++){double X,R,t;map(z[2*i],z[2*i+1],hi,out X,out R);file.WriteLine(row(w,i,z[2*i],z[2*i+1],angle,t1,T,u(z[2*i],z[2*i+1],S(hi),out t),inW,residual));}}}
 return result;}
static double[] tangentAt(double[] z,double[] old){
 int n=z.Length-1;var J=system(z,false,true,true);if(J==null)return null;
 for(int j=0;j<=n;j++)J[n,j]=old[j];J[n,n+1]=1;var v=solve(J,n+1);return v==null?null:unit(v);}
static StreamWriter path,events;
static string record(string label,double[] z){
 if(!member(z)||residual>1e-11)throw new Exception(row(label,residual));
 return row(label,z.Last(),min,index,px,pr,tr,det,Math.Abs(tr)<1+det,word,residual,string.Join(" ",z.Take(z.Length-1).Select(o=>o.ToString("G17"))));}
static double[] measures(){return new[]{min,tr+1+det,tr,tr-1-det};}
static void locate(string label,double[] left,double[] right,int kind,double sign){
 double[] diff=unit(add(right,left,-1)),mid=null;
 for(int k=0;k<28;k++){
 mid=add(left,add(right,left,-1),.5);if(!correct(mid,false,diff))throw new Exception("event "+label);
 system(mid,false,false,true);
 if(measures()[kind]*sign>0)left=mid;else right=mid;}
 events.WriteLine(new[]{"angle","flip","trace","plus"}[kind]+","+record(label,mid));}
static void follow(string label,double[] z){
 int n=z.Length-1;double[] dir=new double[n+1];dir[n]=-1;dir=tangentAt(z,dir);
 path.WriteLine(record(label,z));var prev=measures();double step=.0005;
 for(int k=0;k<2000;k++){
 double[] next=add(z,dir,step);bool end=next[n]<=lo;
 if(end){next=add(z,dir,(lo-z[n])/dir[n]);next[n]=lo;}
 bool ok=correct(next,false,end?null:dir);
 var nd=ok?tangentAt(next,dir):null;
 if(nd==null||Math.Abs(tr-prev[2])>Math.Max(.16,.40*Math.Abs(prev[2]))||dot(nd,dir)<.982||Math.Abs(next[n]-z[n])>.00023||(!end&&next[n]<lo)){
 step*=.5;if(step<1e-9){Console.WriteLine("stall "+label+" "+z[n]);return;}continue;}
 var current=measures();string rec=record(label,next);if(nd[n]<0)path.WriteLine(rec);
 if(nd[n]<0)for(int j=0;j<4;j++)if(prev[j]*current[j]<0)locate(label,z,next,j,prev[j]);
 if(end||nd[n]>=0){
 if(end)events.WriteLine("left,"+rec);
 else{
 double[] L=z,R=next,mid=null;
 for(int t=0;t<18;t++){mid=add(L,add(R,L,-1),.5);
 if(!correct(mid,false,dir))throw new Exception("fold");
 var dm=tangentAt(mid,dir);if(dm[n]<0)L=mid;else R=mid;}
 var last=measures();string rr=record(label,mid);if(prev[2]<0&&last[2]>0)locate(label,z,mid,2,prev[2]);events.WriteLine("turn,"+rr);}
 events.Flush();path.Flush();return;}
 step=Math.Min(.0013,step*(dot(nd,dir)>.998?1.35:1));dir=nd;z=next;prev=current;}
 throw new Exception("steps");}
static void branches(Dictionary<string,double[]> roots){
 using(path=new StreamWriter("tables/path.csv"))using(events=new StreamWriter("tables/events.csv")){
 string header="label,gamma,min,i,x,r,trace,det,attracting,word,residual,points";path.WriteLine(header);events.WriteLine("event,"+header);
 foreach(var item in roots)follow(item.Key,item.Value);}}

static bool same(double[] x,double[] y){
 int n=x.Length-1;if(y.Length!=n+1)return false;
 for(int i=0;i<n;i+=2){int j=0;while(j<n&&Math.Abs(x[j]-y[(j+i)%n])<2e-8)j++;if(j==n)return true;}return false;}
static bool primitive(double[] z){
 int n=z.Length-1;for(int i=2;i<n;i+=2)if(n%i==0){int j=i;while(j<n&&Math.Abs(z[j]-z[j%i])<2e-8)j++;if(j==n)return false;}return true;}
static void search(){
 using(var file=new StreamWriter("tables/search.csv")){
 file.WriteLine("mesh,gamma,min,i,x,r,trace,det,attracting,word,residual,points");
 foreach(double g in new[]{lo,.017,.0178,.0181,.01825,.01832,.0184,.01852,.0187,.019,.020,.021,.022,.023,.024,.025,.026,.027,hi})
 foreach(int m in new[]{32,45}){
 var seeds=new List<Tuple<double,double[],string>>();
 for(int i=0;i<m;i++)for(int j=0;j<m;j++){
 double x=.19+.13*(i+.5)/m,r=.016+.093*(j+.5)/m,X=x,R=r;string w="";var list=new List<double>();
 for(int q=1;q<=8&&inside(X,R);q++){
 list.Add(X);list.Add(R);w+=R<.05?"0":"1";fast(X,R,g,out X,out R);
 double err=sq(X-x)+sq(R-r);if(err<.0006){list.Add(g);seeds.Add(Tuple.Create(err,list.ToArray(),w));list.RemoveAt(list.Count-1);}}}
 var found=new List<double[]>();var tried=new List<double[]>();
for(int q=1;q<=8;q++)for(int bits=0;bits<(1<<q);bits++){
 string w=Convert.ToString(bits,2).PadLeft(q,'0');
 if(Enumerable.Range(1,q-1).Any(j=>string.CompareOrdinal((w+w).Substring(j,q),w)<=0))continue;
 double[] seed=new double[2*q+1];seed[2*q]=g;
 for(int i=0;i<q;i++){
 seed[2*i]=.19+.13*(Math.Floor(((w[i]=='0'?.257:.234)-.19)*m/.13)+.5)/m;
 seed[2*i+1]=.016+.093*(Math.Floor(((w[i]=='0'?.037:.072)-.016)*m/.093)+.5)/m;}
 seeds.Add(Tuple.Create(-1.0,seed,w));}

 foreach(var group in seeds.GroupBy(t=>t.Item3))foreach(var seed in group.OrderBy(t=>t.Item1).Take(12)){
 var z=seed.Item2;if(!correct(z,true)||!primitive(z)||tried.Any(y=>same(z,y)))continue;
 tried.Add((double[])z.Clone());if(!correct(z)||!primitive(z)||!inW||found.Any(y=>same(z,y)))continue;
 found.Add(z);system(z,false,false,true);file.WriteLine(record(m.ToString(),z));}
 }}}

static double[] rhs(double[] y,double g){
 double A=Math.Sin(y[0]-g);return new[]{y[1],A,y[3],A+(sq(y[1])-Math.Cos(y[0]-g))*Math.Sin(y[2])};}
static double[] rk(double[] y,double g,double dt){
 var k=rhs(y,g);var l=rhs(add(y,k,dt/2),g);var m=rhs(add(y,l,dt/2),g);var n=rhs(add(y,m,dt),g);
 return add(y,add(add(add(k,l,2),m,2),n,1),dt/6);}
static void independent(){
 var rand=new Random(392);double err=0,ea=0;
 for(int i=0;i<36;i++){
 double x=.19+.13*rand.NextDouble(),r=.016+.093*rand.NextDouble(),g=lo+(hi-lo)*rand.NextDouble(),X,R;
 if(i>=32){var p=File.ReadLines("tables/right.csv").Skip(i-28).First().Split(',');x=double.Parse(p[2]);r=double.Parse(p[3]);g=hi;}
 map(x,r,g,out X,out R);double s=S(g),A=x*s,B=-Math.Sqrt(2*(r*A*A+1-Math.Cos(A-g)));
 double[] y={A,B,2*A,(1-Math.Cos(2*A))*B};int sign=1;
 for(int j=0;j<6000;j++){var next=rk(y,g,.001);
 if(sign*(next[2]-2*next[0])<0){
 double L=0,U=.001;for(int k=0;k<40;k++){double t=(L+U)/2;var mid=rk(y,g,t);if(sign*(mid[2]-2*mid[0])>0)L=t;else U=t;}
 var z=rk(y,g,L);
 if(sign==1)ea=Math.Max(ea,Math.Abs(z[0]-angle));else{
 double rr=(.5*sq(Math.Cos(2*z[0])*z[1])+Math.Cos(z[0]+g)-1)/sq(z[0]);
 err=Math.Max(err,Math.Max(Math.Abs(rr-R),Math.Abs(-z[0]/s-X)));sign=0;break;}sign=-1;}y=next;}
 if(sign!=0)throw new Exception();}
 Console.WriteLine(row(err,ea));}
static double[] unpack(string[] r){return r[11].Split(' ').Select(double.Parse).Concat(new[]{double.Parse(r[1])}).ToArray();}
public static void Match(){
 System.Threading.Thread.CurrentThread.CurrentCulture=System.Globalization.CultureInfo.InvariantCulture;
 var paths=File.ReadLines("tables/path.csv").Skip(1).Select(t=>t.Split(',')).GroupBy(t=>t[0]).Where(gr=>gr.Key.Length<=8).ToArray();
 using(var file=new StreamWriter("tables/compare.csv")){
 file.WriteLine("gamma,label,mesh32,mesh45");
 foreach(var group in File.ReadLines("tables/search.csv").Skip(1).Select(t=>t.Split(',')).GroupBy(r=>r[1])){
 double g=double.Parse(group.Key);int cnt=0;
 foreach(var branch in paths){
 var seq=branch.Select(unpack).OrderBy(y=>Math.Abs(y.Last()-g)).ToList();
 if(g<branch.Select(y=>double.Parse(y[1])).Min()-1e-12)continue;
 var z=seq[0];z[z.Length-1]=g;
 if(!correct(z)||!inW||!primitive(z))throw new Exception(row(branch.Key,g));
 var hits=group.Where(t=>same(z,unpack(t))).ToArray();
 file.WriteLine(row(g,branch.Key,hits.Count(t=>t[0]=="32"),hits.Count(t=>t[0]=="45")));cnt++;
 }
 if(group.Count()!=cnt*2)Console.WriteLine("count mismatch "+g);}}}
public static void Run(string arg){System.Threading.Thread.CurrentThread.CurrentCulture=System.Globalization.CultureInfo.InvariantCulture;
load();if(arg==""){check();branches(right());}independent();search();grid();}
}

