"""Verify E at gamma=0.0165."""
from cellmap import *
import strictCD as S, time, sys
def main():
    t0=time.process_time();z=zof(.0165);wz=1e-12;n=64;I=np.array([(i,j) for i in range(n) for j in range(n)]);L=6
    while True:
        C,o,s,d,wx,wr=S.level(I,L,z,wz,2);fl=np.isnan(o[:,0])
        kw=fl|((C[:,1]-wr<.05+1e-12)|(o[:,12]<ee+1e-12));ok,l=S.scc(len(I),s,d,kw)
        labs=np.unique(l[ok]);print('level',L,'cells',len(I),'W SCC cells',ok.sum(),'components',len(labs),'failed boxes',fl.sum(),flush=True)
        if L>=int(sys.argv[1]): break
        if len(labs)==2 and L>=14: break
        J=I[ok];I=np.concatenate([2*J+np.array(q) for q in ((0,0),(0,1),(1,0),(1,1))]);L+=1
    res={}
    for q in labs:
        m=ok&(l==q);P=C[m];print('component',q,'cells',m.sum(),'x',P[:,0].min()-wx,P[:,0].max()+wx,'r',P[:,1].min()-wr,P[:,1].max()+wr)
        tu=[]
        for c in P:
            a=var(0,c[0],wx,4);b=var(1,c[1],wr,4);zz=var(2,z,wz,4);t,u=tostrip(a,b,zz,1,T1)
            tu.append((abs(t[0,0])+t[1,0],abs(u[0,0])+u[1,0]))
        tu=np.array(tu).max(0)
        if tu[0]<dd and tu[1]<ee: print('  inside L: max|t|',tu[0],'max|u|',tu[1],'-> only a fixed point by the cone argument in B');res['F']=True
        else:
            A=P[:,0]>P[:,0].mean();H=[]
            for k in (A,~A):
                lo=P[k].min(0)-[wx,wr];hi=P[k].max(0)+[wx,wr];H.append(((lo+hi)/2,(hi-lo)/2*(1+1e-9)))
            print('  clusters',H)
            M=[]
            for c,w in H:
                g,code=Pbox((c[0],c[1],z),(w[0],w[1],wz),False,3)
                if code: print('  enclosure failed');return
                M.append((g[:,0,1:3],g[:,1,1:3]))
            m=M[1][0]@M[0][0];e=abs(M[1][0])@M[0][1]+M[1][1]@(abs(M[0][0])+M[0][1])+1e-13
            # Refine the two-cycle numerically
            y=H[0][0].copy();K=np.empty(8)
            for it in range(40):
                Pf(y[0],y[1],z,K);a=K[[2,3,5,6]].reshape(2,2);Pf(K[0],K[1],z,K);b=K[[2,3,5,6]].reshape(2,2)
                y=y-np.linalg.solve(b@a-np.eye(2),K[:2]-y)
            ev,V=np.linalg.eig(b@a);print('  period-two point',y,'multipliers',ev)
            if np.iscomplexobj(ev): V=np.stack([V[:,0].real,V[:,0].imag],1)
            Vi=np.linalg.inv(V);R=abs(Vi@m@V)+abs(Vi)@e@abs(V)+1e-12;qn=R.sum(1).max()
            print('  eigenbasis infinity norm bound for DP^2 on both clusters',qn)
            # Existence via the V-ball of radius rho centered at y
            g,_=Pbox((y[0],y[1],z),(1e-13,1e-13,wz),False,2);p1=g[:,0,0];r1=g[:,1,0]
            h,_=Pbox((p1[0],p1[1],z),(r1[0]+1e-13,r1[1]+1e-13,wz),False,2);de=abs(h[:,0,0]-y)+h[:,1,0]+1e-13
            if not (np.isfinite(qn) and qn<1): raise ArithmeticError('qn')
            rho=(abs(Vi)@de).max()*1.01/(1-qn)
            if not (np.isfinite(rho) and rho>=0): raise ArithmeticError('rho')
            hw=abs(V).sum(1)*rho
            inA=(abs(y-H[0][0])+hw<H[0][1]).all();im=(abs(M[0][0])+M[0][1])@hw+r1;inB=(abs(p1-H[1][0])+im<H[1][1]).all()
            print('  existence: P^2(y)-y bound',de,'ρ',rho,'ball in cluster 1',inA,'image in cluster 2',inB)
            g2,_=Pbox((p1[0],p1[1],z),(1e-8,1e-8,wz),False,2);g1=h
            def uup(a): 
                J=np.empty(18);cell(a[0],a[1],z,1e-8,1e-8,wz,2,T2,M2,J);return J[12],J[13]
            print('  point 1',y,'u(P)',uup(y),'point 2',p1,'u(P)',uup(p1),' -e=',-ee)
            res['C']=qn<1 and inA and inB and all(v[1]<.05 or uup(v)[1]<-ee for v in (y,p1))
    print('E result','PASS' if len(labs)==2 and res.get('F') and res.get('C') else 'unresolved',res,'CPU',round(time.process_time()-t0))
main()
