import os,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import block_diag
from scipy.optimize import minimize_scalar
from scipy.integrate import trapezoid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent.parent; val=root/'val'; fit=val/'fit';out=val/'results_full';out.mkdir(exist_ok=True)
old=pd.read_csv(root/'repro/results/transmission_spectra.csv')
def load(method,epoch=2024,jump=0,floor=25,propagate_geometry=False):
 ds=[]; cs=[]; draws=[];rms=[]
 for det in ['nrs1','nrs2']:
  key=f'{epoch}_{method}_{det}_j{jump}_p1_b20'
  d=pd.read_csv(fit/f'{key}.csv');a=np.load(fit/f'{key}.npz');c=a['cov'] if propagate_geometry or 'cov_fixed' not in a else a['cov_fixed']
  wc=np.r_[d.c_white_err**2,d.d_white_err**2]
  c+=np.diag(np.maximum(0,wc-c.diagonal())+floor**2)
  ds.append(d);cs.append(c);draws.append(a['draws'] if propagate_geometry or 'draws_fixed' not in a else a['draws_fixed']);rms.append(float(a['rms']))
 n=len(ds[0]);m=len(ds[1]);C=block_diag(*cs);ix=np.r_[np.arange(n),np.arange(2*n,2*n+m),np.arange(n,2*n),np.arange(2*n+m,2*n+2*m)]
 return pd.concat(ds,ignore_index=True),C[np.ix_(ix,ix)],draws,rms
methods=[]
for meth in ['archive_x1d','archive_box3','archive_box5','archive_box7','archive_opt5','raw_box5','raw_exoopt','exotedrf','eureka']:
 for j in [0,1]:
  if (fit/f'2024_{meth}_nrs1_j{j}_p1_b20.csv').exists() and (fit/f'2024_{meth}_nrs2_j{j}_p1_b20.csv').exists():methods.append((meth,2024,j))
methods.extend([('control',2023,j) for j in [0,1]])
archive,CA,Adraw,Arms=load('archive_x1d')
def vw(w,ab,cd):
 m=(w>=ab[0])&(w<ab[1]);n=(w>=cd[0])&(w<cd[1]);return m/m.sum()-n/n.sum()
bands=[('CH4',(3.3,3.45),(3.05,3.2)),('CO2',(4.3,4.45),(4.0,4.15)),('4.6',(4.5,4.7),(4.95,5.1))]
# Frozen old published spectral training: do not fit molecular abundance to held-out 2024 alternative reductions.
os.chdir(root/'repro/co_h2o');sys.path.insert(0,str(Path.cwd()));import retrieval as r
oldmat=np.loadtxt(root/'repro/atmosphere/data/TOI-270d_nirspec_G395H_JexoRes.txt')
def project(w,d,lo,hi):
 xx=np.r_[lo,w[(w>lo)&(w<hi)],hi];return trapezoid(np.interp(xx,w,d),xx)/(hi-lo)
def pred(x,df,ames=False):
 h=r.highres(x,ames);return np.array([project(r.w,h,l,u) for l,u in zip(df.lo,df.hi)])
def projection(d,C):
 wave=(d.lo+d.hi).to_numpy()/2;target=(wave>=4.4)&(wave<4.95);ctrl=~target
 D=np.column_stack([d.det=='nrs1',d.det=='nrs2']).astype(float);P=D[ctrl];It=np.linalg.inv(C[np.ix_(ctrl,ctrl)]);Q=np.eye(len(wave))[target]-D[target]@np.linalg.solve(P.T@It@P,P.T@It)@np.eye(len(wave))[ctrl];V=Q@C@Q.T
 return Q,np.linalg.inv(V)
y0=old.old_ppm.to_numpy();C0=np.diag(old.old_err_aug_ppm.values**2);Q0,I0=projection(old,C0)
def stat(model,y,Q,I):
 z=Q@(y-model);return z@I@z
results=[];template=[]
for name,T,water in [('warm',370,-1),('cool',300,-3)]:
 for ames in [False,True]:
  o=r.Obs(floor=25,maskco=True,shared=False,miri=False,ames=ames)
  fixed={g:-9 for g in r.G if g not in ['CH4','CO2','H2O']};fixed.update({'T_K':T,'H2O':water})
  chi,theta,ok,nfev=o.fit(fixed,nstart=3)
  b=pred(theta,archive,ames);models={'baseline':b};abun={}
  for g in ['CO','CS2']:
   j=r.G.index(g)
   def ev(x):
    th=theta.copy();th[j]=x;return pred(th,archive,ames)
   opt=minimize_scalar(lambda x:stat(ev(x),y0,Q0,I0),bounds=(-9,-1 if g=='CO' else -2),method='bounded',options={'xatol':.015})
   abun[g]=opt.x;models[g]=ev(opt.x)
  for meth in ['archive_x1d','exotedrf','eureka']:
   d,C,_,_=load(meth);n=len(d);C=C[n:,n:];y=d.d_ppm.to_numpy();wave=(d.lo+d.hi).to_numpy()/2
   target=np.flatnonzero((wave>=4.4)&(wave<4.95))
   from itertools import combinations
   for ndrop in (0,1,2):
    for omit in combinations(target,ndrop):
     keep=np.ones(n,dtype=bool);keep[list(omit)]=False
     dd=d.loc[keep].reset_index(drop=True);CC=C[np.ix_(keep,keep)];yy=y[keep]
     Q,I=projection(dd,CC)
     cs=stat(models['CS2'][keep],yy,Q,I);co=stat(models['CO'][keep],yy,Q,I)
     results.append(dict(scenario=name,ames=ames,method=meth,ndrop=ndrop,omitted_centers_um=';'.join(f'{wave[i]:.3f}' for i in omit),chi2_CO=co,chi2_CS2=cs,delta_chi2_CS2_minus_CO=co-cs))
  print(name,ames,'training',chi,ok,flush=True)
out=val/'review_extra';out.mkdir(exist_ok=True)
df=pd.DataFrame(results);df.to_csv(out/'bin_influence.csv',index=False)
print(df.groupby(['scenario','ames','method','ndrop']).delta_chi2_CS2_minus_CO.agg(['min','max']).to_string())
