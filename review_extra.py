"""Additional pre-deposit diagnostic: verify OOT reference mask against saved fitted geometry and local bootstrap draws."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
fit=base/'fit'
out=base/'review_extra';out.mkdir(exist_ok=True)
ref=np.load(base.parent.parent/'checkpoint/results/original_times.npz')
def contacts(p,j):
  i=np.deg2rad(p[...,j+6]);a=p[...,j+4];r=p[...,j+2];tm=p[...,j]
  x=((1+r)**2/a**2-np.cos(i)**2)/np.sin(i)**2
  dt=[5.66057,11.3819][j]*np.arcsin(np.sqrt(np.clip(x,0,1)))/(2*np.pi)
  return tm-dt,tm+dt
rows=[]
fig,axs=plt.subplots(3,2,figsize=(11,9),sharex=True)
for k,method in enumerate(['archive_x1d','exotedrf','eureka']):
 for j,det in enumerate(['nrs1','nrs2']):
  for variant in ['j0_p1_b20','j1_p1_b20','j1_p2_b50','j2_p1_b20']:
   f=fit/f'2024_{method}_{det}_{variant}.npz'
   if not f.exists():continue
   z=np.load(f);t=z['t'];p=z['p']
   assert np.max(np.abs(t+60551-ref[det+'_time']))<1e-7
   selection=np.r_[np.arange(700),np.arange(len(t)-180,len(t))]
   for pl in range(2):
    a,b=contacts(p,pl)
    inside=(t>=a)&(t<=b)
    draw=p+z['geometry_draws']
    # Reject unphysical local linearized geometry draws; remaining draws only.
    inc=np.deg2rad(draw[:,pl+6]);phys=(draw[:,pl+2]>0)&(draw[:,pl+4]>0)&((1+draw[:,pl+2])/draw[:,pl+4]>np.abs(np.cos(inc)))
    aa,bb=contacts(draw[phys],pl)
    maskcross=(aa<=t[699])|(bb>=t[-180])
    rows.append(dict(method=method,detector=det,variant=variant,planet='cd'[pl],ingress_mjd_tdb=a+60551,egress_mjd_tdb=b+60551,mask_pre_end_mjd_tdb=t[699]+60551,mask_post_start_mjd_tdb=t[-180]+60551,pre_margin_min=(a-t[699])*1440,post_margin_min=(t[-180]-b)*1440,overlap_midpoints=inside[selection].sum(),physical_local_draws=phys.sum(),mask_cross_draws=maskcross.sum(),draw_95_ingress_mjd_tdb=np.quantile(aa,.025)+60551,draw_95_egress_mjd_tdb=np.quantile(bb,.975)+60551))
   if variant!='j0_p1_b20':continue
   ax=axs[k,j];x=(t-t[0])*24
   good=z['mask'].astype(bool);ax.plot(x[good],z['y'][good],'.',ms=1.5,color='#59647b',alpha=.6,label='fit-accepted flux')
   ax.plot(x,z['whitepred'],lw=1.3,color='black',label='joint fit')
   for lo,hi in [(x[0],x[699]),(x[-180],x[-1])]:ax.axvspan(lo,hi,color='#19a974',alpha=.15)
   for b in [181,362,543,724,903,1084,1265,1446,1627]:ax.axvline(x[b],lw=.5,color='gray',alpha=.5,ls=':')
   for pl,col in [(0,'#be5504'),(1,'#3b5fc0')]:
    a,b=contacts(p,pl)
    for ct in [a,b]:ax.axvline((ct-t[0])*24,lw=1.1,color=col,ls='--')
   ax.set_title(f'{method} / {det.upper()} ({(~good).sum()} excluded)')
   if j==0:ax.set_ylabel('Relative flux')
   if k==2:ax.set_xlabel('Hours since first integration midpoint (BJD TDB)')
fig.suptitle('GO 4098 obs 16 — reference-stack mask (green); transit contacts c (orange), d (blue); processing boundaries (grey)')
fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(out/'contact_mask.pdf');fig.savefig(out/'contact_mask.png',dpi=160)
d=pd.DataFrame(rows);d.to_csv(out/'contact_mask.csv',index=False)
print(d.groupby(['method','variant'])[['overlap_midpoints','mask_cross_draws']].sum().to_string());print(d.groupby(['method','variant'])[['pre_margin_min','post_margin_min']].min().to_string())
