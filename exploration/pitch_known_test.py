"""Exploratory: physics volume model when lead pitch (hence box length) is known.
Development folds only; not part of the frozen model. Run: python pitch_known_test.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from baseline_exploration import load_csv
from grouped_evaluation import inputs, package, grouped_folds
from physics_informed_model import arrays, metrics
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows=[r for r in load_csv(ROOT/'Working data'/'film_capacitors_working.csv') if r['series'] in ('MKP1848','MKP1848C') and r['mass_g']]
C,U,V,M=arrays(rows); P=np.array([float(r['lead_spacing_mm']) for r in rows]); Lbox=np.array([float(r['length_mm']) for r in rows])
def fit(C,U,P,V,Lmap):
    L=np.array([Lmap[p] for p in P]); s=np.sqrt(V*1000/L)  # mm, cross-section side
    best=None
    for vs in np.geomspace(20,20000,200):
        for c in (0,3,6,9):
            x=np.sqrt(C*((vs+U)/1000)**2*1000/(L-c)); A=np.column_stack((x,np.ones_like(x))); w=1/s
            co=np.linalg.lstsq(A*w[:,None],s*w,rcond=None)[0]
            if co[1]<0: co=np.array([np.sum(x*s*w*w)/np.sum(x*x*w*w),0])
            e=np.sum(((A@co-s)*w)**2)
            if best is None or e<best[0]: best=(e,vs,c,co)
    return best
def pred(C,U,P,b,Lmap):
    _,vs,c,co=b; L=np.array([Lmap[p] for p in P]); x=np.sqrt(C*((vs+U)/1000)**2*1000/(L-c)); s=co[0]*x+co[1]; return s*s*L/1000
for g,fn in [('specs',inputs),('pkgs',package)]:
    folds,_=grouped_folds(rows,fn); pv=np.zeros(len(rows)); pm=np.zeros(len(rows))
    for te in folds:
        te=np.array(te); tr=np.setdiff1d(np.arange(len(rows)),te)
        Lmap={}
        for p,l in zip(P[tr],Lbox[tr]): Lmap.setdefault(p,[]).append(l)
        Lmap={p:float(np.median(v)) for p,v in Lmap.items()}
        b=fit(C[tr],U[tr],P[tr],V[tr],Lmap); vtr=pred(C[tr],U[tr],P[tr],b,Lmap)
        rho=np.sum(vtr/M[tr])/np.sum((vtr/M[tr])**2)
        pv[te]=pred(C[te],U[te],P[te],b,Lmap); pm[te]=rho*pv[te]
    print(g,'pitch known  vol',{k:round(v,1) for k,v in metrics(V,pv).items()}); print('   mass',{k:round(v,1) for k,v in metrics(M,pm).items()}, 'params',round(b[1]),b[2],np.round(b[3],2))
