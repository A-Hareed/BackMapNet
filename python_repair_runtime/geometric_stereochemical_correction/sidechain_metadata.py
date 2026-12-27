"""Pure Python preparation of sidechain topology and statistical tables."""
from pathlib import Path
from collections import OrderedDict
import sys,time
import numpy as np
from prediction_preserving import PreparedSidechainGeometry,f
HERE=Path(__file__).resolve().parent

class SidechainMetadata:
    def __init__(self,labels,prepared=None):
        self.labels=labels;self.prepared=prepared or PreparedSidechainGeometry(labels)
        p=self.prepared;residues=OrderedDict()
        for i,label in enumerate(labels):residues.setdefault(label[:3],(label[3],{}))[1][label[4]]=i
        lookup={}
        for kind,family in enumerate(p.families):
            for row,ca in enumerate(family['ids'][:,family['ca']]):lookup[int(ca)]=(kind,family,row)
        rids=[];rp=[0];source=[];backbone=[];classes=[];pseudo=[];cp=[0];ci=[];mp=[0];mi=[];vp=[0];centres=[];periods=[];res_family=[]
        gp=[0];gi=[];gw=[];gb=[];rg=[0];owner=np.empty(len(labels),np.int64)
        for residue,(name,a)in enumerate(residues.values()):
            for atom in a.values():owner[atom]=residue
            backbone.append([a[n]for n in ('N','CA','C')]+[a.get('CB',a['CA'])])
            if name=='GLY':
                rp.append(len(rids));classes.append(-1);pseudo.append([-1]*4);cp.append(len(ci));vp.append(len(centres));res_family.append(-1);rg.append(len(gb));continue
            kind,family,row=lookup[a['CA']];ids=family['ids'][row];side=family['side'];rids.extend(ids[side]);source.extend(family['source'][side]);rp.append(len(rids))
            classes.append(-1 if name in {'PRO','CYS'}else 1 if name=='ALA'else 2 if name in {'VAL','THR','ILE'}else 0)
            pseudo.append(ids[family['pseudo']].tolist()if family['pseudo']is not None else[-1]*4);res_family.append(kind)
            for chi in family['chis']:
                ci.append(ids[chi['ids']]);mi.extend(ids[chi['moving']]);mp.append(len(mi))
            cp.append(len(ci))
            if family['chis']:
                valid=family['centres'][p.rotamers.score(name,family['centres'])>=.006]
                centres.extend(valid.ravel());period=np.deg2rad(np.array(p.rotamers.meta[name]['upper'])-np.array(p.rotamers.meta[name]['lower']));periods.extend(period)
            vp.append(len(centres))
            for group,(local,w)in enumerate(family['groups']):gi.extend(ids[local]);gw.extend(w);gp.append(len(gi));gb.append(int(family['beads'][row,group]))
            rg.append(len(gb))
        meta=[];table_periods=[];grids=[];offset=0
        for family in p.families:
            name=family['name']
            if name=='ALA':meta.append([0,0,1,1,1,1]);table_periods.append([0.]*4);continue
            m=p.rotamers.meta[name]
            if any(float(v)!=0 for v in m['lower']):raise ValueError('Native table requires zero lower bounds')
            grid=p.rotamers.grids[name];n=grid.ndim;meta.append([n,offset]+list(grid.shape)+[1]*(4-n))
            period=np.deg2rad(np.array(m['upper'])-np.array(m['lower']));table_periods.append(period.tolist()+[0.]*(4-n));grids.append(grid.ravel());offset+=grid.size
        def integer(v):return np.ascontiguousarray(v,dtype=np.int64)
        def floating(v):return np.ascontiguousarray(v,dtype=np.float64)
        self.rp=integer(rp);self.ri=integer(rids);self.source=floating(source).ravel();self.bone=integer(backbone);self.classes=integer(classes);self.pseudo=integer(pseudo)
        self.cp=integer(cp);self.ci=integer(ci).reshape(-1,4);self.mp=integer(mp);self.mi=integer(mi);self.vp=integer(vp);self.centres=floating(centres);self.periods=floating(periods)
        self.family=integer(res_family);self.table_meta=integer(meta);self.table_periods=floating(table_periods);self.grids=floating(np.concatenate(grids))
        self.gp=integer(gp);self.gi=integer(gi);self.gw=floating(gw);self.gb=integer(gb);self.rg=integer(rg);self.owner=owner
        self.radii=floating([{'C':1.7,'N':1.55,'O':1.52,'S':1.8}[l[4][0]]for l in labels]);self.excluded=f.make_topology(labels,()).exclusion_codes.astype(np.int64)
