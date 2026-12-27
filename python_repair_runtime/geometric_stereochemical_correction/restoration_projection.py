"""Whole-protein dictionary geometry projection for distorted synthetic frames."""
from pathlib import Path
import json
import stereo_fix as f
import numpy as np

HERE=Path(__file__).resolve().parent


def ideal_geometry(model,topology):
    data=json.loads((HERE/'ideal_bond_geometry.json').read_text())
    bond_lookup={}
    for name,definition in data['residues'].items():
        for row in definition['bonds']:bond_lookup[(name,tuple(sorted(row['atoms'])))]=row['length_A']
    bonds=[]
    for i,j in topology.bonds:
        a,b=model.labels[i],model.labels[j]
        if a[:3]==b[:3]:target=bond_lookup[(a[3],tuple(sorted((a[4],b[4]))))]
        elif {a[4],b[4]}=={'C','N'}:
            target=1.352 if (a[3] if a[4]=='N' else b[3])=='PRO' else 1.337
        elif a[4]==b[4]=='SG':target=2.03
        else:raise ValueError(f'Unknown inter-residue bond {a} {b}')
        bonds.append(target)
    return np.array(bonds)


def ideal_linked_bond_targets(model,topology):
    """Dictionary bond targets with the same peptide/SS edits as LinkedRawProjection.

    This inexpensive helper does not construct a geometric objective. It lets
    local bond safeguards use exactly the chemical targets used in validation.
    """
    values=ideal_geometry(model,topology)
    bonds={tuple(pair):i for i,pair in enumerate(topology.bonds)}
    residues={}
    for i,label in enumerate(model.labels):residues.setdefault(label[:3],{})[label[4]]=i
    data=json.loads((HERE/'linked_geometry.json').read_text())
    def apply(key,mod):
        atoms=residues[key]
        for row in data['modifications'].get(mod,{}).get('bonds',[]):
            if all(name in atoms for name in row['atoms']):
                pair=tuple(sorted(atoms[name]for name in row['atoms']))
                if pair in bonds:values[bonds[pair]]=row['target']
    for _,b,c,_ in topology.peptides:
        apply(model.labels[b][:3],'DEL-OXT')
        apply(model.labels[c][:3],'DEL-HNP'if model.labels[c][3]=='PRO'else'DEL-HN1')
    for a,b in topology.bonds:
        if model.labels[a][4]==model.labels[b][4]=='SG':
            apply(model.labels[a][:3],'CYS-SS');apply(model.labels[b][:3],'CYS-SS')
            maps={1:residues[model.labels[a][:3]],2:residues[model.labels[b][:3]]}
            for row in data['disulfide']['bonds']:
                pair=tuple(sorted(maps[component][name]for component,name in row['atoms']))
                if pair in bonds:values[bonds[pair]]=row['target']
    return values


class RawProjection(f.GeometryProjection):
    def __init__(self,model,topology,settings,volumes,wrong,omegas,twists):
        super().__init__(model.xyz,topology,settings,volumes,wrong,omegas,twists,
                         mobile_atoms=np.arange(len(model.xyz)))
        assert len(self.mobile)==len(model.xyz)
        bond_targets=ideal_geometry(model,topology)
        self.ideal_bonds=bond_targets
        length_map={tuple(pair):value for pair,value in zip(topology.bonds,bond_targets)}
        length=lambda a,b:length_map[tuple(sorted((a,b)))]
        angles=np.where(np.isfinite(topology.ideal_angles),topology.ideal_angles,f.angle_values(model.xyz,topology))
        angle_targets=[];angle_map={}
        for (a,b,c),angle in zip(topology.angle_triples,angles):
            l,r=length(a,b),length(b,c)
            angle_targets.append(np.sqrt(max(0.,l*l+r*r-2*l*r*np.cos(np.radians(angle)))))
            angle_map[(min(a,c),b,max(a,c))]=angle
        desired=np.where(np.abs(omegas)<=30,0.,180.)
        desired[twists]=np.where(topology.peptide_pro[twists]&(np.abs(omegas[twists])<90),0.,180.)
        peptide_targets=[]
        for (a,b,c,d),omega in zip(topology.peptides,desired):
            l,m,r=length(a,b),length(b,c),length(c,d)
            theta=np.radians(angle_map[(min(a,c),b,max(a,c))])
            phi=np.radians(angle_map[(min(b,d),c,max(b,d))])
            u=l*np.cos(theta);v=-r*np.cos(phi)
            peptide_targets.append(np.sqrt(max(0.,(m+v-u)**2+(l*np.sin(theta))**2+(r*np.sin(phi))**2-2*l*r*np.sin(theta)*np.sin(phi)*np.cos(np.radians(omega)))))
        self.targets=np.r_[bond_targets,angle_targets,peptide_targets]
        target_volumes=[]
        for label,is_pseudo,sign,old in zip(topology.centre_labels,topology.pseudo,topology.signs,volumes):
            definition=next(c for c in f.residue_dictionary()[label[1]]['centres'] if c['atoms'][0]==label[2])
            target_volumes.append((np.sign(old) if is_pseudo else sign)*definition['template_abs_volume_A3'])
        self.volume_targets=np.r_[target_volumes,np.zeros(len(topology.peptides))]
        self.contact_floors[:]=1.9



"""Geometric restoration with peptide/disulfide link dictionary corrections."""
csr_array,vstack,cKDTree=f.csr_array,f.vstack,f.cKDTree



class LinkedRawProjection(RawProjection):
    def __init__(self,model,topology,settings,volumes,wrong,omegas,twists):
        super().__init__(model,topology,settings,volumes,wrong,omegas,twists)
        data=json.loads((HERE/'linked_geometry.json').read_text())
        residues={}
        for index,label in enumerate(model.labels):residues.setdefault(label[:3],{})[label[4]]=index
        bonds={tuple(pair):target for pair,target in zip(topology.bonds,self.ideal_bonds)}
        original_angles=f.angle_values(model.xyz,topology)
        angles={(min(a,c),b,max(a,c)):target if np.isfinite(target) else original
                for (a,b,c),target,original in zip(topology.angle_triples,topology.ideal_angles,original_angles)}
        angle_from_input={(min(a,c),b,max(a,c)):not np.isfinite(target)
                          for (a,b,c),target in zip(topology.angle_triples,topology.ideal_angles)}
        def apply(key,mod):
            atoms=residues[key]
            for row in data['modifications'].get(mod,{}).get('bonds',[]):
                if all(name in atoms for name in row['atoms']):
                    pair=tuple(sorted(atoms[name] for name in row['atoms']))
                    if pair in bonds:bonds[pair]=row['target']
            for row in data['modifications'].get(mod,{}).get('angles',[]):
                if all(name in atoms for name in row['atoms']):
                    a,b,c=[atoms[name] for name in row['atoms']]
                    key=(min(a,c),b,max(a,c))
                    if key in angles:
                        angles[key]=row['target'];angle_from_input[key]=False
        for a,b,c,d in topology.peptides:
            apply(model.labels[b][:3],'DEL-OXT')
            apply(model.labels[c][:3],'DEL-HNP' if model.labels[c][3]=='PRO' else 'DEL-HN1')
        for i,j in topology.bonds:
            if model.labels[i][4]==model.labels[j][4]=='SG':
                apply(model.labels[i][:3],'CYS-SS');apply(model.labels[j][:3],'CYS-SS')
                maps={1:residues[model.labels[i][:3]],2:residues[model.labels[j][:3]]}
                for row in data['disulfide']['bonds']:
                    pair=tuple(sorted(maps[component][name] for component,name in row['atoms']))
                    bonds[pair]=row['target']
                for row in data['disulfide']['angles']:
                    a,b,c=[maps[component][name] for component,name in row['atoms']]
                    angles[(min(a,c),b,max(a,c))]=row['target']
                    angle_from_input[(min(a,c),b,max(a,c))]=False
        length=lambda a,b:bonds[tuple(sorted((a,b)))]
        self.ideal_bonds=np.array([bonds[tuple(pair)] for pair in topology.bonds])
        self.reference_angles=np.array([angles[(a,b,c)] for a,b,c in topology.angle_triples])
        self.reference_angle_from_input=np.array([angle_from_input[(a,b,c)] for a,b,c in topology.angle_triples],bool)
        angle_targets=[]
        for (a,b,c),angle in zip(topology.angle_triples,self.reference_angles):
            l,r=length(a,b),length(b,c)
            angle_targets.append(np.sqrt(max(0.,l*l+r*r-2*l*r*np.cos(np.radians(angle)))))
        desired=np.where(np.abs(omegas)<=30,0.,180.)
        desired[twists]=np.where(topology.peptide_pro[twists]&(np.abs(omegas[twists])<90),0.,180.)
        end_targets=[]
        for (a,b,c,d),omega in zip(topology.peptides,desired):
            l,m,r=length(a,b),length(b,c),length(c,d)
            theta=np.radians(angles[(min(a,c),b,max(a,c))]);phi=np.radians(angles[(min(b,d),c,max(b,d))])
            u=l*np.cos(theta);v=-r*np.cos(phi)
            end_targets.append(np.sqrt(max(0.,(m+v-u)**2+(l*np.sin(theta))**2+(r*np.sin(phi))**2-2*l*r*np.sin(theta)*np.sin(phi)*np.cos(np.radians(omega)))))
        self.targets=np.r_[self.ideal_bonds,angle_targets,end_targets]
        # Contact pairs are found from each trial geometry, so large repairs
        # cannot create an overlap outside a fixed initial neighbour list.
        self.contacts=np.empty((0,2),int);self.contact_floors=np.empty(0)

    def evaluate(self,x):
        if self.cached_x is not None and np.array_equal(self.cached_x,x):return
        super().evaluate(x)
        xyz=self.original.copy();xyz[self.mobile]=x.reshape(-1,3)
        pairs=cKDTree(xyz).query_pairs(1.9,output_type='ndarray')
        pairs=pairs[~np.isin(pairs[:,0]*len(xyz)+pairs[:,1],self.topology.exclusion_codes,kind='sort')]
        if not len(pairs):return
        pairs=pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
        delta=xyz[pairs[:,0]]-xyz[pairs[:,1]]
        distances=np.maximum(np.linalg.norm(delta,axis=1),1e-12)
        residual=(distances-1.9)/.005
        derivative=delta/(.005*distances[:,None])
        rows=np.repeat(np.arange(len(pairs)),6)
        cols=(3*self.variable[pairs][:,:,None]+np.arange(3)).ravel()
        values=np.stack((derivative,-derivative),axis=1).ravel();present=cols>=0
        extra=csr_array((values[present],(rows[present],cols[present])),shape=(len(pairs),self.n_position))
        self.residual=np.r_[self.residual,residual]
        self.jacobian=vstack((self.jacobian,extra),format='csr')


class StereoFocusedProjection(LinkedRawProjection):
    """Faster stereo fitting without global contact or SS geometry restoration.

    Cysteine SG coordinates stay strongly anchored to their input positions.
    Omitting long-range SS residuals and contact fitting enables banded solves
    for ordinary sequence-ordered atom layouts. Final quality still requires
    assessment; this mode can introduce severe nonbonded overlaps.
    """
    def __init__(self, model, topology, settings, volumes, wrong, omegas, twists):
        super().__init__(model, topology, settings, volumes, wrong, omegas, twists)
        sulfur = np.array([label[4] == 'SG' for label in model.labels])
        ss_bonds = np.all(sulfur[topology.bonds], axis=1)
        ss_angles = np.sum(sulfur[topology.angle_triples], axis=1) >= 2
        skip = np.r_[ss_bonds, ss_angles, np.zeros(len(topology.peptides), bool)]
        self.pair_sigmas[skip] = np.inf
        self.position_scales[np.repeat(sulfur[self.mobile], 3)] *= 1e4

    def evaluate(self, x):
        # LinkedRawProjection has cleared the static contact list. Call the
        # base evaluator to omit its per-trial global contact restraints.
        f.GeometryProjection.evaluate(self, x)


class PreparedStereoProjection(StereoFocusedProjection):
    """Reuse fixed chemical targets and Jacobian structure across one topology.

    Input-dependent pseudochiral signs, peptide classes and positional anchors
    are reset on every frame. Unknown angle targets trigger reconstruction by
    the caller, preserving the original per-frame fallback semantics.
    """
    use_direct_normal = True

    def __init__(self, model, topology, settings, volumes, wrong, omegas, twists):
        super().__init__(model, topology, settings, volumes, wrong, omegas, twists)
        self.normal_assembler = None
        self.chiral_magnitudes = np.abs(self.volume_targets[:len(topology.centres)]).copy()
        # A zero input pseudo-volume has sign zero; recover its nonzero template
        # magnitude so a later nonzero frame does not inherit a zero target.
        for i, label in enumerate(topology.centre_labels):
            if topology.pseudo[i]:
                self.chiral_magnitudes[i] = next(
                    row for row in f.residue_dictionary()[label[1]]['centres']
                    if row['atoms'][0] == label[2])['template_abs_volume_A3']
        lengths = {tuple(pair):target for pair,target in zip(topology.bonds,self.ideal_bonds)}
        angle_map = {tuple(row):value for row,value in zip(topology.angle_triples,self.reference_angles)}
        cis_targets = []; trans_targets = []
        for a,b,c,d in topology.peptides:
            l,m,r = (lengths[tuple(sorted(pair))] for pair in ((a,b),(b,c),(c,d)))
            theta = np.radians(angle_map[(min(a,c),b,max(a,c))])
            phi = np.radians(angle_map[(min(b,d),c,max(b,d))])
            u = l*np.cos(theta); v = -r*np.cos(phi)
            common = (m+v-u)**2 + (l*np.sin(theta))**2 + (r*np.sin(phi))**2
            coupling = 2*l*r*np.sin(theta)*np.sin(phi)
            cis_targets.append(np.sqrt(max(0.,common-coupling)))
            trans_targets.append(np.sqrt(max(0.,common+coupling)))
        self.cis_end_targets = np.array(cis_targets)
        self.trans_end_targets = np.array(trans_targets)

    def reset_frame(self, coordinates, volumes, omegas, twists):
        self.original = np.array(coordinates,dtype=float,copy=True)
        self.cached_x = None
        n = len(self.topology.centres)
        self.volume_targets[:n] = np.where(
            self.topology.pseudo,np.sign(volumes),self.topology.signs)*self.chiral_magnitudes
        cis = (np.abs(omegas)<=30) | (twists & self.topology.peptide_pro & (np.abs(omegas)<90))
        self.orientation_targets[:] = np.where(cis,1.,-1.)
        if len(cis):
            self.targets[-len(cis):] = np.where(cis,self.cis_end_targets,self.trans_end_targets)
