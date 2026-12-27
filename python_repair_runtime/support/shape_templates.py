"""Ideal local chiral and peptide fragments for the correction context.

This changes the geometry objective: it is not identical to the existing
scalar bond/angle/volume penalties. No native/reference coordinates are used.
Frame-dependent pseudo signs and peptide classes must be refreshed explicitly.
"""
from collections import OrderedDict,Counter
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from pattern_repair import template,ROOT

FAMILY_NAMES={0:'tetrahedron',1:'peptide_with_carbonyl',2:'aromatic_sidechain',3:'angle_triangle'}


def refresh_shape_targets(groups,problem,topology):
    """Refresh only per-frame pseudo signs and peptide classes in-place.

    Pair/angle magnitudes and atom topology must match the cached construction.
    Native code must read the current templates, not a stale copied buffer.
    """
    n=len(topology.centres);signs=np.sign(problem.volume_targets[:n])
    if np.any(signs==0):raise ValueError('Zero pseudochiral input sign cannot define an ideal tetrahedron')
    tetra=groups['templates'][:12*n].reshape(n,4,3)
    tetra[:]=groups['tetra_positive_templates'].reshape(n,4,3)
    tetra[:,:,2]*=signs[:,None]
    bodies=groups['peptide_body_indices'];count=len(bodies)
    if count!=len(topology.peptides):raise ValueError('Peptide topology changed')
    if count:
        start=int(groups['rowptr'][bodies[0]]);stop=int(groups['rowptr'][bodies[-1]+1])
        if stop-start!=15*count:raise ValueError('Unexpected cached peptide body layout')
        groups['templates'][start:stop].reshape(count,15)[:]=np.where(
            (problem.orientation_targets[:count]>0)[:,None],
            groups['peptide_cis_templates'],groups['peptide_trans_templates'])
    return groups


def _center(points):
    points=np.asarray(points,dtype=np.float64)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('Invalid local shape coordinates')
    return points-points.mean(axis=0)


def _pair_lookup(problem):
    out={}
    for pair,value in zip(problem.pairs,problem.targets):
        key=tuple(sorted(map(int,pair)));value=float(value)
        if not np.isfinite(value)or value<=0:raise ValueError('Invalid target distance '+str(key))
        if key in out and abs(out[key]-value)>1e-7:
            raise ValueError('Conflicting target distances '+str(key))
        out[key]=value
    return out


def _get_distance(lookup,a,b):
    key=tuple(sorted((int(a),int(b))))
    try:return lookup[key]
    except KeyError:raise ValueError('Missing required body target distance '+str(key))from None


def _triangle(d01,d02,d12):
    x=(d01*d01+d02*d02-d12*d12)/(2*d01)
    y2=d02*d02-x*x
    if y2<=1e-12:raise ValueError('Degenerate or impossible ideal triangle')
    return np.array([[0.,0.,0.],[d01,0.,0.],[x,np.sqrt(y2),0.]])


def _tetrahedron(ids,lookup):
    distances={(i,j):_get_distance(lookup,ids[i],ids[j])for i,j in combinations(range(4),2)}
    points=np.zeros((4,3));points[:3]=_triangle(distances[0,1],distances[0,2],distances[1,2])
    x=(distances[0,1]**2+distances[0,3]**2-distances[1,3]**2)/(2*distances[0,1])
    y=(distances[0,2]**2+distances[0,3]**2-distances[2,3]**2-2*points[2,0]*x)/(2*points[2,1])
    z2=distances[0,3]**2-x*x-y*y
    if z2<=1e-12:raise ValueError('Degenerate or impossible ideal tetrahedron '+str(ids))
    points[3]=[x,y,np.sqrt(z2)]
    return points


def _volume(points):
    return float(np.dot(points[1]-points[0],np.cross(points[2]-points[0],points[3]-points[0])))


def _omega(points):
    axis=points[2]-points[1];axis/=np.linalg.norm(axis)
    left=points[0]-points[1];right=points[3]-points[2]
    left-=np.dot(left,axis)*axis;right-=np.dot(right,axis)*axis
    return float(np.degrees(np.arctan2(np.dot(np.cross(axis,left),right),np.dot(left,right))))


def build_shape_groups(model,problem,topology,include_angles=False):
    """Return flat centred templates, selected DOFs and explicit refresh data.

    Families are integer codes in FAMILY_NAMES. Tetrahedral templates occur
    first (12 DOFs each), followed by five-atom peptides (15 DOFs each), then
    aromatic sidechains, then optional uncovered angle triangles. The returned
    positive tetrahedra and both peptide classes permit inexpensive frame
    refresh without redoing dictionary construction.
    """
    n_atoms=len(model.xyz)
    if not np.array_equal(problem.mobile,np.arange(n_atoms)):
        raise ValueError('Shape groups currently require all atoms mobile in original order')
    lookup=_pair_lookup(problem)
    angles={(min(int(a),int(c)),int(b),max(int(a),int(c))):float(value)
            for(a,b,c),value in zip(topology.angle_triples,problem.reference_angles)}
    residues=OrderedDict()
    for i,label in enumerate(model.labels):residues.setdefault(label[:3],(label[3],{}))[1][label[4]]=i
    rows=[];points=[];families=[];stiffness=[];body_sets=[]
    metadata=[];tetra_positive=[];tetra_volumes=[];volume_deviations=[]

    def add(ids,coords,family,weight=np.inf,info=None):
        ids=np.asarray(ids,dtype=np.int64)
        if len(set(map(int,ids)))!=len(ids):raise ValueError('Repeated atom in rigid body')
        row=len(rows);rows.append(ids);points.append(_center(coords));families.append(family);stiffness.append(weight)
        body_sets.append(frozenset(map(int,ids)));metadata.append(info or {})
        return row

    for i,ids in enumerate(topology.centres):
        p=_tetrahedron(ids,lookup);positive=_center(p);target=float(problem.volume_targets[i])
        sign=float(np.sign(target))
        if sign==0:raise ValueError('Zero pseudochiral input sign cannot define a nonzero ideal tetrahedron: '+str(topology.centre_labels[i]))
        volume=_volume(p);tetra_positive.append(positive.ravel());tetra_volumes.append(volume)
        volume_deviations.append(abs(volume-abs(target)))
        p[:,2]*=sign
        add(ids,p,0,info=dict(topology_centre=i,label=topology.centre_labels[i],target_sign=int(sign)))

    peptide_cis=[];peptide_trans=[];peptide_indices=[];peptide_atom_groups=[];max_pair_error=0.;max_omega_error=0.
    carbonyl_angle_discrepancies=[]
    for i,ids in enumerate(topology.peptides):
        a,b,c,d=map(int,ids)
        try:oxygen=residues[model.labels[b][:3]][1]['O']
        except KeyError:raise ValueError('Peptide carbonyl O atom missing')from None
        l,m,r=(_get_distance(lookup,*pair)for pair in ((a,b),(b,c),(c,d)))
        def theta(u,v,w):
            key=(min(u,w),v,max(u,w))
            if key not in angles or not np.isfinite(angles[key]):raise ValueError('Missing ideal angle '+str(key))
            return np.radians(angles[key])
        theta_C=theta(a,b,c);theta_N=theta(b,c,d);theta_O=theta(a,b,oxygen)
        carbonyl=_get_distance(lookup,b,oxygen)
        if min(abs(np.sin(theta_C)),abs(np.sin(theta_N)))<1e-8:raise ValueError('Degenerate peptide angle')
        variants=[]
        for cis in (True,False):
            p=np.array([[l*np.cos(theta_C),l*np.sin(theta_C),0.],
                        [0.,0.,0.],[m,0.,0.],
                        [m-r*np.cos(theta_N),(1. if cis else -1.)*r*np.sin(theta_N),0.],
                        [carbonyl*np.cos(theta_C+theta_O),carbonyl*np.sin(theta_C+theta_O),0.]])
            om=_omega(p[:4]);expected=0. if cis else 180.
            error=abs(abs(om)-expected);max_omega_error=max(max_omega_error,error)
            if error>1e-6:raise ValueError('Peptide template has wrong cis/trans class')
            variants.append(_center(p))
        is_cis=bool(problem.orientation_targets[i]>0)
        selected=variants[0 if is_cis else 1]
        for j,k in combinations(range(4),2):
            want=_get_distance(lookup,int(ids[j]),int(ids[k]))
            error=abs(np.linalg.norm(selected[j]-selected[k])-want);max_pair_error=max(max_pair_error,error)
            if error>1e-6:raise ValueError('Peptide target distances disagree with selected class: '+str((i,j,k,error)))
        oxygen_N=theta(oxygen,b,c)
        actual=np.arccos(np.clip(np.dot(selected[4]-selected[1],selected[2]-selected[1])/(carbonyl*m),-1.,1.))
        carbonyl_angle_discrepancies.append(abs(np.degrees(actual-oxygen_N)))
        all_ids=np.r_[ids,oxygen]
        peptide_indices.append(add(all_ids,selected,1,info=dict(topology_peptide=i,cis=is_cis)))
        peptide_atom_groups.append(all_ids)
        peptide_cis.append(variants[0].ravel());peptide_trans.append(variants[1].ravel())

    aromatic_count=Counter();optional_trp=(ROOT/'monomers/t/TRP.cif').is_file()
    for key,(name,atoms)in residues.items():
        if name not in {'PHE','TYR','HIS'}and not(name=='TRP'and optional_trp):continue
        ideal=template(name)
        names=[atom for atom in atoms if atom not in {'N','CA','C','O','OXT'}]
        missing=set(names)-ideal.keys()
        if missing:raise ValueError('Aromatic dictionary missing '+str((name,sorted(missing))))
        add([atoms[n]for n in names],[ideal[n]for n in names],2,info=dict(residue=key,resname=name,atom_names=names))
        aromatic_count[name]+=1

    # GLY has no CA tetrahedral body. Without this triangle two adjacent
    # peptide bodies share only CA and do not constrain its N-CA-C angle.
    # The final carbonyl of each chain is absent from a peptide/O body.
    mandatory_gly=0;mandatory_terminal=0
    peptide_carbonyls=set(map(int,topology.peptides[:,1]))
    for key,(name,atoms)in residues.items():
        groups=[]
        if name=='GLY':groups.append(('mandatory_gly_backbone',[atoms['N'],atoms['CA'],atoms['C']]))
        if atoms['C']not in peptide_carbonyls:
            if 'O'not in atoms:raise ValueError('Terminal carbonyl O is missing')
            groups.append(('mandatory_terminal_carbonyl',[atoms['CA'],atoms['C'],atoms['O']]))
        for role,ids in groups:
            a,b,c=ids
            coords=_triangle(_get_distance(lookup,a,b),_get_distance(lookup,a,c),_get_distance(lookup,b,c))
            add(ids,coords,3,np.inf,info=dict(residue=key,role=role))
            if role=='mandatory_gly_backbone':mandatory_gly+=1
            else:mandatory_terminal+=1

    disabled_angles=0;uncovered_angles=0
    if include_angles:
        # Fast atom-to-body membership avoids scanning all ~4k groups per angle.
        memberships=[set()for _ in range(n_atoms)]
        for row,ids in enumerate(rows):
            for atom in ids:memberships[int(atom)].add(row)
        nb=len(topology.bonds)
        for i,ids in enumerate(topology.angle_triples):
            if not np.isfinite(problem.pair_sigmas[nb+i]):disabled_angles+=1;continue
            a,b,c=map(int,ids)
            if memberships[a]&memberships[b]&memberships[c]:continue
            # Coordinate order a,b,c with b as the angle centre.
            coords=_triangle(_get_distance(lookup,a,b),_get_distance(lookup,a,c),_get_distance(lookup,b,c))
            add(ids,coords,3,2500.,info=dict(topology_angle=i));uncovered_angles+=1

    widths=np.array([len(ids)*3 for ids in rows],dtype=np.int64)
    rowptr=np.r_[0,widths.cumsum()].astype(np.int64)
    cols=np.concatenate([(ids[:,None]*3+np.arange(3)).ravel()for ids in rows]).astype(np.int64)
    flat=np.concatenate([p.ravel()for p in points]).astype(np.float64)
    return dict(rowptr=rowptr,cols=cols,templates=flat,stiffness=np.asarray(stiffness,dtype=np.float64),
        families=np.asarray(families,dtype=np.int64),family_names=FAMILY_NAMES,
        tetra_body_indices=np.arange(len(topology.centres),dtype=np.int64),
        tetra_topology_indices=np.arange(len(topology.centres),dtype=np.int64),
        tetra_positive_templates=np.asarray(tetra_positive,dtype=np.float64).reshape(-1,12),
        peptide_body_indices=np.asarray(peptide_indices,dtype=np.int64),
        peptide_atom_groups=np.asarray(peptide_atom_groups,dtype=np.int64).reshape(-1,5),
        peptide_cis_templates=np.asarray(peptide_cis,dtype=np.float64).reshape(-1,15),
        peptide_trans_templates=np.asarray(peptide_trans,dtype=np.float64).reshape(-1,15),
        body_metadata=metadata,
        report=dict(body_count=len(rows),family_counts={FAMILY_NAMES[i]:int(sum(np.asarray(families)==i))for i in FAMILY_NAMES},
            tetra_volume_min_A3=float(np.min(tetra_volumes)),tetra_volume_max_A3=float(np.max(tetra_volumes)),
            max_tetra_volume_target_deviation_A3=float(np.max(volume_deviations)),
            max_peptide_target_pair_error_A=float(max_pair_error),max_peptide_omega_error_deg=float(max_omega_error),
            max_carbonyl_link_angle_discrepancy_deg=float(np.max(carbonyl_angle_discrepancies,initial=0.)),
            aromatic_counts=dict(aromatic_count),optional_TRP_template_available=optional_trp,
            mandatory_gly_backbone_triangles=mandatory_gly,mandatory_terminal_carbonyl_triangles=mandatory_terminal,
            uncovered_angle_triangles=uncovered_angles,explicitly_disabled_SS_angles=disabled_angles,
            changed_objective=True,reference_used=False,requires_per_frame_sign_and_class_refresh=True))
