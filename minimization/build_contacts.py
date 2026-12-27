"""Build preventive overlap contacts from an already captured Probe2 output."""
from pathlib import Path
import argparse,json,math

def main():
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);a=ap.parse_args()
    atoms=json.loads((a.folder/'atoms.json').read_text());labels={v['label']:v for v in atoms}
    pairs={};hb=set()
    for line in (a.folder/'probe_condensed.txt').read_text().splitlines():
        sp=line.split(':')
        if len(sp)<12:continue
        typ=sp[2];key=tuple(sorted((sp[3],sp[4])))
        if typ=='hb':hb.add(key);continue
        if typ not in ('bo','so'):continue
        gap=float(sp[7])
        if key in pairs and pairs[key]['probe_overlap']<=gap:continue
        x=labels.get(sp[3]);y=labels.get(sp[4])
        if x is None or y is None:continue
        d=math.dist(x['xyz'],y['xyz'])
        pairs[key]=dict(a=x['index'],b=y['index'],a_label=x['label'],b_label=y['label'],
            a_parent_source=x['parent_source_index'],b_parent_source=y['parent_source_index'],
            radius_sum=x['radius']+y['radius'],distance=d,center_overlap=d-x['radius']-y['radius'],
            probe_overlap=gap,type=typ)
    contacts=sorted((v for k,v in pairs.items() if k not in hb),key=lambda v:v['probe_overlap'])
    (a.folder/'contacts.json').write_text(json.dumps(contacts,indent=2)+'\n')
    heavy=[v for v in atoms if v['element'] not in ('H','D')]
    input_xyz={}
    for i,line in enumerate((a.folder/'normalised.heavy.pdb').read_text().splitlines()):
        if line.startswith(('ATOM  ','HETATM')):
            input_xyz[len(input_xyz)]=[float(line[30:38]),float(line[38:46]),float(line[46:54])]
    deltas=[math.dist(v['xyz'],input_xyz[v['source_index']]) for v in heavy if v['source_index'] is not None]
    data=dict(n_contacts=len(contacts),n_above0p4=sum(v['probe_overlap']<=-.4 for v in contacts),
        heavy_count=len(heavy),heavy_mapped=len(deltas),max_heavy_delta=max(deltas),rms_heavy_delta=(sum(d*d for d in deltas)/len(deltas))**.5)
    (a.folder/'contact_summary.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))

if __name__=='__main__':main()
