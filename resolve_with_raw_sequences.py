"""Resolve ambiguous mutation mappings using raw SKEMPI/AB-Bind WT sequences."""
from __future__ import annotations
import argparse, glob, os, re
from pathlib import Path
import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser

MUT_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(\d+)([A-Z]?)([A-Z])$")
def aa(x): return protein_letters_3to1.get(x.title(), "X")
def parse(x):
    m=MUT_RE.fullmatch(str(x).strip().replace(' ','')); return None if not m else (m.group(1),m.group(2),int(m.group(3)),m.group(4),m.group(5))
def norm(x): return ','.join(str(x).upper().replace(':','').replace(' ','').split(','))
def fmt(q,p): return f'{q[0]}{q[1]}{p}{q[3]}{q[4]}'
def pdb_chains(path):
    st=PDBParser(QUIET=True).get_structure('rawseq',path)[0]; out={}
    for c in st: out[str(c.id)]=[(int(r.id[1]),str(r.id[2]).strip(),aa(r.resname)) for r in c if r.id[0]==' ' and aa(r.resname)!='X']
    return out
def clean_seq(x):
    return re.sub(r'[^A-Z]','',str(x).upper())
def map_alignment(src,pdb):
    src=clean_seq(src); pdb=clean_seq(pdb)
    if not src or not pdb: return {}
    al=PairwiseAligner(); al.mode='global'; a=al.align(src,pdb)[0]; mp={}
    for (s0,s1),(p0,p1) in zip(a.aligned[0],a.aligned[1]):
        for i in range(s1-s0): mp[s0+i]=p0+i
    return mp
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source',required=True); ap.add_argument('--first-pass',required=True); ap.add_argument('--first-audit',required=True); ap.add_argument('--structures',required=True); ap.add_argument('--raw',required=True); ap.add_argument('--output',required=True); ap.add_argument('--audit',required=True); a=ap.parse_args()
    src=pd.read_csv(a.source); prev=pd.read_csv(a.first_pass); aud=pd.read_csv(a.first_audit)
    # Raw sequence lookup: (pdb, normalized mutation) -> [(seq1, seq2, side)]
    raw={}
    for f in glob.glob(os.path.join(a.raw,'**','*.csv'),recursive=True):
        try:
            if 'skempi' in f.lower():
                d=pd.read_csv(f,sep=';',encoding='latin1')
                for _,r in d.iterrows():
                    protein=str(r.get('Protein','')); pdb=protein.split('_')[0].lower(); muts=[r.get('Mutation(s)_cleaned',''),r.get('Mutation(s)_PDB','')]
                    for m in muts:
                        if pd.notna(m): raw.setdefault((pdb,norm(m)),[]).append((clean_seq(r.get('Protein 1','')),clean_seq(r.get('Protein 2',''))))
            elif 'ab_bind' in f.lower():
                d=pd.read_csv(f,encoding='latin1')
                for _,r in d.iterrows():
                    pdb=str(r.get('#PDB','')).split('_')[0].lower(); m=r.get('Mutation','')
                    if pd.notna(m): raw.setdefault((pdb,norm(m)),[]).append((clean_seq(r.get('Protein-1','')),clean_seq(r.get('Protein-2',''))))
        except Exception: pass
    paths={Path(p).stem.lower():p for p in glob.glob(os.path.join(a.structures,'**','*.pdb'),recursive=True)}; chains={}
    for p,f in paths.items():
        try: chains[p]=pdb_chains(f)
        except Exception: pass
    prev_by_key={}
    audit_prev=pd.read_csv(a.first_audit)
    # The normalized dataset has a stable `key` column; use it to carry forward
    # all earlier repairs even when the mutation string was rewritten.
    if 'key' in prev.columns:
        prev_repaired_by_key={str(r.key):r for _,r in prev.iterrows()}
        for _,r in src.iterrows():
            if str(r.key) in prev_repaired_by_key:
                prev_by_key[(str(r.pdb).lower(),str(r.mutation))]=prev_repaired_by_key[str(r.key)]
    else:
        prev_repaired_by_key={(str(r.pdb).lower(),str(r.mutation)):r for _,r in prev.iterrows()}
    for _,ar in audit_prev.iterrows():
        if str(ar.get('status',''))!='repaired': continue
        repaired_key=(str(ar.pdb).lower(),str(ar.repaired_mutation))
        if repaired_key in prev_repaired_by_key:
            prev_by_key[(str(ar.pdb).lower(),str(ar.mutation))]=prev_repaired_by_key[repaired_key]
    repaired=[]; outaudit=[]
    for i,r in src.iterrows():
        key=(str(r.pdb).lower(),str(r.mutation))
        if key in prev_by_key: repaired.append(prev_by_key[key]); continue
        pdb=str(r.pdb).lower(); hit=raw.get((pdb,norm(r.mutation)),[]); fixed=[]; statuses=[]
        try:
            if not hit: raise ValueError('raw_sequence_not_found')
            partners=str(r.partners).split('_'); left=set(partners[0]);
            for tok in str(r.mutation).split(','):
                q=parse(tok); ch=q[1]; rs=chains[pdb][ch]; pdbseq=''.join(x[2] for x in rs)
                side=0 if ch in left else 1; candidates=[]
                for s1,s2 in hit:
                    seq=(s1,s2)[side]; mp=map_alignment(seq,pdbseq)
                    # Try the source positional index, then nearby source positions with same WT amino acid.
                    for sp in [q[2]-1]+[j for j,c in enumerate(seq) if c==q[0] and abs(j+1-q[2])<=30]:
                        if sp not in mp: continue
                        pp=mp[sp]
                        if 0<=pp<len(rs) and rs[pp][2]==q[0]: candidates.append(rs[pp][0])
                candidates=sorted(set(candidates))
                if len(candidates)!=1: raise ValueError(f'raw_sequence_ambiguous:{tok}:candidates={len(candidates)}')
                fixed.append(fmt(q,candidates[0])); statuses.append('raw_sequence_alignment')
            z=r.copy(); z['mutation']=','.join(fixed); z['mapping_status']='+'.join(statuses); repaired.append(z); outaudit.append({'row':i,'pdb':pdb,'mutation':r.mutation,'repaired_mutation':z.mutation,'status':'repaired','detail':z.mapping_status})
        except Exception as exc: outaudit.append({'row':i,'pdb':pdb,'mutation':r.mutation,'status':'unresolved','detail':str(exc)})
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(repaired).to_csv(a.output,index=False); pd.DataFrame(outaudit).to_csv(a.audit,index=False)
    print(f'Input records: {len(src)}'); print(f'Raw-sequence repaired/mappable records: {len(repaired)}'); print(f'Still unresolved: {len(src)-len(repaired)}'); print(f'Wrote: {a.output}'); print(f'Audit: {a.audit}')
if __name__=='__main__': main()
