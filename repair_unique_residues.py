"""Conservative final repair: use a global chain match only when unique."""
from __future__ import annotations
import argparse, glob, os, re
from pathlib import Path
import pandas as pd
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser

MUT_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(\d+)([A-Z]?)([A-Z])$")
def aa(x): return protein_letters_3to1.get(x.title(), "X")
def parse(x):
    m=MUT_RE.fullmatch(x.strip())
    return None if not m else (*m.groups()[:2],int(m.group(3)),m.group(4),m.group(5))
def fmt(q,p): return f"{q[0]}{q[1]}{p}{q[3]}{q[4]}"
def load(path):
    st=PDBParser(QUIET=True).get_structure('unique',path)[0]; out={}
    for c in st:
        out[str(c.id)]=[(int(r.id[1]),str(r.id[2]).strip(),aa(r.resname)) for r in c if r.id[0]==' ' and aa(r.resname)!='X']
    return out
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source',required=True); ap.add_argument('--first-pass',required=True); ap.add_argument('--first-audit',required=True); ap.add_argument('--structures',required=True); ap.add_argument('--output',required=True); ap.add_argument('--audit',required=True); a=ap.parse_args()
    src=pd.read_csv(a.source); prev=pd.read_csv(a.first_pass); paths={Path(p).stem.lower():p for p in glob.glob(os.path.join(a.structures,'**','*.pdb'),recursive=True)}; chains={}
    for p,f in paths.items():
        try: chains[p]=load(f)
        except Exception: pass
    audit_prev=pd.read_csv(a.first_audit)
    prev_by_key={}
    for _,r in prev.iterrows():
        prev_by_key[(str(r.pdb).lower(),str(r.mutation))]=r
    good={}
    for _,a0 in audit_prev.iterrows():
        if str(a0.get('status',''))=='repaired':
            key=(str(a0.pdb).lower(),str(a0.mutation))
            repaired_key=(str(a0.pdb).lower(),str(a0.repaired_mutation))
            if repaired_key in prev_by_key:
                good[key]=prev_by_key[repaired_key]
    repaired=[]; audit=[]
    for i,r in src.iterrows():
        key=(str(r.pdb).lower(),str(r.mutation))
        if key in good:
            repaired.append(good[key]); continue
        pdb=str(r.pdb).lower(); toks=[]; statuses=[]
        try:
            for tok in str(r.mutation).split(','):
                q=parse(tok); rs=chains[pdb][q[1]]; cand=[n for n,ic,x in rs if x==q[0]]
                if len(cand)!=1: raise ValueError(f"ambiguous_or_missing:{tok}:candidates={len(cand)}")
                toks.append(fmt(q,cand[0])); statuses.append('unique_chain_match')
            out=r.copy(); out['mutation']=','.join(toks); out['mapping_status']='+'.join(statuses); repaired.append(out); audit.append({'row':i,'pdb':pdb,'mutation':r.mutation,'repaired_mutation':out.mutation,'status':'repaired','detail':out.mapping_status})
        except Exception as exc: audit.append({'row':i,'pdb':pdb,'mutation':r.mutation,'status':'unresolved','detail':str(exc)})
    Path(a.output).parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(repaired).to_csv(a.output,index=False); pd.DataFrame(audit).to_csv(a.audit,index=False)
    print(f'Input records: {len(src)}'); print(f'Uniquely repaired/mappable records: {len(repaired)}'); print(f'Still unresolved: {len(src)-len(repaired)}'); print(f'Wrote: {a.output}'); print(f'Audit: {a.audit}')
if __name__=='__main__': main()
