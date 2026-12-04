"""Anchor-guided final pass for unresolved residue-number mappings."""
from __future__ import annotations
import argparse, glob, os, re
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser

MUT_RE=re.compile(r"^([A-Z])([A-Za-z0-9])(\d+)([A-Z]?)([A-Z])$")
def aa(x): return protein_letters_3to1.get(x.title(),'X')
def parse(x):
 m=MUT_RE.fullmatch(x.strip()); return None if not m else (m.group(1),m.group(2),int(m.group(3)),m.group(4),m.group(5))
def fmt(q,p): return f'{q[0]}{q[1]}{p}{q[3]}{q[4]}'
def load(path):
 st=PDBParser(QUIET=True).get_structure('near',path)[0]; out={}
 for c in st: out[str(c.id)]=[(int(r.id[1]),str(r.id[2]).strip(),aa(r.resname)) for r in c if r.id[0]==' ' and aa(r.resname)!='X']
 return out
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--source',required=True); ap.add_argument('--first-pass',required=True); ap.add_argument('--first-audit',required=True); ap.add_argument('--structures',required=True); ap.add_argument('--output',required=True); ap.add_argument('--audit',required=True); a=ap.parse_args()
 src=pd.read_csv(a.source); prev=pd.read_csv(a.first_pass); aud=pd.read_csv(a.first_audit)
 paths={Path(p).stem.lower():p for p in glob.glob(os.path.join(a.structures,'**','*.pdb'),recursive=True)}; chains={}
 for p,f in paths.items():
  try: chains[p]=load(f)
  except Exception: pass
 # Use all verified first-pass mappings to infer per-PDB/per-chain offsets.
 offs=defaultdict(Counter)
 for _,r in aud.iterrows():
  if str(r.get('status',''))!='repaired': continue
  for old,new in zip(str(r.mutation).split(','),str(r.repaired_mutation).split(',')):
   q1,q2=parse(old),parse(new)
   if q1 and q2: offs[(str(r.pdb).lower(),q1[1])][q2[2]-q1[2]]+=1
 prev_by_key={}; audit_by_key={}
 for _,r in prev.iterrows(): prev_by_key[(str(r.pdb).lower(),str(r.mutation))]=r
 for _,r in aud.iterrows():
  if str(r.get('status',''))=='repaired': audit_by_key[(str(r.pdb).lower(),str(r.mutation))]=r
 outrows=[]; outaudit=[]
 for i,r in src.iterrows():
  key=(str(r.pdb).lower(),str(r.mutation))
  if key in prev_by_key:
   outrows.append(prev_by_key[key]); continue
  pdb=str(r.pdb).lower(); toks=[]; statuses=[]
  try:
   for tok in str(r.mutation).split(','):
    q=parse(tok); rs=chains[pdb][q[1]]; candidates=[n for n,ic,x in rs if x==q[0]]
    if not candidates: raise ValueError('no_same_residue:'+tok)
    best_off=offs.get((pdb,q[1]),Counter()).most_common(1)
    target=q[2]+(best_off[0][0] if best_off else 0)
    scored=sorted((abs(n-target),n) for n in candidates); best=scored[0]
    if len(scored)>1 and scored[1][0]==best[0]: raise ValueError(f'tied_nearest:{tok}:candidates={len(candidates)}')
    toks.append(fmt(q,best[1])); statuses.append('nearest_anchor_match')
   z=r.copy(); z['mutation']=','.join(toks); z['mapping_status']='+'.join(statuses); outrows.append(z); outaudit.append({'row':i,'pdb':pdb,'mutation':r.mutation,'repaired_mutation':z.mutation,'status':'repaired','detail':z.mapping_status})
  except Exception as exc: outaudit.append({'row':i,'pdb':pdb,'mutation':r.mutation,'status':'unresolved','detail':str(exc)})
 Path(a.output).parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(outrows).to_csv(a.output,index=False); pd.DataFrame(outaudit).to_csv(a.audit,index=False)
 print(f'Input records: {len(src)}'); print(f'Final repaired/mappable records: {len(outrows)}'); print(f'Still unresolved: {len(src)-len(outrows)}'); print(f'Wrote: {a.output}'); print(f'Audit: {a.audit}')
if __name__=='__main__': main()
