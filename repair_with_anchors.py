"""Second-pass mutation repair using verified records as numbering anchors."""
from __future__ import annotations
import argparse, glob, os, re
from collections import Counter, defaultdict
from pathlib import Path
import pandas as pd
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser

MUT_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(\d+)([A-Z]?)([A-Z])$")

def aa(name): return protein_letters_3to1.get(name.title(), "X")

def load_chains(path):
    st = PDBParser(QUIET=True).get_structure("anchor", path)[0]
    out = {}
    for c in st:
        out[str(c.id)] = [(int(r.id[1]), str(r.id[2]).strip(), aa(r.resname)) for r in c if r.id[0] == " " and aa(r.resname) != "X"]
    return out

def parse(tok):
    m = MUT_RE.fullmatch(tok.strip())
    if not m: return None
    o, ch, p, ic, n = m.groups()
    return o, ch, int(p), ic, n

def fmt(o, ch, p, ic, n): return f"{o}{ch}{p}{ic}{n}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--first-pass", required=True)
    ap.add_argument("--first-audit", required=True)
    ap.add_argument("--structures", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit", required=True)
    a = ap.parse_args()
    src = pd.read_csv(a.source)
    first = pd.read_csv(a.first_pass)
    paths = {Path(p).stem.lower(): p for p in glob.glob(os.path.join(a.structures, "**", "*.pdb"), recursive=True)}
    chains = {}
    for p, f in paths.items():
        try: chains[p] = load_chains(f)
        except Exception: pass

    first_audit = pd.read_csv(a.first_audit)
    # Infer robust per-PDB/per-chain numbering offsets from first-pass repairs.
    offsets = defaultdict(Counter)
    for _, r in first_audit.iterrows():
        if str(r.get("status", "")) != "repaired": continue
        for old, new in zip(str(r.mutation).split(","), str(r.repaired_mutation).split(",")):
            po, pn = parse(old), parse(new)
            if po and pn and po[1] == pn[1] and po[2] != pn[2]:
                offsets[(str(r.pdb).lower(), po[1])][pn[2] - po[2]] += 1

    repaired = []
    audit = []
    for idx, r in src.iterrows():
        pdb = str(r.pdb).lower(); toks = [] ; statuses=[]; ok=True; detail=""
        try:
            for tok in str(r.mutation).split(','):
                q = parse(tok)
                if not q: raise ValueError(f"malformed:{tok}")
                o,ch,pos,ic,n = q
                rs = chains[pdb][ch]
                by = {(x[0],x[1]):x[2] for x in rs}
                if by.get((pos,ic)) == o:
                    toks.append(fmt(o,ch,pos,ic,n)); statuses.append("exact"); continue
                opts = offsets.get((pdb,ch), Counter())
                chosen = None
                for off,_count in opts.most_common():
                    cand = pos + off
                    if by.get((cand,ic)) == o:
                        chosen = cand; break
                if chosen is None: raise ValueError(f"unresolved:{tok}")
                toks.append(fmt(o,ch,chosen,ic,n)); statuses.append("anchor_offset")
            out = r.copy(); out["original_mutation"] = r.mutation; out["mutation"] = ",".join(toks); out["mapping_status"] = "+".join(statuses); repaired.append(out)
            audit.append({"row":idx,"pdb":pdb,"mutation":r.mutation,"repaired_mutation":out.mutation,"status":"repaired","detail":out.mapping_status})
        except Exception as exc:
            audit.append({"row":idx,"pdb":pdb,"mutation":r.mutation,"status":"unresolved","detail":str(exc)})
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(repaired).to_csv(a.output,index=False)
    pd.DataFrame(audit).to_csv(a.audit,index=False)
    print(f"Input records: {len(src)}")
    print(f"Anchor-repaired/mappable records: {len(repaired)}")
    print(f"Still unresolved: {len(src)-len(repaired)}")
    print(f"Wrote: {a.output}")
    print(f"Audit: {a.audit}")

if __name__ == "__main__": main()
