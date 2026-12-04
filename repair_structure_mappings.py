"""Repair mutation-to-PDB numbering mismatches without changing amino-acid labels.

Reads a normalized ABCANN CSV, resolves each mutation against the corresponding
PDB chain using exact numbering, sequential numbering, and a conservative nearby
numbering-offset search, then writes a repaired CSV plus an audit CSV.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from pathlib import Path

import pandas as pd
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser

MUT_RE = re.compile(r"^([A-Z])([A-Za-z0-9])(\d+)([A-Z]?)([A-Z])$")


def one_letter(resname: str) -> str:
    return protein_letters_3to1.get(resname.title(), "X")


def load_chains(pdb_path: str):
    structure = PDBParser(QUIET=True).get_structure("repair", pdb_path)[0]
    chains = {}
    for chain in structure:
        residues = []
        for residue in chain:
            if residue.id[0] != " ":
                continue
            aa = one_letter(residue.resname)
            if aa == "X":
                continue
            residues.append((int(residue.id[1]), str(residue.id[2]).strip(), aa))
        chains[str(chain.id)] = residues
    return chains


def resolve(token: str, residues):
    m = MUT_RE.fullmatch(token.strip())
    if not m:
        return None, "malformed_mutation"
    original, chain, pos_text, icode, mutant = m.groups()
    pos = int(pos_text)
    by_num = {(n, ic): aa for n, ic, aa in residues}
    # Exact PDB numbering, including insertion code.
    if (pos, icode) in by_num and by_num[(pos, icode)] == original:
        return f"{original}{chain}{pos}{icode}{mutant}", "exact"
    # Sequential numbering used by several source records.
    if 1 <= pos <= len(residues) and residues[pos - 1][2] == original:
        n, ic, _ = residues[pos - 1]
        return f"{original}{chain}{n}{ic}{mutant}", "sequential"
    # Conservative numbering-offset repair. Require the nearest matching residue
    # to be no more than 20 positions away and reject ties as ambiguous.
    candidates = [(abs(n - pos), n, ic) for n, ic, aa in residues if aa == original]
    if candidates:
        candidates.sort()
        best = candidates[0]
        tied = [x for x in candidates if x[0] == best[0]]
        if best[0] <= 20 and len(tied) == 1:
            _, n, ic = best
            return f"{original}{chain}{n}{ic}{mutant}", "nearby_offset"
    return None, "residue_mismatch"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--structures", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--audit", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.source)
    pdb_paths = {Path(p).stem.lower(): p for p in glob.glob(os.path.join(args.structures, "**", "*.pdb"), recursive=True)}
    parser_cache = {}
    repaired_rows, audit = [], []

    for idx, row in df.iterrows():
        pdb = str(row["pdb"]).strip().lower()
        partners = str(row["partners"]).strip()
        path = pdb_paths.get(pdb)
        if not path:
            audit.append({"row": idx, "pdb": pdb, "mutation": row.get("mutation", ""), "status": "missing_pdb", "detail": "PDB file not found"})
            continue
        try:
            chains = parser_cache.setdefault(pdb, load_chains(path))
            repaired_tokens, statuses = [], []
            for token in str(row["mutation"]).split(","):
                token = token.strip()
                if not token:
                    continue
                chain = token[1] if len(token) > 1 else ""
                if chain not in chains:
                    raise ValueError(f"missing_chain:{chain}")
                fixed, status = resolve(token, chains[chain])
                if fixed is None:
                    raise ValueError(f"{status}:{token}")
                repaired_tokens.append(fixed)
                statuses.append(status)
            out = row.copy()
            out["mutation"] = ",".join(repaired_tokens)
            out["mapping_status"] = "+".join(statuses)
            repaired_rows.append(out)
            audit.append({"row": idx, "pdb": pdb, "mutation": row["mutation"], "repaired_mutation": out["mutation"], "status": "repaired", "detail": out["mapping_status"]})
        except Exception as exc:
            audit.append({"row": idx, "pdb": pdb, "mutation": row.get("mutation", ""), "status": "unresolved", "detail": str(exc)})

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(repaired_rows).to_csv(args.output, index=False)
    pd.DataFrame(audit).to_csv(args.audit, index=False)
    print(f"Input records: {len(df)}")
    print(f"Repaired/mappable records: {len(repaired_rows)}")
    print(f"Unresolved records: {len(df) - len(repaired_rows)}")
    print(f"Wrote: {args.output}")
    print(f"Audit: {args.audit}")


if __name__ == "__main__":
    main()
