import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from scripts.process_input import Proteins, resolve_mutation_snp

df = pd.read_csv(os.path.join("data", "M305.csv"))
target_pdbs = ['1eaw', '1dvf', '3ngb', '3bdy', '3be1', '3lzf']
subset = df[df['pdb'].str.lower().isin(target_pdbs)].copy()
print(f"Total rows in target 6 complexes: {len(subset)}")

audit_rows = []
for idx, row in subset.iterrows():
    pdb = row['pdb'].lower()
    pdb_file = os.path.join('data', f"{pdb.upper()}.pdb")
    partners = row['partners(A_B)']
    prot = Proteins(pdb_file, partners)
    mut_str = row['mutation']
    snps = mut_str.split(',')
    for snp in snps:
        snp = snp.strip()
        if not snp: continue
        orig_aa = snp[0]
        chain_id = snp[1]
        mut_aa = snp[-1]
        raw_num = snp[2:-1]
        
        chain_dict = prot.complex[chain_id]
        mut_index, resolved_mut_aa, resolved_ori_aa, icode = resolve_mutation_snp(snp, chain_dict)
        
        seq = chain_dict.get('sequence', '')
        seq_index = chain_dict.get('seq_index', [])
        raw_res = chain_dict.get('raw_residues', [])
        
        # Test baseline/standard match:
        std_match = False
        try:
            r_int = int(raw_num)
            if r_int in seq_index and seq[seq_index.index(r_int)] == orig_aa:
                std_match = True
        except:
            pass
            
        method = "Standard PDB Coordinate ID"
        if not std_match:
            if icode:
                method = "Sequential Index -> Raw Chain with Chothia Insertion Code"
                reason = f"Chothia insertion code '{icode}' in CDR loop; sequential index maps to coordinate {mut_index}{icode}"
            else:
                method = "Sequential Index -> Raw Chain Residue Alignment"
                reason = f"Sequential index {raw_num} maps to coordinate {mut_index} via raw residue sequence"
        else:
            reason = "Standard coordinate ID match"

        # Lookup residue in chain to verify identity
        if icode and raw_res:
            # find matching (mut_index, icode) in raw_res
            matching = [aa for (num, c_icode, aa) in raw_res if num == mut_index and c_icode == icode]
            mapped_aa = matching[0] if matching else '?'
        elif mut_index in seq_index:
            mapped_aa = seq[seq_index.index(mut_index)]
        else:
            mapped_aa = '?'

        audit_rows.append({
            'complex': pdb,
            'chain': chain_id,
            'mutation': snp,
            'original_residue': orig_aa,
            'raw_num': raw_num,
            'mapped_pdb_res_id': f"{mut_index}{icode.strip() if icode else ''}",
            'mapped_residue': mapped_aa,
            'method': method,
            'identity_check': 'PASS' if mapped_aa == orig_aa else 'FAIL',
            'repaired': not std_match,
            'reason': reason
        })

audit_df = pd.DataFrame(audit_rows)
repaired_df = audit_df[audit_df['repaired']].reset_index(drop=True)
print(f"Total non-standard/repaired mutations: {len(repaired_df)}")
print(repaired_df[['complex', 'chain', 'mutation', 'original_residue', 'mapped_pdb_res_id', 'identity_check', 'method', 'reason']].to_string())

repaired_df.to_csv("data/audit_22_repaired_records.csv", index=False)
