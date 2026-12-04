"""Prepare AB-Bind records for leakage-aware addition to the active training set.

The raw AB-Bind table uses ``chain:mutation`` notation (for example,
``B:D100A``). This script converts it to the model's ``D B 100 A`` encoding,
averages experimental replicates, and excludes M515 test complexes and CATH /
sequence-related complexes before writing candidate rows for feature mapping.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from Bio.Align import PairwiseAligner, substitution_matrices
from Bio.Data.IUPACData import protein_letters_3to1
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa

from scripts.process_input import _load_pdb_structure

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PRE = ROOT / "data" / "preprocessed"
ACTIVE = PRE / "available_train_all_repaired.csv"
RAW_ABBIND = RAW / "ab_bind" / "AB-Bind_experimental_data.csv"
OUT_CANDIDATES = PRE / "ab_bind_train_candidates.csv"
OUT_AUDIT = PRE / "ab_bind_merge_audit.csv"
OUT_SUMMARY = PRE / "ab_bind_merge_summary.json"
AA = set("ACDEFGHIKLMNPQRSTVWY")


def pdb_id(value: object) -> str | None:
    if pd.isna(value):
        return None
    matches = re.findall(r"(?<![A-Za-z0-9])[0-9][A-Za-z0-9]{3}(?![A-Za-z0-9])", str(value).upper())
    return matches[-1].lower() if matches else None


def normalize_mutation(value: object) -> str | None:
    """Convert AB-Bind chain-prefixed substitutions to abCAN notation."""
    if pd.isna(value):
        return None
    output = []
    for token in str(value).replace(" ", "").split(","):
        if ":" in token:
            chain, substitution = token.split(":", 1)
            if len(chain) != 1:
                return None
            match = re.fullmatch(r"([A-Z])(\d+)([A-Za-z]?)([A-Z])", substitution)
            if not match:
                return None
            wt, index, insertion, mutant = match.groups()
            if wt not in AA or mutant not in AA:
                return None
            output.append(f"{wt}{chain}{index}{insertion.upper()}{mutant}")
        else:
            match = re.fullmatch(r"([A-Z])([A-Za-z0-9])(\d+)([A-Za-z]?)([A-Z])", token)
            if not match:
                return None
            wt, chain, index, insertion, mutant = match.groups()
            if wt not in AA or mutant not in AA:
                return None
            output.append(f"{wt}{chain.upper()}{index}{insertion.upper()}{mutant}")
    return ",".join(output) if output else None


def remap_abbind_chains(pdb: str, partners: str, mutation: str) -> tuple[str, str]:
    """Map AB-Bind canonical chain labels onto the deposited 3BN9 chains.

    3BN9's antigen-A complex uses deposited antibody chains E/F, although the
    AB-Bind table labels them L/H. The PDB records and contacts confirm A-E/F.
    """
    if pdb != "3bn9":
        return partners, mutation
    chain_map = {"H": "F", "L": "E"}
    sides = partners.split("_", 1)
    if len(sides) != 2:
        return partners, mutation
    mapped_partners = sides[0] + "_" + "".join(chain_map.get(ch, ch) for ch in sides[1])
    mapped_mutations = []
    for snp in mutation.split(","):
        if len(snp) < 4:
            raise ValueError(f"Invalid normalized mutation: {snp}")
        mapped_mutations.append(snp[0] + chain_map.get(snp[1], snp[1]) + snp[2:])
    return mapped_partners, ",".join(mapped_mutations)


def load_m515_pdbs() -> set[str]:
    """M515 is the union of the published abS1131 and abM1707 components."""
    result: set[str] = set()
    for filename in ("S1131.csv", "M1707.csv"):
        path = RAW / "benchmarks" / filename
        table = pd.read_csv(path, encoding="latin1")
        result.update(x for x in table.iloc[:, 0].map(pdb_id).dropna())
    return result


def load_cath_families() -> dict[str, set[tuple[str, ...]]]:
    path = RAW / "cath" / "cath-domain-list-v4_4_0.txt"
    families: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for line in path.read_text(errors="replace").splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#") or len(fields) < 5:
            continue
        domain = fields[0]
        if len(domain) < 7:
            continue
        families[domain[:4].lower()].add(tuple(fields[1:5]))
    return families


def make_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    return aligner


def chain_sequences(pdb: str, pdb_paths: dict[str, Path], parser: PDBParser) -> dict[str, str]:
    path = pdb_paths.get(pdb)
    if path is None:
        return {}
    structure = _load_pdb_structure(parser, str(path))[0]
    result = {}
    for chain in structure:
        seq = "".join(
            protein_letters_3to1.get(residue.get_resname().title(), "X")
            for residue in chain if is_aa(residue, standard=True)
        )
        if seq:
            result[chain.id] = seq
    return result


def chain_identity(seq_a: str, seq_b: str, aligner: PairwiseAligner) -> float:
    alignment = aligner.align(seq_a, seq_b)[0]
    rows = alignment.indices
    aligned = (rows[0] >= 0) & (rows[1] >= 0)
    identical = sum(seq_a[i] == seq_b[j] for i, j in zip(rows[0][aligned], rows[1][aligned]))
    return identical / max(1, min(len(seq_a), len(seq_b)))


def main() -> None:
    if not ACTIVE.exists() or not RAW_ABBIND.exists():
        raise FileNotFoundError("Active source or AB-Bind CSV is missing")
    raw = pd.read_csv(RAW_ABBIND, encoding="latin1")
    required = {"#PDB", "Partners(A_B)", "Mutation", "ddG(kcal/mol)"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Unexpected AB-Bind columns; missing {sorted(required - set(raw.columns))}")

    frame = pd.DataFrame({
        "pdb": raw["#PDB"].map(pdb_id),
        "partners": raw["Partners(A_B)"].astype(str).str.strip(),
        "mutation": raw["Mutation"].map(normalize_mutation),
        "ddG": pd.to_numeric(raw["ddG(kcal/mol)"], errors="coerce"),
        "source": "AB-Bind",
    })
    frame["raw_row"] = range(len(frame))
    frame["key"] = frame["pdb"] + "|" + frame["mutation"]
    m515 = load_m515_pdbs()
    cath = load_cath_families()
    active = pd.read_csv(ACTIVE)
    active_keys = set(active["pdb"].astype(str).str.lower() + "|" + active["mutation"].astype(str))
    pdb_paths: dict[str, Path] = {}
    for path in (RAW / "structures").rglob("*.pdb"):
        pdb_paths.setdefault(path.stem.lower(), path)

    audit = []
    valid = []
    for row in frame.to_dict("records"):
        reason = None
        if pd.isna(row["pdb"]) or pd.isna(row["partners"]) or pd.isna(row["mutation"]) or pd.isna(row["ddG"]):
            reason = "missing_required_value"
        elif not row["mutation"]:
            reason = "unsupported_mutation_notation"
        if reason:
            audit.append({"pdb": row["pdb"], "mutation": row["mutation"], "raw_row": row["raw_row"], "decision": "excluded", "reason": reason})
        else:
            valid.append(row)

    valid_df = pd.DataFrame(valid)
    grouped = []
    for key, group in valid_df.groupby("key", sort=True):
        partners = sorted(set(group["partners"]))
        if len(partners) != 1:
            audit.append({"pdb": group.iloc[0]["pdb"], "mutation": group.iloc[0]["mutation"], "raw_row": "", "decision": "excluded", "reason": "replicates_disagree_on_partner_chains"})
            continue
        pdb = group.iloc[0]["pdb"]
        original_mutation = group.iloc[0]["mutation"]
        mapped_partners, mapped_mutation = remap_abbind_chains(pdb, partners[0], original_mutation)
        grouped.append({
            "key": f"{pdb}|{mapped_mutation}",
            "pdb": pdb,
            "partners": mapped_partners,
            "mutation": mapped_mutation,
            "ddG": float(group["ddG"].mean()),
            "replicate_count": int(len(group)),
            "source": "AB-Bind",
            "split": "train",
            "is_augmented": False,
            "original_mutation": original_mutation,
            "mapping_status": "pending_feature_mapping",
        })

    candidates = pd.DataFrame(grouped)
    candidate_pdbs = set(candidates["pdb"])
    sequences: dict[str, dict[str, str]] = {}
    parser = PDBParser(QUIET=True)
    aligner = make_aligner()
    test_families: dict[tuple[tuple[str, ...], ...], list[str]] = defaultdict(list)
    for test_pdb in sorted(m515):
        signature = tuple(sorted(cath.get(test_pdb, set())))
        if signature:
            test_families[signature].append(test_pdb)

    decisions = {}
    for candidate_pdb in sorted(candidate_pdbs):
        if candidate_pdb in m515:
            decisions[candidate_pdb] = "direct_M515_PDB_overlap"
            continue
        if candidate_pdb not in pdb_paths:
            decisions[candidate_pdb] = "missing_local_structure"
            continue
        signature = tuple(sorted(cath.get(candidate_pdb, set())))
        shared_test_pdbs = set(test_families.get(signature, [])) if signature else set()
        if shared_test_pdbs:
            sequences[candidate_pdb] = chain_sequences(candidate_pdb, pdb_paths, parser)
            homologs = []
            for test_pdb in sorted(shared_test_pdbs):
                if test_pdb not in sequences:
                    sequences[test_pdb] = chain_sequences(test_pdb, pdb_paths, parser)
                test_chains = sequences[test_pdb]
                for chain_a, seq_a in sequences[candidate_pdb].items():
                    for chain_b, seq_b in test_chains.items():
                        if chain_identity(seq_a, seq_b, aligner) >= 0.80:
                            homologs.append((test_pdb, chain_a, chain_b))
            if homologs:
                decisions[candidate_pdb] = "M515_CATH_family_and_80pct_chain_identity"
                continue
        decisions[candidate_pdb] = "eligible"

    eligible = []
    for row in candidates.to_dict("records"):
        reason = decisions[row["pdb"]]
        if reason != "eligible":
            audit.append({"pdb": row["pdb"], "mutation": row["mutation"], "raw_row": "", "decision": "excluded", "reason": reason})
            continue
        if row["key"] in active_keys:
            audit.append({"pdb": row["pdb"], "mutation": row["mutation"], "raw_row": "", "decision": "excluded", "reason": "duplicate_of_existing_training_record"})
            continue
        eligible.append(row)
        audit.append({"pdb": row["pdb"], "mutation": row["mutation"], "raw_row": "", "decision": "candidate", "reason": "M515_PDB_and_CATH_sequence_filters_passed"})

    final_candidates = pd.DataFrame(eligible, columns=list(candidates.columns))
    final_candidates.to_csv(OUT_CANDIDATES, index=False)
    pd.DataFrame(audit).to_csv(OUT_AUDIT, index=False)
    summary = {
        "raw_ab_bind_rows": int(len(raw)),
        "valid_parseable_rows": int(len(valid_df)),
        "unsupported_rows": int(len(raw) - len(valid_df)),
        "deduplicated_ab_bind_records": int(len(candidates)),
        "m515_test_complex_count": int(len(m515)),
        "ab_bind_pdbs_seen": int(len(candidate_pdbs)),
        "ab_bind_pdbs_directly_overlapping_m515": int(sum(v == "direct_M515_PDB_overlap" for v in decisions.values())),
        "ab_bind_pdbs_excluded_as_cath_and_sequence_homologs": int(sum(v == "M515_CATH_family_and_80pct_chain_identity" for v in decisions.values())),
        "ab_bind_records_added_as_candidates": int(len(final_candidates)),
        "candidate_complexes": sorted(final_candidates["pdb"].unique().tolist()),
        "label_convention": "AB-Bind ddG retained as supplied; positive ddG denotes weaker binding, matching SKEMPI RT ln(Kd_mut/Kd_wt).",
        "files": {"candidate_rows": str(OUT_CANDIDATES.relative_to(ROOT)), "audit": str(OUT_AUDIT.relative_to(ROOT))},
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
