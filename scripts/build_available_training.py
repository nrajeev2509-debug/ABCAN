"""Build the largest reproducible abCAN-style training pool without PROXiMATE."""
from pathlib import Path
import json, math, re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "preprocessed"
AA = set("ACDEFGHIKLMNPQRSTVWY")

def normalize_mutation(value):
    if pd.isna(value): return None
    parts = []
    for token in str(value).replace(" ", "").split(","):
        token = token.replace(":", "")
        m = re.fullmatch(r"([A-Z])([A-Za-z0-9])(\d+)([A-Z]?)([A-Z])", token)
        if not m or m.group(1) not in AA or m.group(5) not in AA: return None
        parts.append("".join(m.groups()))
    return ",".join(parts) if parts else None

def normalize_pdb(value):
    if pd.isna(value): return None
    return str(value).split("_")[0].strip().lower()

def parse_partners(value):
    if pd.isna(value): return None
    value = str(value).strip()
    if "_" in value: return value
    return None

def load_abbind():
    p = RAW / "ab_bind" / "AB-Bind_experimental_data.csv"
    df = pd.read_csv(p, encoding="latin1")
    return pd.DataFrame({
        "pdb": df.iloc[:, 0].map(normalize_pdb),
        "partners": df.iloc[:, 1].map(parse_partners),
        "mutation": df.iloc[:, 4].map(normalize_mutation),
        "ddG": pd.to_numeric(df.iloc[:, 5], errors="coerce"),
        "source": "AB-Bind",
    })

def load_skempi(path):
    df = pd.read_csv(path, sep=";", quotechar='"', encoding="latin1")
    pdb_col, mut_col = df.columns[0], df.columns[1]
    partners = df[pdb_col].astype(str).str.extract(r"^[^_]+_(.+)$", expand=False)
    mut = df[mut_col].map(normalize_mutation)
    am = pd.to_numeric(df["Affinity_mut (M)"], errors="coerce")
    aw = pd.to_numeric(df["Affinity_wt (M)"], errors="coerce")
    temp = pd.to_numeric(df["Temperature"], errors="coerce").fillna(298.15)
    # ΔΔG = RT ln(Kd_mut/Kd_wt), kcal/mol.
    ddg = 0.0019872041 * temp * np.log(am / aw)
    return pd.DataFrame({
        "pdb": df[pdb_col].map(normalize_pdb),
        "partners": partners.map(parse_partners),
        "mutation": mut,
        "ddG": ddg,
        "source": path.stem,
    })

def load_benchmark_pdbs():
    out = set()
    for name, col in (("S1131.csv", "protein"), ("M1707.csv", "PDB id"), ("M1101.csv", "#PDB")):
        p = RAW / "benchmarks" / name
        if not p.exists(): continue
        df = pd.read_csv(p, encoding="latin1")
        actual = next((c for c in df.columns if c.lstrip("\ufeff").replace("ï»¿", "") == col), df.columns[0] if col == "PDB id" else col)
        out.update(df[actual].map(normalize_pdb).dropna())
    return out

def invert(token):
    m = re.fullmatch(r"([A-Z])([A-Za-z0-9])(\d+)([A-Z]?)([A-Z])", token)
    return "".join((m.group(5), m.group(2), m.group(3), m.group(4), m.group(1))) if m else token

def main():
    frames = [load_abbind(), load_skempi(RAW / "skempi" / "skempi_v1_1.csv"), load_skempi(RAW / "skempi" / "skempi_v2.csv")]
    raw = pd.concat(frames, ignore_index=True)
    raw_count = len(raw)
    valid = raw.dropna(subset=["pdb", "partners", "mutation", "ddG"]).copy()
    valid = valid[np.isfinite(valid["ddG"])].copy()
    invalid_count = raw_count - len(valid)
    valid["key"] = valid["pdb"] + "|" + valid["mutation"]
    dedup = valid.groupby("key", as_index=False).agg(
        pdb=("pdb", "first"), partners=("partners", "first"), mutation=("mutation", "first"),
        ddG=("ddG", "mean"), replicate_count=("ddG", "size"), source=("source", lambda s: "+".join(sorted(set(s))))
    )
    benchmark_pdbs = load_benchmark_pdbs()
    non_benchmark = dedup[~dedup["pdb"].isin(benchmark_pdbs)].copy()
    excluded = dedup[dedup["pdb"].isin(benchmark_pdbs)].copy()
    non_benchmark["split"] = "candidate_train"
    rng = np.random.default_rng(42)
    pdbs = rng.permutation(non_benchmark["pdb"].unique())
    val_pdbs = set(pdbs[:max(1, int(len(pdbs) * .2))])
    non_benchmark["split"] = np.where(non_benchmark["pdb"].isin(val_pdbs), "validation", "train")
    train = non_benchmark[non_benchmark["split"] == "train"].copy()
    aug = []
    for _, row in train.iterrows():
        if -2 <= row.ddG <= 2:
            r = row.copy(); r["mutation"] = ",".join(invert(x) for x in row.mutation.split(",")); r["ddG"] = -float(row.ddG); r["is_augmented"] = True; aug.append(r)
    aug = pd.DataFrame(aug, columns=list(train.columns) + ["is_augmented"]) if aug else pd.DataFrame()
    train["is_augmented"] = False
    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "available_train.csv", index=False)
    non_benchmark[non_benchmark["split"] == "validation"].to_csv(OUT / "available_validation.csv", index=False)
    excluded.to_csv(OUT / "benchmark_overlap_excluded.csv", index=False)
    if len(aug): pd.concat([train, aug], ignore_index=True).to_csv(OUT / "available_train_augmented.csv", index=False)
    summary = {"raw_rows": raw_count, "invalid_rows": invalid_count, "deduplicated_rows": len(dedup), "benchmark_pdbs_excluded": len(excluded), "post_exclusion_rows": len(non_benchmark), "train_rows": len(train), "validation_rows": int((non_benchmark["split"] == "validation").sum()), "reverse_augmented_rows": len(aug), "final_augmented_train_rows": len(train) + len(aug), "benchmark_pdb_count": len(benchmark_pdbs), "note": "PROXiMATE unavailable; this is the maximum reproducible source pool."}
    (OUT / "available_training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__": main()
