import os
import sys
import urllib.request
import pandas as pd
from Bio.PDB import PDBParser

def main():
    csv_path = os.path.join("data", "M305.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        sys.exit(1)
        
    df = pd.read_csv(csv_path)
    unique_pdbs = df['pdb'].astype(str).str.strip().str.upper().unique()
    print(f"Total unique complexes in M305: {len(unique_pdbs)}")
    
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    
    downloaded = 0
    already_exists = 0
    failed = []
    
    for pdb_id in unique_pdbs:
        target_path = os.path.join(data_dir, f"{pdb_id}.pdb")
        # Check if already present as uppercase or lowercase
        alt_path = os.path.join(data_dir, f"{pdb_id.lower()}.pdb")
        
        if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
            already_exists += 1
            continue
        elif os.path.exists(alt_path) and os.path.getsize(alt_path) > 1000:
            # normalize to uppercase target_path
            already_exists += 1
            continue
            
        url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
        print(f"Downloading {pdb_id} from {url}...")
        try:
            req = urllib.request.Request(
                url, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req, timeout=15) as response:
                content = response.read()
                if b"HEADER" in content or b"ATOM" in content:
                    with open(target_path, "wb") as f:
                        f.write(content)
                    print(f"  Successfully saved {target_path} ({len(content)} bytes)")
                    downloaded += 1
                else:
                    print(f"  Invalid content received for {pdb_id}")
                    failed.append((pdb_id, "Invalid PDB content"))
        except Exception as e:
            print(f"  Failed downloading {pdb_id}: {e}")
            failed.append((pdb_id, str(e)))
            
    print("\nDownload Summary:")
    print(f"  Already existed: {already_exists}")
    print(f"  Newly downloaded: {downloaded}")
    print(f"  Failed: {len(failed)}")
    if failed:
        for p, err in failed:
            print(f"    - {p}: {err}")
            
if __name__ == "__main__":
    main()
