"""Small web interface for the enhanced abCAN predictor.

Run with: streamlit run app.py
"""

import streamlit as st
import requests
import io
import re

from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1

st.set_page_config(page_title="Enhanced abCAN", page_icon="🧬", layout="centered")
st.title("Enhanced abCAN")
st.caption("Predict antibody–antigen mutation affinity change (ΔΔG)")


@st.cache_data(show_spinner=False)
def extract_pdb_residues(pdb_bytes):
    """Return standard amino-acid residues grouped by chain from an uploaded PDB."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("uploaded", io.StringIO(pdb_bytes.decode("utf-8", errors="replace")))
    model = next(structure.get_models())
    residues_by_chain = {}
    for chain in model:
        residues = []
        for residue in chain:
            if not is_aa(residue.get_resname(), standard=True):
                continue
            aa = seq1(residue.get_resname(), custom_map={})
            if aa not in set("ACDEFGHIKLMNPQRSTVWY"):
                continue
            number = int(residue.get_id()[1])
            insertion = str(residue.get_id()[2]).strip()
            residues.append({"number": number, "insertion": insertion, "aa": aa})
        if residues:
            residues_by_chain[str(chain.id)] = residues
    return residues_by_chain

with st.sidebar:
    st.subheader("Configuration & Format")
    st.markdown("Mutation example: `VH50T,EH64K,QL28S`")
    st.markdown("Chain example: `HL_A` (antibody chains before `_`, antigen chains after it)")
    api_url = st.text_input("Backend URL", value="http://127.0.0.1:8000")

    use_enhancements = st.checkbox("Use Model Enhancements (EGNN, Cross-Attention, Gated Fusion)", value=True)

    # Health probe
    try:
        health_resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=3)
        if health_resp.status_code == 200:
            info = health_resp.json()
            st.success(f"Backend connected (device: {info.get('device', 'cpu')})")
        else:
            st.warning(f"Backend returned HTTP {health_resp.status_code}")
    except Exception:
        st.info("Backend status: offline or unreachable")

pdb_file = st.file_uploader("Wild-type complex PDB", type=["pdb", "ent", "txt"])

mutation_info = ""
residues_by_chain = {}
chain_ids = []
if pdb_file:
    pdb_bytes = pdb_file.getvalue()
    file_key = f"{pdb_file.name}:{len(pdb_bytes)}"
    if st.session_state.get("pdb_file_key") != file_key:
        st.session_state.pdb_file_key = file_key
        st.session_state.mutation_text = ""

    try:
        residues_by_chain = extract_pdb_residues(pdb_bytes)
        chain_ids = sorted(residues_by_chain)
        if not chain_ids:
            st.warning("No standard amino-acid residues were found in this PDB.")
        else:
            st.success(f"Detected {len(chain_ids)} chains and {sum(map(len, residues_by_chain.values()))} residues.")
            st.caption(f"Available PDB chains: {', '.join(chain_ids)}")
            st.subheader("Build a valid mutation")
            selected_chain = st.selectbox("Mutation chain", chain_ids)
            residue_options = residues_by_chain[selected_chain]
            selected_residue = st.selectbox(
                "Residue",
                residue_options,
                format_func=lambda r: f"{r['aa']}{r['number']}{r['insertion']}".rstrip(),
            )
            amino_acids = list("ACDEFGHIKLMNPQRSTVWY")
            target_options = [aa for aa in amino_acids if aa != selected_residue["aa"]]
            target_aa = st.selectbox("New amino acid", target_options)
            if st.button("Add mutation"):
                insertion = selected_residue["insertion"]
                mutation = f"{selected_residue['aa']}{selected_chain}{selected_residue['number']}{insertion}{target_aa}"
                existing = [m for m in st.session_state.get("mutation_text", "").split(",") if m]
                if mutation not in existing:
                    existing.append(mutation)
                st.session_state.mutation_text = ",".join(existing)
                st.success(f"Added {mutation}")

            mutation_info = st.text_input(
                "Mutations",
                placeholder="Choose a residue above or enter mutations such as VH50T,EH64K",
                key="mutation_text",
                help="Format: original amino acid + chain + residue number + new amino acid.",
            )
    except Exception as exc:
        st.error(f"Could not read this PDB: {exc}")
else:
    mutation_info = st.text_input("Mutations", placeholder="Upload a PDB to choose valid residues")

if pdb_file and chain_ids:
    antibody_guess = [chain for chain in chain_ids if chain in {"H", "L"}]
    antigen_guess = [chain for chain in chain_ids if chain not in antibody_guess]
    if not antibody_guess or not antigen_guess:
        antibody_guess = chain_ids[:-1]
        antigen_guess = chain_ids[-1:]
    suggested_chains = f"{''.join(antibody_guess)}_{''.join(antigen_guess)}"
    if st.session_state.get("chains_file_key") != file_key:
        st.session_state.chains_input = suggested_chains
        st.session_state.chains_file_key = file_key
    chains_info = st.text_input(
        "Chains",
        key="chains_input",
        help=f"Antibody chains before '_' and antigen chains after it. Available: {', '.join(chain_ids)}",
    )
else:
    chains_info = st.text_input("Chains", value="HL_A", key="chains_input")

available_chain_set = set(residues_by_chain) if pdb_file and "residues_by_chain" in locals() else set()
declared_chain_set = set(chains_info.replace("_", "").replace(" ", ""))
mutation_chain_set = {
    part.strip()[1]
    for part in mutation_info.split(",")
    if len(part.strip()) >= 2 and re.match(r"^[A-Za-z][A-Za-z]", part.strip())
}
validation_errors = []
if pdb_file and "_" not in chains_info:
    validation_errors.append("Chains must use the format antibody_chains_antigen_chains, for example HL_A.")
if pdb_file and declared_chain_set - available_chain_set:
    validation_errors.append(
        f"Chains not found in this PDB: {', '.join(sorted(declared_chain_set - available_chain_set))}."
    )
if pdb_file and mutation_chain_set - available_chain_set:
    validation_errors.append(
        f"Mutation chains not found in this PDB: {', '.join(sorted(mutation_chain_set - available_chain_set))}."
    )
for message in validation_errors:
    st.error(message)

can_predict = bool(pdb_file and chains_info and mutation_info and not validation_errors)
if st.button("Predict ΔΔG", type="primary", disabled=not can_predict):
    try:
        with st.spinner("Running prediction…"):
            payload = {
                "chains_info": chains_info.strip(),
                "mutation_info": mutation_info.strip(),
                "use_enhancements": use_enhancements,
            }
            response = requests.post(
                f"{api_url.rstrip('/')}/predict",
                files={"pdb_file": (pdb_file.name, pdb_file.getvalue(), "chemical/x-pdb")},
                data=payload,
                timeout=300,
            )

        if response.status_code != 200:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text or f"HTTP {response.status_code}"
            st.error(f"Backend error ({response.status_code}): {detail}")
        else:
            result = response.json()
            st.success(f"Predicted ΔΔG: {result['ddg']:.3f} {result.get('unit', 'kcal/mol')}")
            st.caption(f"Model variant: {result.get('model', 'enhanced-abcan')} | Device: {result.get('device', 'unknown')}")
            st.caption("Using the trained enhanced checkpoint with the original abCAN base model.")
    except requests.exceptions.ConnectionError:
        st.error(f"Connection failed: Unable to connect to FastAPI backend at {api_url}. Please ensure the server is running.")
    except requests.exceptions.Timeout:
        st.error("Prediction timed out after 300 seconds.")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
