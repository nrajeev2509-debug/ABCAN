import argparse
import sys
from scripts.predict_utils import load_abcan_model, predict_ddg

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="abCAN affinity change (ddG) prediction")
    parser.add_argument('complex_pdb', type=str, help="Path to complex PDB file")
    parser.add_argument('chains_info', type=str, help="Antibody and antigen chains (e.g. HL_A)")
    parser.add_argument('mutation_info', type=str, help="Mutations separated by comma (e.g. VH50T,EH64K)")
    parser.add_argument('--load_model', default=None, help="Path to checkpoint file")
    parser.add_argument('--baseline', action='store_true', help="Use baseline architecture without enhancement layers")

    args = parser.parse_args()

    use_enhancements = not args.baseline
    model, config, device, residual_head, alpha = load_abcan_model(
        checkpoint_path=args.load_model,
        use_enhancements=use_enhancements,
        seed=42,
    )

    if use_enhancements and residual_head is not None and alpha > 0.0:
        print(f'Using residual-blended model (blend weight alpha={alpha:.2f}).')
    elif use_enhancements:
        print('Using baseline abCAN model (alpha=0.0).')
    else:
        print('Using baseline abCAN control.')

    result = predict_ddg(
        pdb_path=args.complex_pdb,
        chains_info=args.chains_info,
        mutation_info=args.mutation_info,
        model=model,
        config=config,
        device=device,
        residual_head=residual_head,
        alpha=alpha,
        use_enhancements=use_enhancements,
        seed=42,
    )

    print(f'Predicted ddG value for input mutant is: {result["ddg"]:.3f} {result["unit"]}.')
