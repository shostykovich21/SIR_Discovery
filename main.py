"""
main.py — full pipeline orchestration
Run from sir_repo/ directory: python main.py
"""
import os
import sys

# Ensure imports resolve relative to sir_repo/
sys.path.insert(0, os.path.dirname(__file__))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from config import N_ENSEMBLE_LIST, SEED_MAP, CHECKPOINTS_DIR, RESULTS_DIR
from simulation import run_data_generation, run_gillespie_ensemble
from models import setup_device, setup_vmap, SharedMLP, SeparateNNs
from data import prepare_splits_and_scalers
from training import run_phase1_training, evaluate_mae, run_phase2_training
from derivatives import extract_derivatives
from discovery import run_sindy_discovery
from analysis import run_spurious_analysis, run_ood_evaluation, run_ood_visualization


def main():
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Step 1: Data generation
    print("\n=== STEP 1: Data generation ===")
    all_dfs = {}
    run_data_generation(all_dfs, N_ENSEMBLE_LIST, SEED_MAP)

    # Step 2: Splits & scalers
    print("\n=== STEP 2: Splits and scalers ===")
    all_splits, all_scalers, all_scaled = prepare_splits_and_scalers(all_dfs, N_ENSEMBLE_LIST)

    # Step 3: Device & vmap setup
    print("\n=== STEP 3: Device setup ===")
    device = setup_device()
    _sn_base, _sn_batched = setup_vmap(device)

    print(f"SharedMLP params  : {sum(p.numel() for p in SharedMLP().parameters()):,}")
    print(f"SeparateNNs params: {sum(p.numel() for p in SeparateNNs().parameters()):,}")

    # Step 4: Phase 1 training
    print("\n=== STEP 4: Phase 1 training ===")
    all_results_v1v2, all_results_sn = run_phase1_training(
        all_dfs, all_splits, all_scalers, all_scaled,
        N_ENSEMBLE_LIST, SEED_MAP, device, _sn_batched
    )

    # Step 5: MAE evaluation
    print("\n=== STEP 5: MAE evaluation ===")
    all_mae = evaluate_mae(all_results_v1v2, all_scalers, N_ENSEMBLE_LIST, device)

    # Step 6: Phase 2 training
    print("\n=== STEP 6: Phase 2 training ===")
    run_phase2_training(
        all_dfs, all_results_v1v2, all_results_sn, all_scaled,
        N_ENSEMBLE_LIST, SEED_MAP, device, _sn_batched
    )

    # Step 7: Derivative extraction
    print("\n=== STEP 7: Derivative extraction ===")
    extract_derivatives(
        all_dfs, all_results_v1v2, all_results_sn, all_scaled, all_scalers,
        N_ENSEMBLE_LIST, device, _sn_batched
    )

    # Step 8: SINDy discovery
    print("\n=== STEP 8: SINDy discovery ===")
    run_sindy_discovery(N_ENSEMBLE_LIST)

    # Step 9: Spurious analysis
    print("\n=== STEP 9: Spurious analysis ===")
    run_spurious_analysis(N_ENSEMBLE_LIST)

    # Step 10: OOD evaluation
    print("\n=== STEP 10: OOD evaluation ===")
    run_ood_evaluation(N_ENSEMBLE_LIST, run_gillespie_ensemble)

    # Step 11: OOD visualization
    print("\n=== STEP 11: OOD visualization ===")
    run_ood_visualization()

    print("\n=== Pipeline complete ===")


if __name__ == '__main__':
    main()
