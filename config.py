import numpy as np

N_ENSEMBLE_LIST = [20, 50, 100, 150, 200]
SEED_MAP        = {ne: i for i, ne in enumerate(N_ENSEMBLE_LIST)}
# seed 0 -- ne=20
# seed 1 -- ne=50
# seed 2 -- ne=100
# seed 3 -- ne=150
# seed 4 -- ne=200

# fixed simulation config
N_PARAM_SETS   = 500
N_POPULATION   = 1000
T_MAX          = 50.0
NUM_TIME_STEPS = 100
DERIV_SCALE    = N_POPULATION / T_MAX   # = 20.0
BETA_RANGE     = (0.5, 1.0)
GAMMA_RANGE    = (0.1, 0.3)
t_eval         = np.linspace(0, T_MAX, NUM_TIME_STEPS)
features       = ['t', 'beta', 'gamma']
targets        = ['S', 'I', 'R']
batch_size     = 256

# Base output directories (relative to this repo)
CHECKPOINTS_DIR = "checkpoints"
RESULTS_DIR     = "results"
