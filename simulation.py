import numpy as np
from scipy.interpolate import interp1d
from tqdm import tqdm
import os

from config import (
    N_PARAM_SETS, N_POPULATION, T_MAX, NUM_TIME_STEPS,
    BETA_RANGE, GAMMA_RANGE, t_eval, CHECKPOINTS_DIR
)


# Gillespie simulation
def gillespie_step(S, I, R, beta, gamma, N):
    if I == 0:
        return None, 0, 0, 0
    rate_infection = beta * S * I / N
    rate_recovery  = gamma * I
    total_rate     = rate_infection + rate_recovery
    if total_rate == 0:
        return None, 0, 0, 0
    dt = -np.log(np.random.rand()) / total_rate
    if np.random.rand() < (rate_infection / total_rate):
        return dt, -1, 1, 0
    else:
        return dt, 0, -1, 1

def run_single_simulation(beta, gamma, N, t_max):
    t, S, I, R = 0.0, N-5, 5, 0
    t_list = [t]; S_list, I_list, R_list = [S], [I], [R]
    while t < t_max and I > 0:
        dt, dS, dI, dR = gillespie_step(S, I, R, beta, gamma, N)
        if dt is None:
            break
        t += dt; S += dS; I += dI; R += dR
        t_list.append(t); S_list.append(S); I_list.append(I); R_list.append(R)
    if t_list[-1] < t_max:
        t_list.append(t_max); S_list.append(S_list[-1])
        I_list.append(I_list[-1]); R_list.append(R_list[-1])
    return np.array(t_list), np.array(S_list), np.array(I_list), np.array(R_list)

def generate_dataset():
    """Uses globals: N_PARAM_SETS, N_ENSEMBLE, N_POPULATION, T_MAX,
    NUM_TIME_STEPS, BETA_RANGE, GAMMA_RANGE, t_eval.
    Set  N_ENSEMBLE = ne  before calling."""
    import pandas as pd
    data_rows = []
    print(f"  Generating {N_PARAM_SETS} scenarios x {N_ENSEMBLE} ensemble runs ...")
    for _ in tqdm(range(N_PARAM_SETS)):
        beta  = np.random.uniform(*BETA_RANGE)
        gamma = np.random.uniform(*GAMMA_RANGE)
        S_ens = np.zeros((N_ENSEMBLE, NUM_TIME_STEPS))
        I_ens = np.zeros((N_ENSEMBLE, NUM_TIME_STEPS))
        R_ens = np.zeros((N_ENSEMBLE, NUM_TIME_STEPS))
        for i in range(N_ENSEMBLE):
            t_r, S_r, I_r, R_r = run_single_simulation(beta, gamma, N_POPULATION, T_MAX)
            f_S = interp1d(t_r, S_r, kind='previous', bounds_error=False,
                           fill_value=(S_r[0], S_r[-1]))
            f_I = interp1d(t_r, I_r, kind='previous', bounds_error=False,
                           fill_value=(I_r[0], I_r[-1]))
            f_R = interp1d(t_r, R_r, kind='previous', bounds_error=False,
                           fill_value=(R_r[0], R_r[-1]))
            S_ens[i] = f_S(t_eval); I_ens[i] = f_I(t_eval); R_ens[i] = f_R(t_eval)
        for t_idx, t_val in enumerate(t_eval):
            data_rows.append({'beta': beta, 'gamma': gamma, 't': t_val,
                               'S': S_ens[:, t_idx].mean(),
                               'I': I_ens[:, t_idx].mean(),
                               'R': R_ens[:, t_idx].mean()})
    return pd.DataFrame(data_rows)


def run_gillespie_ensemble(S0, I0, R0, beta, gamma, t_max, n_runs):
    N_pop = float(S0 + I0 + R0)
    t_eval_ood = np.linspace(0, t_max, 500)
    S_interp = np.zeros((n_runs, len(t_eval_ood)))
    I_interp = np.zeros((n_runs, len(t_eval_ood)))
    R_interp = np.zeros((n_runs, len(t_eval_ood)))

    for run in range(n_runs):
        t, S, I, R = 0.0, float(S0), float(I0), float(R0)
        times = [t]
        S_traj, I_traj, R_traj = [S], [I], [R]
        while t < t_max and I > 0:
            rate_inf = beta * S * I / N_pop
            rate_rec = gamma * I
            total_rate = rate_inf + rate_rec
            if total_rate == 0: break
            dt = np.random.exponential(1.0 / total_rate)
            t += dt
            if np.random.rand() < (rate_inf / total_rate):
                S -= 1.0; I += 1.0
            else:
                I -= 1.0; R += 1.0
            times.append(t)
            S_traj.append(S); I_traj.append(I); R_traj.append(R)
        S_interp[run] = np.interp(t_eval_ood, np.asarray(times), np.asarray(S_traj))
        I_interp[run] = np.interp(t_eval_ood, np.asarray(times), np.asarray(I_traj))
        R_interp[run] = np.interp(t_eval_ood, np.asarray(times), np.asarray(R_traj))
    return t_eval_ood, S_interp.mean(axis=0), I_interp.mean(axis=0), R_interp.mean(axis=0)


def run_data_generation(all_dfs, N_ENSEMBLE_LIST, SEED_MAP):
    import pandas as pd
    for ne in N_ENSEMBLE_LIST:
        print(f"  N_ENSEMBLE = {ne}  (seed = {SEED_MAP[ne]})")

        np.random.seed(SEED_MAP[ne])
        global N_ENSEMBLE
        N_ENSEMBLE = ne

        out_dir = f"{CHECKPOINTS_DIR}/ne{ne}"
        os.makedirs(out_dir, exist_ok=True)

        df_ne = generate_dataset()
        df_ne.to_csv(f"{out_dir}/sir_gillespie_dataset.csv", index=False)
        all_dfs[ne] = df_ne
        print(f"  Saved --> {out_dir}/sir_gillespie_dataset.csv  ({len(df_ne):,} rows)")

    print("All 5 datasets generated.")
