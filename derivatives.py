import numpy as np
import pandas as pd
import torch
from torch.func import stack_module_state

from config import features, N_POPULATION, T_MAX, NUM_TIME_STEPS, DERIV_SCALE, CHECKPOINTS_DIR


def extract_derivatives(all_dfs, all_results_v1v2, all_results_sn, all_scaled, all_scalers,
                         N_ENSEMBLE_LIST, device, _sn_batched):
    for ne in N_ENSEMBLE_LIST:
        out_dir       = f"{CHECKPOINTS_DIR}/ne{ne}"
        df            = all_dfs[ne]
        full_sc_df    = all_scaled[ne]['full']
        scaler_X_full = all_scalers[ne]['scaler_X_full']
        scaler_y_full = all_scalers[ne]['scaler_y_full']

        t_range = scaler_X_full.data_max_[0] - scaler_X_full.data_min_[0]
        S_range = scaler_y_full.data_max_[0] - scaler_y_full.data_min_[0]
        I_range = scaler_y_full.data_max_[1] - scaler_y_full.data_min_[1]
        R_range = scaler_y_full.data_max_[2] - scaler_y_full.data_min_[2]

        # v1/v2 derivatives
        for arch_name, res in all_results_v1v2[ne].items():
            model = res['model_phase2']; model.eval()
            X_ft  = torch.tensor(
                full_sc_df[features].values, dtype=torch.float32, device=device
            ).requires_grad_(True)

            pred = model(X_ft)
            g_S  = torch.autograd.grad(pred[:,0], X_ft, grad_outputs=torch.ones_like(pred[:,0]),
                                        retain_graph=True)[0][:,0]
            g_I  = torch.autograd.grad(pred[:,1], X_ft, grad_outputs=torch.ones_like(pred[:,1]),
                                        retain_graph=True)[0][:,0]
            g_R  = torch.autograd.grad(pred[:,2], X_ft,
                                        grad_outputs=torch.ones_like(pred[:,2]))[0][:,0]

            y_real = scaler_y_full.inverse_transform(pred.detach().cpu().numpy())
            disc   = pd.DataFrame({
                'S': y_real[:,0], 'I': y_real[:,1], 'R': y_real[:,2],
                'beta':  df['beta'].values, 'gamma': df['gamma'].values,
                'dS_dt': g_S.detach().cpu().numpy() * (S_range / t_range),
                'dI_dt': g_I.detach().cpu().numpy() * (I_range / t_range),
                'dR_dt': g_R.detach().cpu().numpy() * (R_range / t_range),
            })
            path = f"{out_dir}/discovery_{arch_name}.csv"
            disc.to_csv(path, index=False)
            res['discovery_df'] = disc
            print(f"  {arch_name:12}: {len(disc):,} rows --> {path}")

        # scenario-net (batched vmap)
        all_scen_ne = df[['beta','gamma']].drop_duplicates().values
        trained_p2  = all_results_sn[ne]['ScenarioNet']['trained_models_phase2']
        sn_nets     = [trained_p2[(float(b), float(g))] for b, g in all_scen_ne]

        p_sn, buf_sn = stack_module_state(sn_nets)
        p_sn_d   = {k: v.to(device).detach() for k, v in p_sn.items()}
        buf_sn_d = {k: v.to(device)          for k, v in buf_sn.items()}

        t_np = np.stack([
            df[(df['beta']==b) & (df['gamma']==g)]['t'].values / T_MAX
            for b, g in all_scen_ne
        ])[..., np.newaxis]                                    # (500, 100, 1)
        t_gs = torch.tensor(t_np, dtype=torch.float32, device=device)
        t_gs.requires_grad_(True)

        pred_sn = _sn_batched(p_sn_d, buf_sn_d, t_gs)        # (500, 100, 3)
        dS_sn   = torch.autograd.grad(pred_sn[...,0].sum(), t_gs, retain_graph=True)[0]
        dI_sn   = torch.autograd.grad(pred_sn[...,1].sum(), t_gs, retain_graph=True)[0]
        dR_sn   = torch.autograd.grad(pred_sn[...,2].sum(), t_gs)[0]

        disc_sn = pd.DataFrame({
            'S':     pred_sn[...,0].detach().cpu().numpy().reshape(-1) * N_POPULATION,
            'I':     pred_sn[...,1].detach().cpu().numpy().reshape(-1) * N_POPULATION,
            'R':     pred_sn[...,2].detach().cpu().numpy().reshape(-1) * N_POPULATION,
            'beta':  np.repeat(all_scen_ne[:,0], NUM_TIME_STEPS),
            'gamma': np.repeat(all_scen_ne[:,1], NUM_TIME_STEPS),
            'dS_dt': dS_sn.detach().cpu().numpy().reshape(-1) * DERIV_SCALE,
            'dI_dt': dI_sn.detach().cpu().numpy().reshape(-1) * DERIV_SCALE,
            'dR_dt': dR_sn.detach().cpu().numpy().reshape(-1) * DERIV_SCALE,
        })
        path_sn = f"{out_dir}/discovery_ScenarioNet.csv"
        disc_sn.to_csv(path_sn, index=False)
        all_results_sn[ne]['ScenarioNet']['discovery_df'] = disc_sn
        print(f"  {'ScenarioNet':12}: {len(disc_sn):,} rows --> {path_sn}")
        del p_sn, buf_sn, p_sn_d, buf_sn_d, t_gs

    print("All discovery CSVs saved.")
