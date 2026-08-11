import os
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.func import stack_module_state
from sklearn.metrics import mean_absolute_error

from config import features, targets, batch_size, T_MAX, N_POPULATION, CHECKPOINTS_DIR
from models import SharedMLP, SeparateNNs, ScenarioNet, SIRDataset


def run_phase1_training(all_dfs, all_splits, all_scalers, all_scaled,
                        N_ENSEMBLE_LIST, SEED_MAP, device, _sn_batched):
    all_results_v1v2 = {}
    all_results_sn   = {}

    for ne in N_ENSEMBLE_LIST:
        print(f"  PHASE 1 -- N_ENSEMBLE = {ne}")

        torch.manual_seed(SEED_MAP[ne])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED_MAP[ne])

        out_dir     = f"{CHECKPOINTS_DIR}/ne{ne}"
        train_sc_df = all_scaled[ne]['train']
        val_sc_df   = all_scaled[ne]['val']
        test_sc_df  = all_scaled[ne]['test']
        df          = all_dfs[ne]

        # dataLoaders
        X_tr = torch.tensor(train_sc_df[features].values, dtype=torch.float32)
        y_tr = torch.tensor(train_sc_df[targets].values,  dtype=torch.float32)
        X_va = torch.tensor(val_sc_df[features].values,   dtype=torch.float32)
        y_va = torch.tensor(val_sc_df[targets].values,    dtype=torch.float32)
        X_te = torch.tensor(test_sc_df[features].values,  dtype=torch.float32)
        y_te = torch.tensor(test_sc_df[targets].values,   dtype=torch.float32)

        _kw = dict(pin_memory=True, num_workers=4, persistent_workers=True)
        train_loader = DataLoader(SIRDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True,  **_kw)
        val_loader   = DataLoader(SIRDataset(X_va, y_va), batch_size=batch_size, shuffle=False, **_kw)

        # sharedMLP and SeparateNNs
        archs      = {'SharedMLP': SharedMLP().to(device), 'SeparateNNs': SeparateNNs().to(device)}
        results_ne = {}

        for arch_name, model in archs.items():
            _cf = torch.compile(model)
            print(f"\n  [{ne}] {arch_name} | Phase 1  (500 epochs, early-stop patience=40)")
            optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
            criterion = nn.MSELoss()
            best_val, best_weights, patience_ctr = float('inf'), None, 0
            train_losses, val_losses = [], []

            for epoch in range(500):
                _cf.train()
                tl = 0.0
                for xb, yb in train_loader:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    optimizer.zero_grad()
                    loss = criterion(_cf(xb), yb)
                    loss.backward(); optimizer.step()
                    tl += loss.item() * len(xb)
                tl /= len(train_loader.dataset)
                train_losses.append(tl)

                _cf.eval()
                vl = 0.0
                with torch.no_grad():
                    for xb, yb in val_loader:
                        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                        vl += criterion(_cf(xb), yb).item() * len(xb)
                vl /= len(val_loader.dataset)
                val_losses.append(vl)
                scheduler.step(vl)

                if vl < best_val:
                    best_val, best_weights, patience_ctr = vl, copy.deepcopy(model.state_dict()), 0
                else:
                    patience_ctr += 1

                # log every 10 epochs
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    lr_now = optimizer.param_groups[0]['lr']
                    star   = ' *' if patience_ctr == 0 else ''
                    print(f"  Ep {epoch+1:3d}/500 | train={tl:.6f} | val={vl:.6f} "
                          f"| best={best_val:.6f} | lr={lr_now:.2e}{star}")

                if patience_ctr >= 40:
                    print(f"  *** Early stop at epoch {epoch+1} ***")
                    break

            model.load_state_dict(best_weights); model.eval()
            torch.save(model.state_dict(), f"{out_dir}/{arch_name}_phase1.pth")
            results_ne[arch_name] = {
                'model_phase1': model, 'train_losses': train_losses,
                'val_losses': val_losses, 'best_val': best_val,
                'X_test': X_te, 'y_test': y_te,
            }
            print(f"  => Best val: {best_val:.6f}  saved --> {out_dir}/{arch_name}_phase1.pth")

        all_results_v1v2[ne] = results_ne

        # scenario-net phase 1
        torch.manual_seed(SEED_MAP[ne] + 50)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED_MAP[ne] + 50)

        print(f"\n  [{ne}] ScenarioNet | Phase 1  (3000 epochs, vmap, train split only)")
        train_df_raw  = all_splits[ne]['train']
        train_scen_ne = train_df_raw[['beta','gamma']].drop_duplicates().values
        n_tr          = len(train_scen_ne)

        t_tr_list, SIR_tr_list = [], []
        for beta_k, gamma_k in train_scen_ne:
            mask = (train_df_raw['beta'] == beta_k) & (train_df_raw['gamma'] == gamma_k)
            t_tr_list.append(train_df_raw[mask]['t'].values / T_MAX)
            SIR_tr_list.append(train_df_raw[mask][['S','I','R']].values / N_POPULATION)

        t_b1   = torch.tensor(np.stack(t_tr_list),   dtype=torch.float32, device=device).unsqueeze(-1)
        SIR_b1 = torch.tensor(np.stack(SIR_tr_list), dtype=torch.float32, device=device)

        m_list1  = [ScenarioNet(hidden_dim=128) for _ in range(n_tr)]
        p1, buf1 = stack_module_state(m_list1)
        p1   = {k: v.to(device).detach().requires_grad_(True) for k, v in p1.items()}
        buf1 = {k: v.to(device) for k, v in buf1.items()}

        opt1 = torch.optim.Adam(list(p1.values()), lr=5e-3)
        sch1 = torch.optim.lr_scheduler.StepLR(opt1, step_size=1000, gamma=0.2)

        print(f"  Parallel training: {n_tr} ScenarioNets × 3000 epochs")
        for epoch in range(3000):
            opt1.zero_grad()
            pred1 = _sn_batched(p1, buf1, t_b1)
            loss1 = nn.MSELoss()(pred1, SIR_b1)
            loss1.backward(); opt1.step(); sch1.step()

            if (epoch + 1) % 300 == 0:
                lr_now = opt1.param_groups[0]['lr']
                print(f"  Epoch {epoch+1:4d}/3000 | MSE: {loss1.item():.4e} | lr: {lr_now:.2e}")

        print(f"  => Final MSE (scaled): {loss1.item():.4e}")
        os.makedirs(f"{out_dir}/scenario_models_phase1", exist_ok=True)
        trained_p1 = {}
        for i, (beta_k, gamma_k) in enumerate(train_scen_ne):
            net = ScenarioNet(hidden_dim=128).to(device)
            net.load_state_dict({k: v[i] for k, v in p1.items()})
            net.eval()
            trained_p1[(float(beta_k), float(gamma_k))] = net
            torch.save(net.state_dict(),
                       f"{out_dir}/scenario_models_phase1/net_b{beta_k:.6f}_g{gamma_k:.6f}.pt")

        all_results_sn[ne] = {
            'ScenarioNet': {'trained_models_phase1': trained_p1, 'trained_models_phase2': None}
        }
        print(f"  => Saved {n_tr} ScenarioNets --> {out_dir}/scenario_models_phase1/")
        del t_b1, SIR_b1, p1, buf1

    print("\nPhase 1 complete for all N_ENSEMBLE values.")
    return all_results_v1v2, all_results_sn


def evaluate_mae(all_results_v1v2, all_scalers, N_ENSEMBLE_LIST, device):
    all_mae = {}

    print(f"{'ne':>5}  {'Architecture':15}  {'MAE_S':>8}  {'MAE_I':>8}  {'MAE_R':>8}")
    print("-" * 60)

    rows = []
    for ne in N_ENSEMBLE_LIST:
        scaler_y = all_scalers[ne]['scaler_y']
        mae_ne   = {}

        for arch_name, res in all_results_v1v2[ne].items():
            model = res['model_phase1']; model.eval()
            X_te  = res['X_test']; y_te = res['y_test']
            with torch.no_grad():
                pred = scaler_y.inverse_transform(model(X_te.to(device)).cpu().numpy())
            true  = scaler_y.inverse_transform(y_te.numpy())
            mae_S = mean_absolute_error(true[:,0], pred[:,0])
            mae_I = mean_absolute_error(true[:,1], pred[:,1])
            mae_R = mean_absolute_error(true[:,2], pred[:,2])
            res['mae']         = (mae_S, mae_I, mae_R)
            mae_ne[arch_name]  = (mae_S, mae_I, mae_R)
            print(f"{ne:>5}  {arch_name:15}  {mae_S:8.2f}  {mae_I:8.2f}  {mae_R:8.2f}")
            rows.append({'N_ensemble': ne, 'Architecture': arch_name,
                          'MAE_S': round(mae_S, 4), 'MAE_I': round(mae_I, 4), 'MAE_R': round(mae_R, 4)})

        # scenario-net has one network per scenario with only t as input.
        print(f"{ne:>5}  {'ScenarioNet':15}  {'N/A':>8}  {'N/A':>8}  {'N/A':>8}")
        rows.append({'N_ensemble': ne, 'Architecture': 'ScenarioNet',
                      'MAE_S': None, 'MAE_I': None, 'MAE_R': None})
        mae_ne['ScenarioNet'] = None
        all_mae[ne] = mae_ne

    import pandas as pd
    mae_df = pd.DataFrame(rows)
    mae_df.to_csv(f'{CHECKPOINTS_DIR}/mae_summary.csv', index=False)
    print(f"\nSaved --> {CHECKPOINTS_DIR}/mae_summary.csv")
    return all_mae


def run_phase2_training(all_dfs, all_results_v1v2, all_results_sn, all_scaled,
                        N_ENSEMBLE_LIST, SEED_MAP, device, _sn_batched):
    for ne in N_ENSEMBLE_LIST:
        print(f"  PHASE 2 -- N_ENSEMBLE = {ne}")

        torch.manual_seed(SEED_MAP[ne] + 100)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED_MAP[ne] + 100)

        out_dir    = f"{CHECKPOINTS_DIR}/ne{ne}"
        df         = all_dfs[ne]
        full_sc_df = all_scaled[ne]['full']

        X_full      = torch.tensor(full_sc_df[features].values, dtype=torch.float32)
        y_full      = torch.tensor(full_sc_df[targets].values,  dtype=torch.float32)
        _kw = dict(pin_memory=True, num_workers=4, persistent_workers=True)
        full_loader = DataLoader(SIRDataset(X_full, y_full), batch_size=batch_size, shuffle=True, **_kw)

        # sharedMLP and separateNN phase 2
        for arch_name, res in all_results_v1v2[ne].items():
            print(f"\n  [{ne}] {arch_name} | Phase 2  (500 epochs, full dataset)")
            model_full = SharedMLP().to(device) if arch_name == 'SharedMLP' else SeparateNNs().to(device)
            _cf2 = torch.compile(model_full)
            optimizer  = torch.optim.Adam(model_full.parameters(), lr=5e-4)
            criterion  = nn.MSELoss()

            for epoch in range(500):
                _cf2.train()
                tl = 0.0
                for xb, yb in full_loader:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    optimizer.zero_grad()
                    loss = criterion(_cf2(xb), yb)
                    loss.backward(); optimizer.step()
                    tl += loss.item() * len(xb)
                tl /= len(full_loader.dataset)

                # log every 10 epochs
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    lr_now = optimizer.param_groups[0]['lr']
                    print(f"  Ep {epoch+1:3d}/500 | train={tl:.6f} | lr={lr_now:.2e}")

            torch.save(model_full.state_dict(), f"{out_dir}/{arch_name}_phase2.pth")
            res['model_phase2'] = model_full
            print(f"  => Final train loss: {tl:.6f}  saved --> {out_dir}/{arch_name}_phase2.pth")

        # scenario-net phase 2
        torch.manual_seed(SEED_MAP[ne] + 150)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED_MAP[ne] + 150)

        print(f"\n  [{ne}] ScenarioNet | Phase 2  (3000 epochs, vmap, all 500 scenarios)")
        all_scen_ne = df[['beta','gamma']].drop_duplicates().values
        n_full_ne   = len(all_scen_ne)

        t_f_list, SIR_f_list = [], []
        for beta_k, gamma_k in all_scen_ne:
            mask = (df['beta'] == beta_k) & (df['gamma'] == gamma_k)
            t_f_list.append(df[mask]['t'].values / T_MAX)
            SIR_f_list.append(df[mask][['S','I','R']].values / N_POPULATION)

        t_bf   = torch.tensor(np.stack(t_f_list),   dtype=torch.float32, device=device).unsqueeze(-1)
        SIR_bf = torch.tensor(np.stack(SIR_f_list), dtype=torch.float32, device=device)

        mf_list   = [ScenarioNet(hidden_dim=128) for _ in range(n_full_ne)]
        pf, buf_f = stack_module_state(mf_list)
        pf    = {k: v.to(device).detach().requires_grad_(True) for k, v in pf.items()}
        buf_f = {k: v.to(device) for k, v in buf_f.items()}

        opt_f = torch.optim.Adam(list(pf.values()), lr=5e-3)
        sch_f = torch.optim.lr_scheduler.StepLR(opt_f, step_size=1000, gamma=0.2)

        print(f"  Parallel training: {n_full_ne} ScenarioNets × 3000 epochs")
        for epoch in range(3000):
            opt_f.zero_grad()
            pred_f = _sn_batched(pf, buf_f, t_bf)
            loss_f = nn.MSELoss()(pred_f, SIR_bf)
            loss_f.backward(); opt_f.step(); sch_f.step()

            if (epoch + 1) % 300 == 0:
                lr_now = opt_f.param_groups[0]['lr']
                print(f"  Epoch {epoch+1:4d}/3000 | MSE: {loss_f.item():.4e} | lr: {lr_now:.2e}")

        print(f"  => Final MSE (scaled): {loss_f.item():.4e}")
        os.makedirs(f"{out_dir}/scenario_models_phase2", exist_ok=True)
        trained_p2 = {}
        for i, (beta_k, gamma_k) in enumerate(all_scen_ne):
            net = ScenarioNet(hidden_dim=128).to(device)
            net.load_state_dict({k: v[i] for k, v in pf.items()})
            net.eval()
            trained_p2[(float(beta_k), float(gamma_k))] = net
            torch.save(net.state_dict(),
                       f"{out_dir}/scenario_models_phase2/net_b{beta_k:.6f}_g{gamma_k:.6f}.pt")

        all_results_sn[ne]['ScenarioNet']['trained_models_phase2'] = trained_p2
        print(f"  => Saved {n_full_ne} ScenarioNets --> {out_dir}/scenario_models_phase2/")
        del t_bf, SIR_bf, pf, buf_f

    print("\nPhase 2 complete for all N_ENSEMBLE values.")
