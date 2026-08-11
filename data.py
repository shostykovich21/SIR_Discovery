import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from config import features, targets, CHECKPOINTS_DIR


def prepare_splits_and_scalers(all_dfs, N_ENSEMBLE_LIST):
    all_splits  = {}
    all_scalers = {}
    all_scaled  = {}

    for ne in N_ENSEMBLE_LIST:
        df      = all_dfs[ne]
        out_dir = f"{CHECKPOINTS_DIR}/ne{ne}"
        s1_dir  = f"{out_dir}/step1_splits"
        s2_dir  = f"{out_dir}/step2_normalization"
        os.makedirs(s1_dir, exist_ok=True)
        os.makedirs(s2_dir, exist_ok=True)

        # stratified split by R0
        uniq           = df[['beta', 'gamma']].drop_duplicates().reset_index(drop=True)
        uniq['R0']     = uniq['beta'] / uniq['gamma']
        uniq['R0_bin'] = pd.qcut(uniq['R0'], q=5, labels=False)

        tv_sc, test_sc   = train_test_split(uniq, test_size=0.10,
                                             stratify=uniq['R0_bin'], random_state=42)
        train_sc, val_sc = train_test_split(tv_sc, test_size=0.15/0.90,
                                             stratify=tv_sc['R0_bin'], random_state=42)

        train_df = df.merge(train_sc[['beta', 'gamma']], on=['beta', 'gamma'], how='inner')
        val_df   = df.merge(val_sc[['beta', 'gamma']],   on=['beta', 'gamma'], how='inner')
        test_df  = df.merge(test_sc[['beta', 'gamma']],  on=['beta', 'gamma'], how='inner')

        train_df.to_csv(f"{s1_dir}/sir_train_set.csv", index=False)
        val_df.to_csv(  f"{s1_dir}/sir_val_set.csv",   index=False)
        test_df.to_csv( f"{s1_dir}/sir_test_set.csv",  index=False)

        # phase-1 scaler: fit on train
        scaler_X = MinMaxScaler(); scaler_y = MinMaxScaler()

        train_sc_df            = train_df.copy()
        train_sc_df[features]  = scaler_X.fit_transform(train_df[features])
        train_sc_df[targets]   = scaler_y.fit_transform(train_df[targets])

        val_sc_df              = val_df.copy()
        val_sc_df[features]    = scaler_X.transform(val_df[features])
        val_sc_df[targets]     = scaler_y.transform(val_df[targets])

        test_sc_df             = test_df.copy()
        test_sc_df[features]   = scaler_X.transform(test_df[features])
        test_sc_df[targets]    = scaler_y.transform(test_df[targets])

        train_sc_df.to_csv(f"{s2_dir}/sir_train_scaled.csv", index=False)
        val_sc_df.to_csv(  f"{s2_dir}/sir_val_scaled.csv",   index=False)
        test_sc_df.to_csv( f"{s2_dir}/sir_test_scaled.csv",  index=False)
        joblib.dump(scaler_X, f"{out_dir}/scaler_X.pkl")
        joblib.dump(scaler_y, f"{out_dir}/scaler_y.pkl")

        # phase-2 scaler: fit on full dataset
        scaler_X_full = MinMaxScaler(); scaler_y_full = MinMaxScaler()

        full_sc_df             = df.copy()
        full_sc_df[features]   = scaler_X_full.fit_transform(df[features])
        full_sc_df[targets]    = scaler_y_full.fit_transform(df[targets])

        full_sc_df.to_csv(f"{s2_dir}/sir_full_scaled.csv", index=False)
        joblib.dump(scaler_X_full, f"{out_dir}/scaler_X_full.pkl")
        joblib.dump(scaler_y_full, f"{out_dir}/scaler_y_full.pkl")

        # leakage check
        tr_ids = set(train_df[['beta','gamma']].itertuples(index=False, name=None))
        va_ids = set(val_df[['beta','gamma']].itertuples(index=False, name=None))
        te_ids = set(test_df[['beta','gamma']].itertuples(index=False, name=None))
        overlaps = len(tr_ids & te_ids) + len(tr_ids & va_ids) + len(va_ids & te_ids)
        print(f"  Leakage check : {'PASS' if overlaps == 0 else 'FAIL'}")
        print(f"  Train: {len(train_sc):3d} scen | Val: {len(val_sc):3d} scen | Test: {len(test_sc):3d} scen")

        all_splits[ne]  = {'train': train_df, 'val': val_df, 'test': test_df,
                            'train_sc': train_sc, 'val_sc': val_sc, 'test_sc': test_sc}
        all_scalers[ne] = {'scaler_X': scaler_X, 'scaler_y': scaler_y,
                            'scaler_X_full': scaler_X_full, 'scaler_y_full': scaler_y_full}
        all_scaled[ne]  = {'train': train_sc_df, 'val': val_sc_df,
                            'test': test_sc_df, 'full': full_sc_df}

    print("All splits and scalers ready.")
    return all_splits, all_scalers, all_scaled
