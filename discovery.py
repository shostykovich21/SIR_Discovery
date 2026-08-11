import warnings
import io
import sys
import glob as _glob
import os
import pandas as pd
import pysindy as ps

warnings.filterwarnings('ignore', category=UserWarning, module='pysindy')

from config import CHECKPOINTS_DIR, RESULTS_DIR

THRESHOLDS = [400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 1000]
ARCHS      = ['SharedMLP', 'SeparateNNs', 'ScenarioNet']


def run_sindy_discovery(N_ENSEMBLE_LIST):
    for NE in N_ENSEMBLE_LIST:
        print(f"\nN_ENSEMBLE = {NE}")

        save_dir      = f"{RESULTS_DIR}/equations/ne{NE}/"
        os.makedirs(save_dir, exist_ok=True)

        csv_rows      = []
        feature_names = None

        for ARCH in ARCHS:
            disc       = pd.read_csv(f"{CHECKPOINTS_DIR}/ne{NE}/discovery_{ARCH}.csv")
            disc_clean = disc[disc['I'] > 5]
            X_s   = disc_clean[['S', 'I', 'beta', 'gamma']].values
            dot_X = disc_clean[['dS_dt', 'dI_dt', 'dR_dt']].values
            print(f"  {ARCH}  ({len(disc_clean):,} rows after I>5 filter)")

            txt_blocks = [f"N_ENSEMBLE={NE} | {ARCH}\n" + "="*60]

            for thr in THRESHOLDS:
                sindy = ps.SINDy(
                    feature_library=ps.PolynomialLibrary(degree=3, include_bias=False),
                    optimizer=ps.STLSQ(threshold=thr, normalize_columns=True, max_iter=100),
                )
                sindy.fit(X_s, t=1.0, x_dot=dot_X, feature_names=['S', 'I', 'beta', 'gamma'])

                if feature_names is None:
                    feature_names = sindy.get_feature_names()

                buf = io.StringIO()
                old_stdout, sys.stdout = sys.stdout, buf
                sindy.print(lhs=["(S)'", "(I)'", "(R)'"], precision=3)
                sys.stdout = old_stdout
                eq_str = buf.getvalue()

                txt_blocks.append(f"\n--- threshold={thr} ---\n{eq_str}")
                eq_lines = [l for l in eq_str.split('\n') if l.strip()]
                print(f"    thr={thr:4d}")
                for l in eq_lines:
                    print(f"      {l}")

                coeffs = sindy.coefficients()
                row = {'NE': NE, 'arch': ARCH, 'threshold': thr}
                for fi, fn in enumerate(feature_names):
                    row[f'S_{fn}'] = float(coeffs[0, fi])
                    row[f'I_{fn}'] = float(coeffs[1, fi])
                    row[f'R_{fn}'] = float(coeffs[2, fi])
                csv_rows.append(row)

            txt_path = f"{save_dir}/{ARCH}.txt"
            with open(txt_path, 'w') as fp:
                fp.write('\n'.join(txt_blocks))
            print(f"  saved {txt_path}")

        # save csv for this ne
        df_ne    = pd.DataFrame(csv_rows)
        csv_path = f"{save_dir}/equations.csv"
        df_ne.to_csv(csv_path, index=False)
        print(f"  saved {csv_path}  ({len(df_ne)} rows x {len(df_ne.columns)} cols)")

        # validate structure: correct row count + all threshold blocks present in each txt
        ok = True
        df_chk  = pd.read_csv(csv_path)
        n_exp   = len(ARCHS) * len(THRESHOLDS)   # 39

        if len(df_chk) != n_exp:
            print(f"  validation FAIL: CSV has {len(df_chk)} rows, expected {n_exp}")
            ok = False
        else:
            print(f"  validation: CSV {df_chk.shape[0]} rows x {df_chk.shape[1]} cols  OK")

        for arch in ARCHS:
            with open(f"{save_dir}/{arch}.txt") as f:
                content = f.read()
            missing = [t for t in THRESHOLDS if f"--- threshold={t} ---" not in content]
            if missing:
                print(f"  validation FAIL: {arch}.txt missing thresholds {missing}")
                ok = False
            else:
                print(f"  validation: {arch}.txt  all {len(THRESHOLDS)} threshold blocks present  OK")

        old_txts = _glob.glob(f"{save_dir}/*_thr*.txt")
        if ok:
            for p in old_txts:
                os.remove(p)
            if old_txts:
                print(f"  deleted {len(old_txts)} old per-threshold files")
            print(f"  done: {save_dir}/")
        else:
            print(f"  validation failed  old per-threshold files kept")

    print("\nSINDy sweep complete.")
