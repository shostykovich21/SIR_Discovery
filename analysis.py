import pandas as pd
import numpy as np
import os
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from sklearn.metrics import mean_absolute_error

try:
    from IPython.display import display, HTML, Image
    CAN_DISPLAY = True
except ImportError:
    CAN_DISPLAY = False

warnings.filterwarnings("ignore")

from config import RESULTS_DIR, CHECKPOINTS_DIR

# ── Spurious analysis ──────────────────────────────────────────────────────────

valid_terms = {
    'S': ['S I beta'],
    'I': ['S I beta', 'I gamma'],
    'R': ['I gamma']
}

def format_eq(terms_dict):
    if not terms_dict:
        return "0"
    terms = [f"{v:.4f} {k}" for k, v in terms_dict.items()]
    return " + ".join(terms).replace("+ -", "- ")


def run_spurious_analysis(N_ENSEMBLE_LIST):
    all_results = []

    for ne in N_ENSEMBLE_LIST:
        csv_path = f"{RESULTS_DIR}/equations/ne{ne}/equations.csv"

        df = pd.read_csv(csv_path)

        for _, row in df.iterrows():
            arch = row['arch']
            thr = int(row['threshold'])

            s_terms = {c[2:]: row[c] for c in df.columns if c.startswith('S_') and abs(row[c]) >= 0.0005}
            i_terms = {c[2:]: row[c] for c in df.columns if c.startswith('I_') and abs(row[c]) >= 0.0005}
            r_terms = {c[2:]: row[c] for c in df.columns if c.startswith('R_') and abs(row[c]) >= 0.0005}

            # Keep essential physics filter so empty equations are not ranked
            if ('S I beta' not in s_terms or
                'S I beta' not in i_terms or
                'I gamma' not in i_terms or
                'I gamma' not in r_terms):
                continue

            spurious_score = 0.0

            for term, val in s_terms.items():
                if term not in valid_terms['S']:
                    spurious_score += abs(val)

            for term, val in i_terms.items():
                if term not in valid_terms['I']:
                    spurious_score += abs(val)

            for term, val in r_terms.items():
                if term not in valid_terms['R']:
                    spurious_score += abs(val)

            all_results.append({
                'N_ensemble': ne,
                'Architecture': arch,
                'Threshold': thr,
                'Spurious_Score': round(spurious_score, 5),
                'Equation_S': format_eq(s_terms),
                'Equation_I': format_eq(i_terms),
                'Equation_R': format_eq(r_terms)
            })

    if all_results:
        # Sort by Spurious Score
        res_df = pd.DataFrame(all_results).sort_values(by=['Spurious_Score'])
        res_df.insert(0, 'Rank', range(1, len(res_df) + 1))

        output_dir = f"{RESULTS_DIR}/spurious_analysis"
        os.makedirs(output_dir, exist_ok=True)

        # Save formatted rankings to CSV
        out_csv = f"{output_dir}/spurious_rankings.csv"
        res_df.to_csv(out_csv, index=False)

        print("\n" + "="*100)
        print("EQUATIONS RANKED BY SPURIOUS SCORE (LOWEST TO HIGHEST)")
        print("="*100)

        for _, r in res_df.iterrows():
            print(f"\nRank #{r['Rank']:02d} | {r['Architecture']} | N={r['N_ensemble']} | Thr={r['Threshold']}")
            print("-" * 100)
            print(f"  S' = {r['Equation_S']}")
            print(f"  I' = {r['Equation_I']}")
            print(f"  R' = {r['Equation_R']}")
            print(f"  Spurious Score: {r['Spurious_Score']:.5f}")

        print(f"\n[+] Full ranking successfully saved to {out_csv}")

        # Tertile Analysis & Chart Generation (Top 33%, Mid 33%, Bottom 33%)
        n_total = len(res_df)
        if n_total > 0:
            tertile_size = max(1, n_total // 3)

            fig, axes = plt.subplots(3, 2, figsize=(14, 18))
            tertile_labels = ["Top 33% (Best Performing)", "Middle 33%", "Bottom 33% (Worst Performing)"]

            for i in range(3):
                start_idx = i * tertile_size
                end_idx = (i + 1) * tertile_size if i < 2 else n_total
                tertile_df = res_df.iloc[start_idx:end_idx]

                if tertile_df.empty:
                    continue

                score_min = tertile_df['Spurious_Score'].min()
                score_max = tertile_df['Spurious_Score'].max()
                label = tertile_labels[i]

                # Architecture Distribution Pie Chart
                arch_counts = tertile_df['Architecture'].value_counts()
                axes[i, 0].pie(arch_counts, labels=arch_counts.index, autopct='%1.1f%%',
                               startangle=140, colors=plt.cm.Set2.colors,
                               wedgeprops={'edgecolor': 'white', 'linewidth': 1})
                axes[i, 0].set_title(f"Architecture Dominance: {label}\nScore Range: {score_min:.4f} - {score_max:.4f}")

                # N_ensemble Distribution Pie Chart
                ne_counts = tertile_df['N_ensemble'].value_counts()
                axes[i, 1].pie(ne_counts, labels=[f"N={idx}" for idx in ne_counts.index], autopct='%1.1f%%',
                               startangle=140, colors=plt.cm.Pastel1.colors,
                               wedgeprops={'edgecolor': 'white', 'linewidth': 1})
                axes[i, 1].set_title(f"N_ensemble Dominance: {label}\nScore Range: {score_min:.4f} - {score_max:.4f}")

            plt.suptitle("Spurious Score Analysis in terms of Architecture and Ensemble Size", fontsize=16, y=0.98, fontweight='bold')

            chart_path = f"{output_dir}/charts.png"
            plt.savefig(chart_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"[+] Tertile analysis charts saved to {chart_path}")

    else:
        print("No valid equations found. Check directory paths and physics filters.")


# ── OOD evaluation ────────────────────────────────────────────────────────────

def evaluate_feature(feat_str, S, I, R, beta, gamma):
    if feat_str is None: return 0.0
    feat = str(feat_str).strip()
    if feat in ('1', 'const', 'constant'): return 1.0
    val = 1.0
    var_map = {'S': S, 'I': I, 'R': R, 'beta': beta, 'gamma': gamma}
    tokens = [p for p in feat.replace('*', ' ').split() if p]
    for term in tokens:
        try:
            val *= float(term); continue
        except Exception: pass
        if '^' in term:
            base, exp = term.split('^')
            val *= (var_map[base.strip()] ** int(exp))
        else:
            val *= var_map[term]
    return val

def sindy_ode_raw(y, t, beta, gamma, eqs):
    S, I, R = y
    dS, dI, dR = 0.0, 0.0, 0.0
    for feat, coef in eqs[0].items(): dS += float(coef) * evaluate_feature(feat, S, I, R, beta, gamma)
    for feat, coef in eqs[1].items(): dI += float(coef) * evaluate_feature(feat, S, I, R, beta, gamma)
    for feat, coef in eqs[2].items(): dR += float(coef) * evaluate_feature(feat, S, I, R, beta, gamma)
    return [dS, dI, dR]

def score_equation_mae_sir(eqs, test_points, gt_data, y0):
    mae_S_list, mae_I_list, mae_R_list = [], [], []
    for (b, g), (t_eval, true_S, true_I, true_R) in zip(test_points, gt_data):
        try:
            y_pred = odeint(sindy_ode_raw, y0, t_eval, args=(b, g, eqs), atol=1e-8, rtol=1e-6)
            if np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)) or np.any(y_pred > 1e6) or np.any(y_pred < -1e6):
                return float('inf')
            mae_S_list.append(mean_absolute_error(true_S, y_pred[:, 0]))
            mae_I_list.append(mean_absolute_error(true_I, y_pred[:, 1]))
            mae_R_list.append(mean_absolute_error(true_R, y_pred[:, 2]))
        except Exception:
            return float('inf')
    if len(mae_S_list) == 0: return float('inf')
    return float(np.mean([np.mean(mae_S_list), np.mean(mae_I_list), np.mean(mae_R_list)]))


def _safe_float(x):
    try: return float(x)
    except Exception: return float('nan')


def print_text_ranking(df_ranked, metric_col, title, k=10):
    if df_ranked is None or len(df_ranked) == 0:
        print(f"\n{title}\n(No stable equations found)")
        return
    print("\n" + "="*80)
    print(f" {title}")
    print("="*80)
    for rank, (_, r) in enumerate(df_ranked.head(k).iterrows(), start=1):
        print(f"\nRank #{rank:02d} | {r['Architecture']} | N={int(r['N_Ens'])} | Thr={int(r['Threshold'])}")
        print(f"  S' = {format_eq(r['S_terms'])}")
        print(f"  I' = {format_eq(r['I_terms'])}")
        print(f"  R' = {format_eq(r['R_terms'])}")
        print(f"  MAE: {r[metric_col]:.4f} | Spurious Score: {r['Spurious_Score']:.5f} | Terms: {int(r['Extracted_Terms'])}")


def plot_4_examples(eqs, data_bundles, title, save_path, y0):
    titles = ["OOD 1: High β, Low γ", "OOD 2: Low β, High γ", "OOD 3: High β, High γ", "OOD 4: Low β, Low γ"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    for j in range(4):
        ax = axes[j]
        pts, gts = data_bundles[j]
        b_val, g_val = pts[0]
        t_eval, S_gt, I_gt, R_gt = gts[0]

        try:
            y_pred = odeint(sindy_ode_raw, y0, t_eval, args=(b_val, g_val, eqs), atol=1e-8, rtol=1e-6)
            predS, predI, predR = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]
        except Exception:
            predS = predI = predR = np.full_like(t_eval, np.nan)

        ax.plot(t_eval, S_gt, 'b-', alpha=0.6, lw=2, label='S (GT)' if j==0 else "")
        ax.plot(t_eval, I_gt, 'r-', alpha=0.6, lw=2, label='I (GT)' if j==0 else "")
        ax.plot(t_eval, R_gt, 'g-', alpha=0.6, lw=2, label='R (GT)' if j==0 else "")
        ax.plot(t_eval, predS, 'b--', lw=2, label='S (Pred)' if j==0 else "")
        ax.plot(t_eval, predI, 'r--', lw=2, label='I (Pred)' if j==0 else "")
        ax.plot(t_eval, predR, 'g--', lw=2, label='R (Pred)' if j==0 else "")

        ax.set_title(f"{titles[j]}\nβ={b_val:.3f}, γ={g_val:.3f}", fontsize=11)
        ax.set_xlabel('Time')
        if j == 0: ax.set_ylabel('Population')
        ax.grid(True, alpha=0.3)

    fig.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98), ncol=6, fontsize=10)
    plt.tight_layout()
    fig.subplots_adjust(top=0.75)
    fig.savefig(save_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def run_ood_evaluation(N_ENSEMBLE_LIST, run_gillespie_ensemble_fn,
                       TEST_N_RUNS=200, NUM_TEST_POINTS=100):
    T_MAX = 50.0
    BASE_OUT_DIR = f"{RESULTS_DIR}/ood_final_test"
    scenario_dirs = {
        'OOD1': f"{BASE_OUT_DIR}/explosive_spread",
        'OOD2': f"{BASE_OUT_DIR}/fast_die_out",
        'OOD3': f"{BASE_OUT_DIR}/high_turnover",
        'OOD4': f"{BASE_OUT_DIR}/slow_burn",
        'OVERALL': f"{BASE_OUT_DIR}/overall"
    }
    PLOTS_DIR = f"{scenario_dirs['OVERALL']}/plots"

    for d in scenario_dirs.values():
        os.makedirs(d, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    OOD1_BETA = (1.1, 1.5); OOD1_GAMMA = (0.01, 0.09)
    OOD2_BETA = (0.1, 0.4); OOD2_GAMMA = (0.4, 0.7)
    OOD3_BETA = (1.5, 2.0); OOD3_GAMMA = (0.5, 0.9)
    OOD4_BETA = (0.1, 0.3); OOD4_GAMMA = (0.01, 0.05)

    np.random.seed(42)
    ood1_pts = [(np.random.uniform(*OOD1_BETA), np.random.uniform(*OOD1_GAMMA)) for _ in range(NUM_TEST_POINTS)]
    ood2_pts = [(np.random.uniform(*OOD2_BETA), np.random.uniform(*OOD2_GAMMA)) for _ in range(NUM_TEST_POINTS)]
    ood3_pts = [(np.random.uniform(*OOD3_BETA), np.random.uniform(*OOD3_GAMMA)) for _ in range(NUM_TEST_POINTS)]
    ood4_pts = [(np.random.uniform(*OOD4_BETA), np.random.uniform(*OOD4_GAMMA)) for _ in range(NUM_TEST_POINTS)]

    y0 = [995.0, 5.0, 0.0]

    print(f"Generating trajectories for 4 OOD sets ({NUM_TEST_POINTS} scenarios each)...")
    gt_ood1 = [run_gillespie_ensemble_fn(*y0, b, g, T_MAX, TEST_N_RUNS) for b, g in ood1_pts]
    gt_ood2 = [run_gillespie_ensemble_fn(*y0, b, g, T_MAX, TEST_N_RUNS) for b, g in ood2_pts]
    gt_ood3 = [run_gillespie_ensemble_fn(*y0, b, g, T_MAX, TEST_N_RUNS) for b, g in ood3_pts]
    gt_ood4 = [run_gillespie_ensemble_fn(*y0, b, g, T_MAX, TEST_N_RUNS) for b, g in ood4_pts]

    results = []
    print("Evaluating SINDy equations against all 4 OOD tests...")

    for NE in N_ENSEMBLE_LIST:
        csv_path = f"{RESULTS_DIR}/equations/ne{NE}/equations.csv"
        if not os.path.exists(csv_path): continue
        df = pd.read_csv(csv_path)

        for _, row in df.iterrows():
            arch = row.get('arch', row.get('Architecture'))
            try: thr = int(row.get('threshold', row.get('Threshold', 0)))
            except Exception: thr = 0

            s_terms, i_terms, r_terms = {}, {}, {}
            for c in df.columns:
                if not isinstance(c, str): continue
                try: val = float(row[c])
                except Exception: continue
                if c.startswith('S_') and abs(val) >= 0.0005: s_terms[c[2:]] = val
                if c.startswith('I_') and abs(val) >= 0.0005: i_terms[c[2:]] = val
                if c.startswith('R_') and abs(val) >= 0.0005: r_terms[c[2:]] = val

            if len(s_terms) == 0 and len(i_terms) == 0 and len(r_terms) == 0: continue
            eqs = (s_terms, i_terms, r_terms)

            if ('S I beta' not in s_terms or 'S I beta' not in i_terms or 'I gamma' not in i_terms or 'I gamma' not in r_terms):
                continue

            # Calculate spurious score
            spurious_score = 0.0
            for term, val in s_terms.items():
                if term not in valid_terms['S']: spurious_score += abs(val)
            for term, val in i_terms.items():
                if term not in valid_terms['I']: spurious_score += abs(val)
            for term, val in r_terms.items():
                if term not in valid_terms['R']: spurious_score += abs(val)

            o1_avg = score_equation_mae_sir(eqs, ood1_pts, gt_ood1, y0)
            o2_avg = score_equation_mae_sir(eqs, ood2_pts, gt_ood2, y0)
            o3_avg = score_equation_mae_sir(eqs, ood3_pts, gt_ood3, y0)
            o4_avg = score_equation_mae_sir(eqs, ood4_pts, gt_ood4, y0)
            overall_avg = float(np.mean([o1_avg, o2_avg, o3_avg, o4_avg]))

            results.append({
                'N_Ens': NE, 'Architecture': arch, 'Threshold': thr,
                'OOD1_MAE': o1_avg, 'OOD2_MAE': o2_avg, 'OOD3_MAE': o3_avg, 'OOD4_MAE': o4_avg,
                'OVERALL_MAE': overall_avg,
                'Spurious_Score': round(spurious_score, 5),
                'Extracted_Terms': len(s_terms) + len(i_terms) + len(r_terms),
                'S_terms': s_terms, 'I_terms': i_terms, 'R_terms': r_terms
            })

    if len(results) == 0:
        print("No equations survived.")
        return

    res_df = pd.DataFrame(results)

    ood1_df    = res_df[res_df['OOD1_MAE']    != float('inf')].sort_values('OOD1_MAE')
    ood2_df    = res_df[res_df['OOD2_MAE']    != float('inf')].sort_values('OOD2_MAE')
    ood3_df    = res_df[res_df['OOD3_MAE']    != float('inf')].sort_values('OOD3_MAE')
    ood4_df    = res_df[res_df['OOD4_MAE']    != float('inf')].sort_values('OOD4_MAE')
    overall_df = res_df[res_df['OVERALL_MAE'] != float('inf')].sort_values('OVERALL_MAE')

    ood1_df.to_csv(   f"{scenario_dirs['OOD1']}/rankings.csv",    index=False)
    ood2_df.to_csv(   f"{scenario_dirs['OOD2']}/rankings.csv",    index=False)
    ood3_df.to_csv(   f"{scenario_dirs['OOD3']}/rankings.csv",    index=False)
    ood4_df.to_csv(   f"{scenario_dirs['OOD4']}/rankings.csv",    index=False)
    overall_df.to_csv(f"{scenario_dirs['OVERALL']}/rankings.csv", index=False)

    print_text_ranking(ood1_df, 'OOD1_MAE', "TOP 10: OOD 1 (Explosive Spread)")
    print_text_ranking(ood2_df, 'OOD2_MAE', "TOP 10: OOD 2 (Fast Die-out)")
    print_text_ranking(ood3_df, 'OOD3_MAE', "TOP 10: OOD 3 (High Turnover)")
    print_text_ranking(ood4_df, 'OOD4_MAE', "TOP 10: OOD 4 (Slow Burn)")

    # Top 20 overall with plots
    data_bundles = [(ood1_pts, gt_ood1), (ood2_pts, gt_ood2), (ood3_pts, gt_ood3), (ood4_pts, gt_ood4)]

    print("\n" + "="*100)
    print(f" TOP 20 EQUATIONS BY OVERALL AVERAGE OOD PERFORMANCE")
    print("="*100)

    for rank, (_, r) in enumerate(overall_df.head(20).iterrows(), start=1):
        arch, ne, thr = r['Architecture'], int(r['N_Ens']), int(r['Threshold'])

        print(f"\nRANK #{rank:02d} | {arch} | N={ne} | Threshold={thr}")
        print("-" * 100)
        print(f"  S' = {format_eq(r['S_terms'])}")
        print(f"  I' = {format_eq(r['I_terms'])}")
        print(f"  R' = {format_eq(r['R_terms'])}")
        print(f"  Spurious Score: {r['Spurious_Score']:.5f} | Extracted Terms: {int(r['Extracted_Terms'])}")
        print(f"  OOD1={_safe_float(r['OOD1_MAE']):.4f}  OOD2={_safe_float(r['OOD2_MAE']):.4f}  "
              f"OOD3={_safe_float(r['OOD3_MAE']):.4f}  OOD4={_safe_float(r['OOD4_MAE']):.4f}  "
              f"OVERALL={_safe_float(r['OVERALL_MAE']):.4f}")

        eqs = (r['S_terms'], r['I_terms'], r['R_terms'])
        title = f"Rank #{rank:02d} | {arch} (N={ne}, Thr={thr}) | Overall MAE: {r['OVERALL_MAE']:.2f}"
        save_name = f"{PLOTS_DIR}/rank{rank:02d}_{arch}_n_ensemble_{ne}_thr{thr}.png"

        plot_4_examples(eqs, data_bundles, title, save_name, y0)

    print(f"\n...full results stored at {scenario_dirs['OVERALL']}/rankings.csv")


def run_ood_visualization():
    csv_path   = f"{RESULTS_DIR}/ood_final_test/overall/rankings.csv"
    output_dir = f"{RESULTS_DIR}/ood_final_test/overall"

    if not os.path.exists(csv_path):
        print(f"Could not find {csv_path}. Please ensure the OOD evaluation ran successfully.")
        return

    df = pd.read_csv(csv_path)
    n_total = len(df)

    if n_total == 0:
        print("The CSV is empty. No equations survived.")
        return

    # A lower spurious score is mathematically better
    def categorize_score(s):
        if s <= 0.15:
            return 'Best (Low: <=0.15)'
        elif s <= 0.20:
            return 'Mid Score (0.15 - 0.20)'
        else:
            return 'Worst (High: >0.20)'

    df['Spurious_Category'] = df['Spurious_Score'].apply(categorize_score)

    tertile_size = max(1, n_total // 3)

    fig, axes = plt.subplots(3, 3, figsize=(22, 18))
    tertile_labels = ["Top 33% (Best Generalization)", "Middle 33%", "Bottom 33% (Worst Generalization)"]

    score_colors = {
        'Best (Low: <=0.15)': '#82E0AA',
        'Mid Score (0.15 - 0.20)': '#F7DC6F',
        'Worst (High: >0.20)': '#F1948A'
    }

    for i in range(3):
        start_idx = i * tertile_size
        end_idx = (i + 1) * tertile_size if i < 2 else n_total
        tertile_df = df.iloc[start_idx:end_idx]

        if tertile_df.empty:
            continue

        mae_min = tertile_df['OVERALL_MAE'].min()
        mae_max = tertile_df['OVERALL_MAE'].max()
        label = tertile_labels[i]

        # 1. Architecture Distribution Pie Chart
        arch_counts = tertile_df['Architecture'].value_counts()
        axes[i, 0].pie(arch_counts, labels=arch_counts.index, autopct='%1.1f%%',
                       startangle=140, colors=plt.cm.Set2.colors,
                       wedgeprops={'edgecolor': 'white', 'linewidth': 1})
        axes[i, 0].set_title(f"Architecture Dominance: {label}\nAvg OOD MAE Range: {mae_min:.2f} - {mae_max:.2f}")

        # 2. N_ensemble Distribution Pie Chart
        ne_counts = tertile_df['N_Ens'].astype(int).value_counts()
        axes[i, 1].pie(ne_counts, labels=[f"N={idx}" for idx in ne_counts.index], autopct='%1.1f%%',
                       startangle=140, colors=plt.cm.Pastel1.colors,
                       wedgeprops={'edgecolor': 'white', 'linewidth': 1})
        axes[i, 1].set_title(f"N_ensemble Dominance: {label}\nAvg OOD MAE Range: {mae_min:.2f} - {mae_max:.2f}")

        # 3. Spurious Score Distribution Pie Chart
        score_counts = tertile_df['Spurious_Category'].value_counts()
        pie_colors = [score_colors.get(cat, '#D3D3D3') for cat in score_counts.index]

        axes[i, 2].pie(score_counts, labels=score_counts.index, autopct='%1.1f%%',
                       startangle=140, colors=pie_colors,
                       wedgeprops={'edgecolor': 'white', 'linewidth': 1})
        axes[i, 2].set_title(f"Spurious Score Dominance: {label}\nAvg OOD MAE Range: {mae_min:.2f} - {mae_max:.2f}")

    plt.suptitle("Out-of-Distribution (OOD) Extrapolation: Performance Breakdown", fontsize=18, y=0.96, fontweight='bold')

    chart_path = f"{output_dir}/extrapolation_tertile_charts.png"
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"[+] Extrapolation tertile charts successfully saved to: {chart_path}")
