import os
import sys
os.environ["TF_DETERMINISTIC_OPS"] = "1"  # make TensorFlow results reproducible given the seed

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
from causal_nets import causal_net_estimate

SEED = 42
os.makedirs('results', exist_ok=True)

# run everything by default, or only some parts: python simulation.py rct first_stage spending other_specs rd_structure
PARTS = sys.argv[1:] or ['rct', 'first_stage', 'spending', 'other_specs', 'rd_structure']

# network structures and optimization methods compared in the report (Table 1)
spec = [([60, 30], 'Adam'), ([30, 30, 30], 'Adam'), ([60, 30, 30], 'Adam'), ([100, 100], 'Adam'),
        ([30, 30], 'Adam'), ([40, 20], 'Adam'), ([60, 30], 'RMSprop'), ([60, 30], 'GradientDescent')]
main_spec = spec[0]


### helper functions

def dnn_scores(X, T, Y, hidden_layers, optimizer, estimate_ps=False, stratify=False, scale=True):
    # Fit one causal DNN and return the individual scores psi_1 - psi_0; their mean is the ATE
    if scale:
        X = StandardScaler().fit_transform(X)
    X_train, X_valid, T_train, T_valid, Y_train, Y_valid = train_test_split(
        X, T, Y, test_size=0.2, random_state=42, stratify=T if stratify else None)
    tf.keras.utils.set_random_seed(SEED)
    tau_pred, mu0_pred, prob_t_pred, psi_0, psi_1, history, history_ps = causal_net_estimate(
        [X_train, T_train, Y_train], [X_valid, T_valid, Y_valid], [X, T, Y], hidden_layers,
        dropout_rates=None, batch_size=None, alpha=0., r_par=0., optimizer=optimizer, learning_rate=0.0009,
        max_epochs_without_change=30, max_nepochs=10000, seed=SEED, estimate_ps=estimate_ps, verbose=False,
        hidden_layer_sizes_t=hidden_layers, seed_t=SEED)
    return np.asarray(psi_1 - psi_0).ravel()


def cluster_var(IF, clusters):
    # Variance of mean(IF), clustered on one or two dimensions (Cameron, Gelbach and Miller, 2011)
    e = pd.Series(IF - IF.mean())
    n = len(e)
    v = lambda ids: (e.groupby(np.asarray(ids)).sum() ** 2).sum() / n ** 2
    if len(clusters) == 1:
        return v(clusters[0])
    a, b = (np.asarray(c).astype(str) for c in clusters)
    return v(a) + v(b) - v(np.char.add(np.char.add(a, '_'), b))


def summarize(IF, clusters):
    # ATE, clustered standard error, 95% confidence interval, and the iid standard error used in the 2021 code
    ate = IF.mean()
    se = np.sqrt(cluster_var(IF, clusters))
    return dict(ate=ate, se=se, ci_low=ate - norm.ppf(0.975) * se, ci_high=ate + norm.ppf(0.975) * se,
                se_iid=np.std(IF) / np.sqrt(len(IF)))


def wald(IF_Y, IF_D, clusters):
    # Wald estimate = reduced form / first stage, with a delta-method SE and the Anderson-Rubin confidence set
    rf, fs = IF_Y.mean(), IF_D.mean()
    theta = rf / fs
    se = np.sqrt(cluster_var((IF_Y - theta * IF_D) / fs, clusters))
    # AR set: all theta0 with mean(IF_Y - theta0*IF_D)^2 <= c^2 * Var(mean(IF_Y - theta0*IF_D)), a quadratic in theta0
    c2 = norm.ppf(0.975) ** 2
    Vyy, Vdd = cluster_var(IF_Y, clusters), cluster_var(IF_D, clusters)
    Vyd = (cluster_var(IF_Y + IF_D, clusters) - Vyy - Vdd) / 2
    qa, qb, qc = fs ** 2 - c2 * Vdd, -2 * (rf * fs - c2 * Vyd), rf ** 2 - c2 * Vyy
    disc = qb ** 2 - 4 * qa * qc
    if qa > 0 and disc >= 0:  # bounded interval (strong enough first stage)
        ar = sorted([(-qb - np.sqrt(disc)) / (2 * qa), (-qb + np.sqrt(disc)) / (2 * qa)])
    else:  # unbounded set: report as infinite
        ar = [-np.inf, np.inf]
    return dict(ate=theta, se=se, ci_low=theta - norm.ppf(0.975) * se, ci_high=theta + norm.ppf(0.975) * se,
                reduced_form=rf, first_stage=fs, first_stage_t=fs / np.sqrt(Vdd), ar_low=ar[0], ar_high=ar[1])


def linear_iv(df, y, d, exog, clusters, z=None):
    # OLS (z=None) or 2SLS of y on d with exogenous controls; clustered SE on the coefficient of d
    n = len(df)
    W = np.column_stack([np.ones(n), df[exog].to_numpy()])
    X = np.column_stack([df[d].to_numpy(), W])
    Z = X if z is None else np.column_stack([df[z].to_numpy(), W])
    Xh = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    b = np.linalg.solve(Xh.T @ X, Xh.T @ df[y].to_numpy())
    u = df[y].to_numpy() - X @ b
    A = np.linalg.pinv(Xh.T @ Xh)
    S = Xh * u[:, None]
    meat = lambda ids: (lambda g: g.T @ g)(pd.DataFrame(S).groupby(np.asarray(ids)).sum().to_numpy())
    if len(clusters) == 1:
        M = meat(clusters[0])
    else:
        a, c = (np.asarray(x).astype(str) for x in clusters)
        M = meat(a) + meat(c) - meat(np.char.add(np.char.add(a, '_'), c))
    se = np.sqrt((A @ M @ A)[0, 0])
    out = dict(ate=b[0], se=se, ci_low=b[0] - norm.ppf(0.975) * se, ci_high=b[0] + norm.ppf(0.975) * se)
    if z is not None:  # also report the reduced form and the first stage (OLS on the instrument)
        fs = linear_iv(df, d, z, exog, clusters)
        out.update(reduced_form=linear_iv(df, y, z, exog, clusters)['ate'], first_stage=fs['ate'],
                   first_stage_t=fs['ate'] / fs['se'])
    return out


def run_grid(df, y, t, x, clusters, specs, stratify=False, **kwargs):
    # Run the causal DNN for every (hidden layers, optimizer) pair
    rows = []
    for i, (hidden_layers, optimizer) in enumerate(specs, start=1):
        IF = dnn_scores(df[x].to_numpy(), df[[t]].to_numpy(), df[[y]].to_numpy(), hidden_layers, optimizer,
                        stratify=stratify, **kwargs)
        rows.append(dict(model=i, hidden_layers=str(hidden_layers), optimizer=optimizer, **summarize(IF, clusters)))
        print(f'  {y} ~ {t} | model {i} {hidden_layers} {optimizer}: ATE={rows[-1]["ate"]:.3f}', flush=True)
    return rows


### First Exercise, random assignment
EDU_KEN = pd.read_csv('data/kenya.csv', sep="\t")
# I am targeting the results from table 2 column 2 (total score), thus take out the variables in the regression model
# accordingly to be included in the analysis. Treatment was randomized at the school level, so SEs are clustered by school.
KEN_X = ['girl', 'percentile', 'agetest', 'etpteacher']

for name, outcome in [] if 'rct' not in PARTS else [('rct_short_term', 'stdR_totalscore'), ('rct_long_term', 'stdR_r2_totalscore')]:
    KEN_working = EDU_KEN[[outcome, 'tracking', 'schoolid'] + KEN_X].dropna().reset_index(drop=True)
    clusters = [KEN_working['schoolid']]
    rows = [dict(model='OLS', **linear_iv(KEN_working, outcome, 'tracking', KEN_X, clusters))]
    rows += run_grid(KEN_working, outcome, 'tracking', KEN_X, clusters, spec)
    pd.DataFrame(rows).to_csv(f'results/{name}.csv', index=False)


### in the second exercise, I am going to move to the non-random treatment
DEM = pd.read_csv('data/direct.csv', sep="\t", encoding='unicode_escape')
# zeropop: population in year t-1 minus the 1,500 cutoff; zeropopsmall: zeropop * min_1d (slope below the cutoff)
# min_1d: 1 if population is below the cutoff (the instrument); dum1-dum20: year dummies 1919-1938
COV = ['logcap_poor1918', 'logcap_poor_external1918', 'logcap_poor_internal1918', 'no_org_citizen1917_share',
       'nr_poor_relief1917', 'nr_old_on_poor_relief1917', 'nr_dir_child_poor_r1917', 'nr_child_on_poor_r1917',
       'nr_fullpoor_1917', 'nr_poor_external1917', 'nr_poor_internal1917', 'poorhouse1917', 'poorslots1917',
       'area1918', 'land_area1918', 'arable_land1918', 'realtaxbase1918', 'shareagri1917', 'population1918',
       'elig_state1917', 'turnout_state1917', 'leftvote1917']
YEAR = [f'dum{i}' for i in range(1, 21)]
RUNVAR = ['zeropop', 'zeropopsmall']
DEM = DEM[['logcap_poor', 'Direct_democracy', 'min_1d', 'code8'] + RUNVAR + COV + YEAR].dropna().reset_index(drop=True)
# SEs clustered by local government and by the (discrete) running variable, as in the original paper
clusters_of = lambda df: [df['code8'], df['zeropop']]


## (1) without the RD structure: the causal DNN on the full sample, as in the 2021 report
# first stage: being below the cutoff -> direct democracy
DEM_working = DEM
fs_x = RUNVAR + COV + YEAR
if 'first_stage' in PARTS:
    rows = [dict(model='OLS', **linear_iv(DEM_working, 'Direct_democracy', 'min_1d', RUNVAR + COV + YEAR[1:], clusters_of(DEM_working)))]
    rows += run_grid(DEM_working, 'Direct_democracy', 'min_1d', fs_x, clusters_of(DEM_working), spec, stratify=True)
    rows += [dict(r, model='ps=True') for r in run_grid(DEM_working, 'Direct_democracy', 'min_1d', fs_x, clusters_of(DEM_working), [main_spec], stratify=True, estimate_ps=True)]
    rows += [dict(r, model='unstandardized') for r in run_grid(DEM_working, 'Direct_democracy', 'min_1d', fs_x, clusters_of(DEM_working), [main_spec], stratify=True, scale=False)]
    pd.DataFrame(rows).to_csv('results/rdd_first_stage.csv', index=False)

# then direct democracy -> log per capita welfare spending, treating direct democracy as if it were unconfounded
ss_x = ['min_1d'] + RUNVAR + COV + YEAR
if 'spending' in PARTS:
    rows = [dict(model='OLS', **linear_iv(DEM_working, 'logcap_poor', 'Direct_democracy', ['min_1d'] + RUNVAR + COV + YEAR[1:], clusters_of(DEM_working)))]
    rows += run_grid(DEM_working, 'logcap_poor', 'Direct_democracy', ss_x, clusters_of(DEM_working), spec, stratify=True)
    rows += [dict(r, model='ps=True') for r in run_grid(DEM_working, 'logcap_poor', 'Direct_democracy', ss_x, clusters_of(DEM_working), [main_spec], stratify=True, estimate_ps=True)]
    rows += [dict(r, model='unstandardized') for r in run_grid(DEM_working, 'logcap_poor', 'Direct_democracy', ss_x, clusters_of(DEM_working), [main_spec], stratify=True, scale=False)]
    pd.DataFrame(rows).to_csv('results/rdd_direct_democracy_on_spending.csv', index=False)

# follow on a smaller set of controls, and on a more local sample (Table 6 of the 2021 report)
rows = []
for label, df in [] if 'other_specs' not in PARTS else [('fewer controls', DEM), ('around cutoff (|zeropop| <= 20)', DEM[DEM['zeropop'].abs() <= 20].reset_index(drop=True))]:
    x = ['min_1d'] + RUNVAR
    rows.append(dict(specification=label, model='OLS', **linear_iv(df, 'logcap_poor', 'Direct_democracy', x, clusters_of(df))))
    rows += [dict(r, specification=label) for r in run_grid(df, 'logcap_poor', 'Direct_democracy', x, clusters_of(df), [main_spec], stratify=True)]
if 'other_specs' in PARTS:
    pd.DataFrame(rows).to_csv('results/rdd_other_specs.csv', index=False)


## (2) with the RD structure: the cutoff as an instrument within a window around it
rows = []
for bw in [] if 'rd_structure' not in PARTS else [20, 60]:
    w = DEM[DEM['zeropop'].abs() <= bw].reset_index(drop=True)
    cl = clusters_of(w)
    # (a) replication of the paper: local linear 2SLS controlling for the running variable on each side
    rows.append(dict(model='a: 2SLS with running variable', bandwidth=bw, **linear_iv(w, 'logcap_poor', 'Direct_democracy', RUNVAR + COV + YEAR[1:], cl, z='min_1d')))
    # (b) 2SLS treating the cutoff as locally randomized (no running variable)
    rows.append(dict(model='b: 2SLS without running variable', bandwidth=bw, **linear_iv(w, 'logcap_poor', 'Direct_democracy', COV + YEAR[1:], cl, z='min_1d')))
    # (c) and (c'): causal DNN reduced form / causal DNN first stage, without and with the running variable
    for label, x in [('c: DNN Wald without running variable', COV + YEAR), ("c': DNN Wald with running variable", RUNVAR + COV + YEAR)]:
        IF_Y = dnn_scores(w[x].to_numpy(), w[['min_1d']].to_numpy(), w[['logcap_poor']].to_numpy(), *main_spec, stratify=True)
        IF_D = dnn_scores(w[x].to_numpy(), w[['min_1d']].to_numpy(), w[['Direct_democracy']].to_numpy(), *main_spec, stratify=True)
        rows.append(dict(model=label, bandwidth=bw, **wald(IF_Y, IF_D, cl)))
    print(f'  bandwidth {bw} done', flush=True)
if 'rd_structure' in PARTS:
    pd.DataFrame(rows).to_csv('results/rdd_with_structure.csv', index=False)
