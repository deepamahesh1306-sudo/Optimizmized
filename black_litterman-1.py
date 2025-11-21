# ================================================================
# 1) IMPORTS
# ================================================================
import numpy as np
import pandas as pd
import time
import math
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

from xgboost import XGBRegressor
from scipy.stats import randint, uniform

from skopt import gp_minimize
from skopt.space import Real, Integer
from skopt.utils import use_named_args
import warnings
warnings.filterwarnings("ignore")

rng = np.random.default_rng(42)

# ================================================================
# 2) LOAD DATASET
# ================================================================
data = fetch_california_housing()
X = data.data
y = data.target

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.17647, random_state=42
)

print("Train/Val/Test shapes:", X_train.shape, X_val.shape, X_test.shape)

# ================================================================
# 3) OBJECTIVE FUNCTION
# ================================================================
def evaluate_params(params):
    """Train model with given params and return validation RMSE."""
    model = XGBRegressor(
        n_estimators=int(params['n_estimators']),
        max_depth=int(params['max_depth']),
        learning_rate=float(params['learning_rate']),
        subsample=float(params['subsample']),
        colsample_bytree=float(params['colsample_bytree']),
        reg_alpha=float(params['reg_alpha']),
        reg_lambda=float(params['reg_lambda']),
        random_state=42,
        objective="reg:squarederror",
        verbosity=0
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    pred = model.predict(X_val)
    rmse = math.sqrt(mean_squared_error(y_val, pred))
    return rmse

# ================================================================
# 4) SEARCH SPACE
# ================================================================
space = {
    'n_estimators': (50, 400),
    'max_depth': (3, 12),
    'learning_rate': (0.001, 0.3),
    'subsample': (0.5, 1.0),
    'colsample_bytree': (0.5, 1.0),
    'reg_alpha': (0.0, 5.0),
    'reg_lambda': (0.0, 5.0)
}

# ================================================================
# 5) SMC HELPERS
# ================================================================
def sample_prior(N):
    """Draw random particles from uniform prior."""
    particles = []
    for _ in range(N):
        p = {
            'n_estimators': rng.integers(*space['n_estimators']),
            'max_depth': rng.integers(*space['max_depth']),
            'learning_rate': rng.uniform(*space['learning_rate']),
            'subsample': rng.uniform(*space['subsample']),
            'colsample_bytree': rng.uniform(*space['colsample_bytree']),
            'reg_alpha': rng.uniform(*space['reg_alpha']),
            'reg_lambda': rng.uniform(*space['reg_lambda']),
        }
        particles.append(p)
    return particles

def propose(particles, scale):
    """Propose new particles using Gaussian mutation."""
    proposals = []
    for p in particles:
        q = {}

        # Integer variables
        for k in ["n_estimators", "max_depth"]:
            lo, hi = space[k]
            value = p[k] + int(rng.normal(0, scale*(hi-lo)))
            q[k] = int(np.clip(value, lo, hi))

        # Float variables
        for k in ["learning_rate", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda"]:
            lo, hi = space[k]
            value = p[k] + rng.normal(0, scale*(hi-lo))
            q[k] = float(np.clip(value, lo, hi))

        proposals.append(q)

    return proposals

def compute_weights(losses, T):
    """Weights = softmax(-loss/T). Lower loss => higher weight."""
    losses = np.array(losses)
    x = -losses / T
    x -= np.max(x)
    w = np.exp(x)
    w /= np.sum(w)
    return w

def ESS(weights):
    return 1 / np.sum(weights**2)

def resample(particles, weights):
    """Systematic resampling."""
    N = len(particles)
    positions = (rng.random() + np.arange(N)) / N
    cumsum = np.cumsum(weights)

    new_particles = []
    i = j = 0
    while i < N:
        if positions[i] < cumsum[j]:
            new_particles.append(particles[j].copy())
            i += 1
        else:
            j += 1

    return new_particles

# ================================================================
# 6) RUN SMC OPTIMIZER
# ================================================================
def run_smc(N=25, iterations=10):
    scale_sched = np.linspace(0.4, 0.05, iterations)
    temp_sched = np.linspace(1.0, 0.05, iterations)

    particles = sample_prior(N)
    losses = [evaluate_params(p) for p in particles]
    history_best = []

    for t in range(iterations):
        print(f"\n---- SMC Iteration {t+1}/{iterations} ----")

        T = temp_sched[t]
        scale = scale_sched[t]

        # Propose
        proposals = propose(particles, scale)
        proposal_losses = [evaluate_params(p) for p in proposals]

        # Weighting
        w = compute_weights(proposal_losses, T)

        # Resample if needed
        if ESS(w) < 0.5*N:
            particles = resample(proposals, w)
            w = np.ones(N) / N
        else:
            particles = proposals

        losses = proposal_losses
        best = np.min(losses)
        history_best.append(best)
        print("Best RMSE:", best)

    return particles, losses, history_best

print("Running SMC...")
particles, final_losses, history_best = run_smc(N=25, iterations=10)

best_idx = np.argmin(final_losses)
best_params = particles[best_idx]

print("\nBest SMC Parameters:")
print(best_params)
print("Best Validation RMSE:", final_losses[best_idx])

# ================================================================
# 7) TEST SET EVALUATION
# ================================================================
model = XGBRegressor(
    random_state=42,
    objective="reg:squarederror",
    verbosity=0,
    **best_params
)
model.fit(np.vstack([X_train, X_val]), np.hstack([y_train, y_val]))
pred_test = model.predict(X_test)
test_rmse_smc = math.sqrt(mean_squared_error(y_test, pred_test))

print("\nSMC Test RMSE:", test_rmse_smc)

# ================================================================
# 8) BASELINE: RANDOMIZED SEARCH
# ================================================================
param_dist = {
    'n_estimators': randint(space['n_estimators'][0], space['n_estimators'][1]),
    'max_depth': randint(space['max_depth'][0], space['max_depth'][1]),
    'learning_rate': uniform(space['learning_rate'][0], space['learning_rate'][1]-space['learning_rate'][0]),
    'subsample': uniform(space['subsample'][0], space['subsample'][1]-space['subsample'][0]),
    'colsample_bytree': uniform(space['colsample_bytree'][0], space['colsample_bytree'][1]-space['colsample_bytree'][0]),
    'reg_alpha': uniform(0, 5),
    'reg_lambda': uniform(0, 5)
}

print("\nRunning RandomizedSearchCV...")
rs = RandomizedSearchCV(
    estimator=XGBRegressor(objective="reg:squarederror", verbosity=0),
    param_distributions=param_dist,
    n_iter=40,
    scoring='neg_mean_squared_error',
    cv=3,
    random_state=42,
    verbose=1
)
rs.fit(np.vstack([X_train, X_val]), np.hstack([y_train, y_val]))

pred_rs = rs.best_estimator_.predict(X_test)
test_rmse_rs = math.sqrt(mean_squared_error(y_test, pred_rs))

print("\nRandomized Search Test RMSE:", test_rmse_rs)

# ================================================================
# 9) PLOT CONVERGENCE
# ================================================================
plt.figure(figsize=(8, 5))
plt.plot(history_best, marker="o", label="SMC Best RMSE")
plt.axhline(test_rmse_rs, linestyle="dashed", label="Randomized Search Test RMSE")
plt.title("SMC Convergence")
plt.xlabel("Iteration")
plt.ylabel("RMSE")
plt.grid(True)
plt.legend()
plt.show()
