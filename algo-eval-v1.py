import numpy as np
import pandas as pd
import re
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score
from scipy.optimize import minimize

# --- 1. Data Parsing and Preprocessing ---
def parse_fight_data(file_path):
    """
    Parses the UFC results file and structures it into a pandas DataFrame.
    Calculates the delta between the winner (Fighter A) and loser (Fighter B).
    """
    with open(file_path, 'r') as f:
        content = f.read()

    fights = content.strip().split('---------------------------')
    fight_data = []

    for fight_text in fights:
        if not fight_text.strip():
            continue

        lines = fight_text.strip().split('\n')
        
        # Identify winner and loser sections
        winner_lines = []
        loser_lines = []
        current_list = winner_lines
        
        for line in lines:
            if "(winner)" in line:
                current_list = winner_lines
            elif len(line.strip()) > 0 and not line.startswith('--'):
                 # Simple way to detect the start of the second fighter's data
                if any(metric in line for metric in ["CES:", "UFC:", "IQ:"]) and len(winner_lines) > 8:
                    current_list = loser_lines
                current_list.append(line)

        def extract_metrics(fighter_lines):
            metrics = {}
            for line in fighter_lines:
                if ":" in line:
                    key, value = line.split(':', 1)
                    key = key.strip().upper().replace(' ', '_')
                    # Use regex to find the first valid number
                    match = re.search(r'-?\d+\.\d+|-?\d+', value)
                    if match:
                        metrics[key] = float(match.group())
            # Extract bitset separately
            for line in fighter_lines:
                 if "BIT_SET_V2" in line.upper():
                    metrics["BIT_SET_V2"] = line.split(':')[-1].strip()
            return metrics

        winner_metrics = extract_metrics(winner_lines)
        loser_metrics = extract_metrics(loser_lines)
        
        # Ensure both fighters have the required data
        if len(winner_metrics) < 9 or len(loser_metrics) < 9:
            continue

        fight_data.append({'winner': winner_metrics, 'loser': loser_metrics})

    return pd.DataFrame(fight_data)

def create_feature_deltas(df):
    """Creates the final feature matrix (X) and outcome vector (y)."""
    deltas = []
    for index, row in df.iterrows():
        # Δ = Fighter A (winner) - Fighter B (loser) [cite: 30]
        delta = {f"Δ{metric}": row['winner'][metric] - row['loser'][metric] 
                 for metric in ['CES', 'UFC', 'IQ', 'SOS', 'BONUS', 'PFS', 'STATS', 'ACS']}
        
        # Add capped UFC delta [cite: 31, 33]
        delta['ΔUFC_cap'] = np.sign(delta['ΔUFC']) * min(abs(delta['ΔUFC']), 12)
        
        # Add bitsets for ModelC
        delta['bitset_A'] = row['winner']['BIT_SET_V2']
        delta['bitset_B'] = row['loser']['BIT_SET_V2']
        
        deltas.append(delta)

    delta_df = pd.DataFrame(deltas)
    
    # Define features and outcome
    features = ['ΔCES', 'ΔUFC_cap', 'ΔIQ', 'ΔSOS', 'ΔBONUS', 'ΔPFS', 'ΔSTATS', 'ΔACS']
    X = delta_df[features].values
    
    # Outcome is always 1 since Fighter A is always the winner in the dataset [cite: 29]
    y = np.ones(len(delta_df))
    
    return delta_df, X, y

# --- 2. Base Model Implementations ---
def get_bitwise_prediction(delta_df):
    """Calculates the softmax probability for the Bitwise Model (ModelC)[cite: 6]."""
    def calculate_score(bitset_str):
        # 8-bit rule v2 [cite: 6]
        bits = [int(b) for b in bitset_str]
        b1, b3, b4, b5, b6, b7, b8 = bits[0], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7]
        score = -b1 - b3 + 3*b4 + b5 + b6 + b7 - b8 + 4*(b4*b7)
        return score

    scores_A = delta_df['bitset_A'].apply(calculate_score)
    scores_B = delta_df['bitset_B'].apply(calculate_score)
    
    exp_A = np.exp(scores_A)
    exp_B = np.exp(scores_B)
    
    # Soft-max probability for Fighter A [cite: 6]
    p_bitwise = exp_A / (exp_A + exp_B)
    return p_bitwise.values

def get_logistic_prediction(logit_values):
    """Calculates probability from logit values for the Logistic Model (ModelB)."""
    # p = 1 / (1 + exp(-logit)) [cite: 233]
    return 1 / (1 + np.exp(-logit_values))

# --- 3. Ensemble Weight Optimization ---
def optimize_ensemble_weights(p_linear, p_bitwise, p_logistic, y_true):
    """
    Finds the optimal weights for the 3-component ensemble by minimizing log-loss.
    [cite: 195]
    """
    def log_loss_objective(weights, p1, p2, p3, y):
        p_final = weights[0]*p1 + weights[1]*p2 + weights[2]*p3
        p_final = np.clip(p_final, 1e-6, 1 - 1e-6) # Avoid log(0)
        return log_loss(y, p_final)

    # Initial weights, bounds (0-1), and constraint (sum to 1)
    init_weights = [0.4, 0.5, 0.1] 
    bounds = [(0, 1)] * 3
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})

    result = minimize(log_loss_objective, init_weights, 
                      args=(p_linear, p_bitwise, p_logistic, y_true),
                      method='SLSQP', bounds=bounds, constraints=constraints)
    
    return result.x if result.success else init_weights


# --- 4. Nested Cross-Validation Framework ---
def run_nested_cv(X, y, p_bitwise, model_type='ridge'):
    """
    Executes the full Nested CV pipeline to get an unbiased performance estimate.
    [cite: 124, 126]
    """
    # Outer loop for performance evaluation (10 folds) [cite: 95, 97, 127]
    outer_cv = KFold(n_splits=10, shuffle=True, random_state=42)
    
    # Inner loop for hyperparameter tuning (5 folds) [cite: 129]
    inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

    # Define models and hyperparameter grids
    if model_type == 'ridge':
        linear_model = Ridge()
        logistic_model = Ridge() # Using Ridge for logistic coefficients as well
        param_grid = {'alpha': np.logspace(-4, 2, 20)} # Grid for L2 lambda [cite: 139]
    elif model_type == 'lasso':
        linear_model = Lasso(max_iter=10000)
        logistic_model = Lasso(max_iter=10000)
        param_grid = {'alpha': np.logspace(-5, 0, 20)} # Grid for L1 lambda
    else:
        raise ValueError("model_type must be 'ridge' or 'lasso'")

    # Set up GridSearchCV for the inner loop [cite: 118, 129]
    linear_grid_search = GridSearchCV(estimator=linear_model, param_grid=param_grid, cv=inner_cv, scoring='neg_log_loss')
    logistic_grid_search = GridSearchCV(estimator=logistic_model, param_grid=param_grid, cv=inner_cv, scoring='neg_log_loss')

    fold_metrics = []
    ensemble_weights = []
    non_zero_coeffs = []

    print(f"--- Running Nested CV for {model_type.upper()} ---")
    for train_idx, test_idx in outer_cv.split(X):
        # Split data for the outer loop
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        p_bitwise_train, p_bitwise_test = p_bitwise[train_idx], p_bitwise[test_idx]

        # --- Inner Loop: Hyperparameter Tuning on the training set ---
        # 1. Tune and fit Linear Model (ModelA) [cite: 132, 169]
        linear_grid_search.fit(X_train, y_train) 
        p_linear_train = linear_grid_search.predict(X_train)
        p_linear_test = linear_grid_search.predict(X_test)
        
        # 2. Tune and fit Logistic Model (ModelB)
        # We need a target for logistic regression; we'll use y_train.
        logistic_grid_search.fit(X_train, y_train) 
        logit_train = logistic_grid_search.predict(X_train)
        logit_test = logistic_grid_search.predict(X_test)
        p_logistic_train = get_logistic_prediction(logit_train)
        p_logistic_test = get_logistic_prediction(logit_test)

        # 3. Optimize ensemble weights on the training fold [cite: 99, 134, 195]
        weights = optimize_ensemble_weights(p_linear_train, p_bitwise_train, p_logistic_train, y_train)
        ensemble_weights.append(weights)

        # 4. Evaluate the final, tuned model on the outer test set [cite: 100, 134]
        p_final = (weights[0] * p_linear_test + 
                   weights[1] * p_bitwise_test + 
                   weights[2] * p_logistic_test)
        
        # Store metrics for this fold
        fold_metrics.append({
            'log_loss': log_loss(y_test, p_final),
            'brier': brier_score_loss(y_test, p_final),
            'accuracy': accuracy_score(y_test, np.round(p_final))
        })
        
        if model_type == 'lasso':
            non_zero_coeffs.append(np.sum(linear_grid_search.best_estimator_.coef_ != 0))

    # --- Aggregate and report results [cite: 102] ---
    metrics_df = pd.DataFrame(fold_metrics)
    mean_metrics = metrics_df.mean()
    std_metrics = metrics_df.std()

    print("\nUnbiased Performance Estimate:")
    print(f"  Mean Log-Loss:   {mean_metrics['log_loss']:.4f} (± {std_metrics['log_loss']:.4f})")
    print(f"  Mean Brier Score: {mean_metrics['brier']:.4f} (± {std_metrics['brier']:.4f})")
    print(f"  Mean Accuracy:     {mean_metrics['accuracy']:.1%} (± {std_metrics['accuracy']:.1%})")

    avg_weights = np.mean(ensemble_weights, axis=0)
    print("\nAverage Ensemble Weights:")
    print(f"  Linear:   {avg_weights[0]:.2%}")
    print(f"  Bitwise:  {avg_weights[1]:.2%}")
    print(f"  Logistic: {avg_weights[2]:.2%}")

    if model_type == 'lasso':
        print(f"\nAverage Non-Zero Coefficients: {np.mean(non_zero_coeffs):.1f} of 8")
    
    print("-" * (30 + len(model_type)))


# --- 5. Main Execution ---
if __name__ == '__main__':
    # Establish the full dataset [cite: 213]
    fight_df = parse_fight_data('UFC results tracking master list.txt')
    delta_df, X, y = create_feature_deltas(fight_df)
    p_bitwise = get_bitwise_prediction(delta_df)

    # Run Experiment: L2 (Ridge) Regularization [cite: 216]
    run_nested_cv(X, y, p_bitwise, model_type='ridge')
    
    # Run Experiment: L1 (LASSO) Regularization [cite: 216]
    run_nested_cv(X, y, p_bitwise, model_type='lasso')