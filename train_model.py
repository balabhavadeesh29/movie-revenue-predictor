import csv, json, math, random, statistics

# 1. Load & Clean Data
rows = []
with open("movies.csv", newline="") as f:
    for r in csv.DictReader(f):
        b, p, rt, rev = float(r["budget"]), float(r["popularity"]), float(r["runtime"]), float(r["revenue"])
        if b > 0 and rev > 0:
            rows.append(([1.0, b, p, rt], rev))

random.seed(42)
random.shuffle(rows)
split = int(len(rows) * 0.8)
train, test = rows[:split], rows[split:]

X_train, y_train = [r[0] for r in train], [r[1] for r in train]
X_test, y_test = [r[0] for r in test], [r[1] for r in test]

# 2. Average-Based Baseline
mean_rev = statistics.mean(y_train)
base_preds = [mean_rev for _ in y_test]

def evaluate(y_true, y_pred):
    mae = sum(abs(a - p) for a, p in zip(y_true, y_pred)) / len(y_true)
    ss_res = sum((a - p) ** 2 for a, p in zip(y_true, y_pred))
    mean_y = statistics.mean(y_true)
    ss_tot = sum((a - mean_y) ** 2 for a in y_true)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    return mae, r2

base_mae, base_r2 = evaluate(y_test, base_preds)

# 3. Train Multiple Linear Regression (Normal Equation via Gaussian Elimination)
def solve_linear_regression(X, y):
    n_features = len(X[0])
    XtX = [[sum(X[k][i] * X[k][j] for k in range(len(X))) for j in range(n_features)] for i in range(n_features)]
    Xty = [sum(X[k][i] * y[k] for k in range(len(X))) for i in range(n_features)]
    aug = [XtX[i] + [Xty[i]] for i in range(n_features)]
    for i in range(n_features):
        pivot = aug[i][i]
        for j in range(i, n_features + 1):
            aug[i][j] /= pivot
        for k in range(n_features):
            if k != i:
                factor = aug[k][i]
                for j in range(i, n_features + 1):
                    aug[k][j] -= factor * aug[i][j]
    return [aug[i][n_features] for i in range(n_features)]

weights = solve_linear_regression(X_train, y_train)
model_preds = [sum(w * x for w, x in zip(weights, row)) for row in X_test]
model_mae, model_r2 = evaluate(y_test, model_preds)

print("=== MODEL VS. BASELINE EVALUATION ===")
print(f"Baseline (Average Guess) -> MAE: ${base_mae:.2f}M | R2: {base_r2:.2f}")
print(f"Linear Regression Model  -> MAE: ${model_mae:.2f}M | R2: {model_r2:.2f}")
print("-" * 40)
print("=== FEATURE INFLUENCE (COEFFICIENTS) ===")
print(f"Base Intercept: ${weights[0]:.2f}M")
print(f"Budget        : {weights[1]:.2f} (Every $1M budget adds ~${weights[1]:.2f}M revenue)")
print(f"Popularity    : {weights[2]:.2f}")
print(f"Runtime       : {weights[3]:.2f}")
print("-" * 40)

with open("movie_estimator.json", "w") as f:
    json.dump({"weights": weights, "mae": model_mae}, f)
print("Saved reusable model to 'movie_estimator.json'")
