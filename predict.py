import json

class MovieRevenueEstimator:
    def __init__(self, model_path="movie_estimator.json"):
        with open(model_path) as f:
            data = json.load(f)
        self.weights = data["weights"]
        self.mae = data["mae"]

    def predict_earnings(self, budget, popularity, runtime):
        features = [1.0, budget, popularity, runtime]
        pred = sum(w * x for w, x in zip(self.weights, features))
        return {
            "predicted_revenue": round(pred, 2),
            "min_estimate": round(max(0.0, pred - self.mae), 2),
            "max_estimate": round(pred + self.mae, 2),
            "margin_of_error": round(self.mae, 2)
        }

if __name__ == "__main__":
    est = MovieRevenueEstimator()
    print("Movie Box Office Revenue Estimator")
    b = float(input("Enter production budget ($ Millions, e.g., 120): "))
    p = float(input("Enter popularity score (e.g., 150): "))
    rt = float(input("Enter runtime in minutes (e.g., 130): "))
    res = est.predict_earnings(b, p, rt)
    print("\n=== PREDICTION REPORT ===")
    print(f"Estimated Revenue : ${res['predicted_revenue']} Million")
    print(f"Expected Range    : ${res['min_estimate']}M to ${res['max_estimate']}M")
    print(f"(Based on model MAE of +/- ${res['margin_of_error']}M)")
