"""
STEP 7 - Random baseline (what pure luck gives)

The AI must do BETTER than luck. Two checks:
  7a. Guess the best e-mail per group by flipping a coin  -> right ~50% of the time
  7b. E-mail 30% of the test customers at random          -> extra $ per customer e-mailed
"""
import numpy as np
from src.student_a.load_data import load_data
from src.student_a.segments import add_segments
from src.student_a.uplift import truth_table
from src.student_a.split_data import split_data


def coin_flip_accuracy(df, segment_column="bought", n_tries=1000):
    real_best = truth_table(df, segment_column)["best_email"].values
    rng = np.random.default_rng(42)
    scores = []
    for _ in range(n_tries):
        coin = rng.choice(["Men's", "Women's"], size=len(real_best))
        scores.append((coin == real_best).mean())
    return np.mean(scores)


def random_targeting(test, budget=0.30, n_tries=200):
    results = []
    for i in range(n_tries):
        chosen = test.sample(frac=budget, random_state=i)
        with_email = chosen[chosen["email"] != "No E-Mail"]["spend"].mean()
        no_email = chosen[chosen["email"] == "No E-Mail"]["spend"].mean()
        results.append(with_email - no_email)
    return np.mean(results), np.percentile(results, 2.5), np.percentile(results, 97.5)


if __name__ == "__main__":
    df = add_segments(load_data())
    _, test = split_data(df)

    print("7a. Coin flip accuracy (best e-mail per group):", round(coin_flip_accuracy(df), 2))

    mean, low, high = random_targeting(test)
    print(f"7b. Random targeting 30%: extra ${mean:.2f} per customer e-mailed "
          f"(95% range: {low:.2f} to {high:.2f})")
