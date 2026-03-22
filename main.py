import csv
import math
import os
import time

import numpy as np

CHUNK_SIZE: int = 10_000_000
PI_TRUE: float = math.pi
N_VALUES: list[int] = [
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
]


def monte_carlo_pi(n: int) -> tuple[float, float]:
    inside: int = 0
    remaining: int = n

    start: float = time.perf_counter()

    while remaining > 0:
        batch: int = min(CHUNK_SIZE, remaining)
        x: np.ndarray = np.random.uniform(0.0, 1.0, batch)
        y: np.ndarray = np.random.uniform(0.0, 1.0, batch)
        inside += int(np.sum(x * x + y * y <= 1.0))
        remaining -= batch

    elapsed: float = time.perf_counter() - start
    pi_estimate: float = 4.0 * inside / n
    return pi_estimate, elapsed


def main() -> None:
    os.makedirs("results", exist_ok=True)
    output_path: str = os.path.join("results", "pi_monte_carlo_results.csv")

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "pi_estimate", "accuracy", "execution_time_s", "time_per_point"])

        for n in N_VALUES:
            print(f"N = {n:_} ...")
            pi_est: float
            elapsed: float
            pi_est, elapsed = monte_carlo_pi(n)
            accuracy: float = abs(pi_est - PI_TRUE)
            time_per_point: float = elapsed / n

            writer.writerow([n, f"{pi_est:.10f}", f"{accuracy:.2e}", f"{elapsed:.4f}", f"{time_per_point:.2e}"])
            f.flush()

            print(f"  π ≈ {pi_est:.10f}  |  accuracy = {accuracy:.2e}  |  time = {elapsed:.2f}s")

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
