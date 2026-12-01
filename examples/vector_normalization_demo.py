
import numpy as np


def normalize(vector: np.ndarray) -> np.ndarray:
    magnitude = np.linalg.norm(vector)

    if magnitude == 0:
        raise ValueError("Cannot normalize a zero vector")

    return vector / magnitude


def main() -> None:
    a = np.array([3.0, 4.0])
    b = np.array([6.0, 8.0])

    normalized_a = normalize(a)
    normalized_b = normalize(b)

    print(f"Original A: {a}")
    print(f"Normalized A: {normalized_a}")
    print(f"Normalized B: {normalized_b}")

    print(
        f"Magnitude: "
        f"{np.linalg.norm(normalized_a):.4f}"
    )

    print(
        f"Similarity: "
        f"{np.dot(normalized_a, normalized_b):.4f}"
    )


if __name__ == "__main__":
    main()
