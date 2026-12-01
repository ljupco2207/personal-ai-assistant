
import numpy as np


def main() -> None:
    a = np.array([3.0, 4.0])
    b = np.array([6.0, 8.0])

    dot_product = np.dot(a, b)

    magnitude_a = np.linalg.norm(a)
    magnitude_b = np.linalg.norm(b)

    cosine = dot_product / (
        magnitude_a * magnitude_b
    )

    euclidean = np.linalg.norm(a - b)

    print(f"Vector A: {a}")
    print(f"Vector B: {b}")

    print(f"Magnitude A: {magnitude_a:.4f}")
    print(f"Magnitude B: {magnitude_b:.4f}")

    print(f"Dot product: {dot_product:.4f}")
    print(f"Cosine similarity: {cosine:.4f}")
    print(f"Euclidean distance: {euclidean:.4f}")


if __name__ == "__main__":
    main()
