import numpy as np


class BoardIdentityManager:

    def __init__(self, min_similarity=1.0):
        self.min_similarity = min_similarity
        self.confirmed_matrix = None
        self.rows = None
        self.cols = None

    def reset(self):
        self.confirmed_matrix = None
        self.rows = None
        self.cols = None

    def confirm_matrix(self, matrix):

        matrix = np.asarray(matrix, dtype=object)

        if matrix.ndim != 2:
            raise ValueError("Matrix must be two-dimensional.")

        if matrix.size == 0:
            raise ValueError("Matrix cannot be empty.")

        if any(letter is None for letter in matrix.flat):
            raise ValueError("Matrix contains unrecognized cells.")

        self.confirmed_matrix = matrix.copy()
        self.rows, self.cols = matrix.shape

        return True

    def compare_matrix(self, new_matrix):
        if self.confirmed_matrix is None:
            return {
                "same_board": False,
                "changed": True,
                "similarity": 0.0,
                "reason": "No confirmed matrix exists."
            }

        new_matrix = np.asarray(new_matrix, dtype=object)

        if new_matrix.shape != self.confirmed_matrix.shape:
            return {
                "same_board": False,
                "changed": True,
                "similarity": 0.0,
                "reason": "Board dimensions changed."
            }

        similarity = float(
            np.mean(new_matrix == self.confirmed_matrix)
        )

        same_board = similarity >= self.min_similarity

        return {
            "same_board": same_board,
            "changed": not same_board,
            "similarity": similarity,
            "reason": (
                "Same letter matrix."
                if same_board
                else "Letter matrix changed."
            )
        }

    def get_confirmed_matrix(self):
        if self.confirmed_matrix is None:
            return None

        return self.confirmed_matrix.copy()
