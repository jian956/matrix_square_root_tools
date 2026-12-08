import math
import unittest

from matrix_square_root_tools import MatrixError, is_positive_stable, principal_sqrt


def assert_mat_close(test, got, want, tol=1e-8):
    test.assertEqual(len(got), len(want))
    for i in range(len(want)):
        test.assertEqual(len(got[i]), len(want[i]))
        for j in range(len(want[i])):
            test.assertTrue(
                abs(got[i][j] - want[i][j]) < tol,
                "element (%d,%d): got %r want %r" % (i, j, got[i][j], want[i][j]),
            )


class PrincipalSqrtTests(unittest.TestCase):
    def test_identity(self):
        got = principal_sqrt([[1.0, 0.0], [0.0, 1.0]])
        assert_mat_close(self, got, [[1.0, 0.0], [0.0, 1.0]])

    def test_diagonal(self):
        got = principal_sqrt([[4.0, 0.0], [0.0, 9.0]])
        assert_mat_close(self, got, [[2.0, 0.0], [0.0, 3.0]])

    def test_scalar_2x2(self):
        # 2*I has square root sqrt(2)*I.
        got = principal_sqrt([[2.0, 0.0], [0.0, 2.0]])
        s = math.sqrt(2.0)
        assert_mat_close(self, got, [[s, 0.0], [0.0, s]])

    def test_symmetric_positive_definite(self):
        m = [[5.0, 4.0], [4.0, 5.0]]
        got = principal_sqrt(m)
        # Check that got @ got == m.
        prod = [
            [got[0][0] * got[0][0] + got[0][1] * got[1][0],
             got[0][0] * got[0][1] + got[0][1] * got[1][1]],
            [got[1][0] * got[0][0] + got[1][1] * got[1][0],
             got[1][0] * got[0][1] + got[1][1] * got[1][1]],
        ]
        assert_mat_close(self, prod, m)

    def test_symmetric_3x3(self):
        m = [[4.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 4.0]]
        got = principal_sqrt(m)
        n = 3
        prod = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for k in range(n):
                for j in range(n):
                    prod[i][j] += got[i][k] * got[k][j]
        assert_mat_close(self, prod, m)

    def test_does_not_mutate_input(self):
        m = [[4.0, 1.0], [1.0, 4.0]]
        snapshot = [row[:] for row in m]
        principal_sqrt(m)
        self.assertEqual(m, snapshot)

    def test_empty_matrix(self):
        self.assertEqual(principal_sqrt([]), [])

    def test_non_square_raises(self):
        with self.assertRaises(MatrixError):
            principal_sqrt([[1.0, 2.0]])

    def test_ragged_raises(self):
        with self.assertRaises(MatrixError):
            principal_sqrt([[1.0, 2.0], [3.0]])

    def test_bad_tol(self):
        with self.assertRaises(MatrixError):
            principal_sqrt([[1.0]], tol=0.0)

    def test_bad_max_iter(self):
        with self.assertRaises(MatrixError):
            principal_sqrt([[1.0]], max_iter=0)

    def test_singular_raises(self):
        # Zero matrix is singular; the first solve fails immediately.
        with self.assertRaises(MatrixError):
            principal_sqrt([[0.0, 0.0], [0.0, 0.0]])

    def test_negative_diagonal_does_not_converge(self):
        # -I has eigenvalues on the negative real axis; the principal sqrt
        # is not real and the iteration cannot converge to a real matrix.
        with self.assertRaises(MatrixError):
            principal_sqrt([[-1.0, 0.0], [0.0, -1.0]], max_iter=5)


class PositiveStableTests(unittest.TestCase):
    def test_identity_is_positive_stable(self):
        self.assertTrue(is_positive_stable([[1.0, 0.0], [0.0, 1.0]]))

    def test_spd_is_positive_stable(self):
        self.assertTrue(is_positive_stable([[2.0, 0.5], [0.5, 2.0]]))

    def test_negative_definite_is_not(self):
        self.assertFalse(is_positive_stable([[-1.0, 0.0], [0.0, -1.0]]))

    def test_non_symmetric_is_not(self):
        self.assertFalse(is_positive_stable([[1.0, 1.0], [0.0, 1.0]]))

    def test_empty_is_positive_stable(self):
        self.assertTrue(is_positive_stable([]))


if __name__ == "__main__":
    unittest.main()
