import numpy as np

from triage.benford import benford_test, digit_surprise, leading_digits


def test_leading_digits():
    assert list(leading_digits([0.0532, 7.1, 123.4, 9999], n=1)) == [5, 7, 1, 9]
    assert list(leading_digits([0.0532, 123.4], n=2)) == [53, 12]


def test_benford_data_conforms():
    # Perkalian banyak angka acak menghasilkan data yang mengikuti Benford
    rng = np.random.default_rng(0)
    x = np.exp(rng.uniform(0, 12, 200_000))
    res = benford_test(x, "first")
    assert res["conformity"] in {"close", "acceptable"}


def test_uniform_data_fails():
    rng = np.random.default_rng(0)
    x = rng.uniform(100, 999, 200_000)  # digit pertama rata 1..9, bukan Benford
    assert benford_test(x, "first")["conformity"] == "nonconformity"


def test_digit_surprise_order():
    s = digit_surprise([10.0, 99.0, 0.5])
    assert s[1] > s[0]          # berawalan 99 lebih langka dari 10
    assert np.isnan(s[2])       # di bawah min_amount
