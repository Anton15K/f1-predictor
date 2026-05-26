from f1pred.eval.splits import TRAIN_YEARS, VAL_YEARS, TEST_YEARS, split_by_year


def test_split_constants_are_disjoint_and_ordered():
    assert max(TRAIN_YEARS) < min(VAL_YEARS)
    assert max(VAL_YEARS) < min(TEST_YEARS)
    assert set(TRAIN_YEARS) & set(VAL_YEARS) == set()
    assert set(VAL_YEARS) & set(TEST_YEARS) == set()


def test_split_by_year_partitions_rows_correctly():
    import pandas as pd
    df = pd.DataFrame({"year": [2016, 2024, 2025, 2013], "v": [1, 2, 3, 4]})
    train, val, test = split_by_year(df)
    assert train["year"].tolist() == [2016]
    assert val["year"].tolist() == [2024]
    assert test["year"].tolist() == [2025]
    all_rows = len(train) + len(val) + len(test)
    assert all_rows == 3
