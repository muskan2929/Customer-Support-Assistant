from app.core.load_data import load_faq_data


def test_load_faq_data_returns_rows():
    df = load_faq_data()
    assert len(df) > 0


def test_load_faq_data_has_required_columns():
    df = load_faq_data()
    assert {"question", "answer", "category"}.issubset(df.columns)


def test_load_faq_data_has_no_missing_answers():
    df = load_faq_data()
    assert df["answer"].isnull().sum() == 0
