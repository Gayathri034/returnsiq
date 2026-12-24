from returnsiq.agent import needs_data


def test_country_question_needs_data():
    assert needs_data("What is the return rate in Germany?") is True


def test_fee_policy_question_does_not_need_data():
    assert needs_data("What return rate triggers the restocking fee?") is False

def test_top_products_question_needs_data():
    assert needs_data("What are the top 5 returned products?") is True


def test_customer_question_needs_data():
        assert needs_data("Would customer 12346 pay the restocking fee?") is True