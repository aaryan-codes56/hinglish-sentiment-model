import pytest

# [negative, neutral, positive], copied from the dataset card.
CARD_COUNTS = {
    "train": [3887, 4913, 4247],
    "validation": [871, 1089, 943],
    "test": [893, 1085, 992],
}


@pytest.mark.parametrize("name", CARD_COUNTS)
def test_label_counts_match_the_dataset_card(splits, name):
    assert splits[name]["label"].value_counts().sort_index().tolist() == CARD_COUNTS[name]


def test_there_are_exactly_three_splits(splits):
    assert list(splits) == ["train", "validation", "test"]


@pytest.mark.parametrize("name", CARD_COUNTS)
def test_no_text_is_blank(splits, name):
    assert (splits[name]["text"].str.strip() != "").all()
