"""The hardcoded class names must stay consistent with how build_dataset.py numbers classes."""
from label_map import BASE_NAMES, name_for, num_classes
from build_dataset import SUFFIXES
from data import AHCD_TO_NAME


def test_ids_are_contiguous_from_zero():
    assert num_classes() == 46
    assert sorted(BASE_NAMES) == list(range(46))


def test_names_are_in_the_same_alphabetical_order_build_dataset_uses():
    # build_dataset.py assigns ids by sorted(base names), so the ids here must follow that order.
    names = [BASE_NAMES[i] for i in range(num_classes())]
    assert names == sorted(names)
    assert len(set(names)) == len(names)


def test_no_positional_suffix_or_junk_name_survives():
    for name in BASE_NAMES.values():
        assert not name.startswith(".")
        assert not any(name.endswith(s) for s in SUFFIXES)


def test_every_ahcd_letter_maps_to_an_existing_class():
    known = set(BASE_NAMES.values())
    missing = [name for name in AHCD_TO_NAME.values() if name not in known]
    assert missing == []


def test_unknown_id_falls_back_to_a_readable_label():
    assert name_for(999) == "Class 999"
