"""
tests/test_class_policy.py
----------------------------
Verify ClassPolicy correctly separates deer boxes from ignored
classes (person, fox, etc.) and from unaudited/unknown class IDs.
"""

import pytest

from data.class_policy import ClassPolicy


class TestClassPolicy:

    def test_default_treats_only_class_zero_as_deer(self):
        policy = ClassPolicy()
        assert policy.is_deer(0) is True
        assert policy.is_deer(1) is False

    def test_deer_class_ids_recognised(self):
        policy = ClassPolicy(deer_class_ids=[0, 2])
        assert policy.is_deer(0) is True
        assert policy.is_deer(2) is True

    def test_ignore_class_ids_rejected(self):
        policy = ClassPolicy(deer_class_ids=[0, 2], ignore_class_ids=[1])
        assert policy.is_deer(1) is False

    def test_unknown_class_id_is_dropped_not_assumed_deer(self):
        """
        The core safety property: a class ID nobody has classified
        yet must NOT silently count as deer.
        """
        policy = ClassPolicy(deer_class_ids=[0], ignore_class_ids=[])
        assert policy.is_deer(99) is False

    def test_unknown_class_warns_only_once(self, capsys):
        policy = ClassPolicy()
        policy.is_deer(5)
        policy.is_deer(5)
        policy.is_deer(5)
        captured = capsys.readouterr()
        assert captured.out.count("WARNING") == 1

    def test_from_config_reads_deer_and_ignore_lists(self):
        cfg = {
            "class_policy": {
                "deer_class_ids": [0, 2],
                "ignore_class_ids": [1],
            }
        }
        policy = ClassPolicy.from_config(cfg)
        assert policy.is_deer(0) is True
        assert policy.is_deer(2) is True
        assert policy.is_deer(1) is False

    def test_from_config_defaults_when_missing(self):
        policy = ClassPolicy.from_config({})
        assert policy.is_deer(0) is True
        assert policy.is_deer(1) is False
