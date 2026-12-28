import unittest

from _rollout_checks import MultiEpochChecks
from _target import load

step = load("23_gspo_step").gspo_step


class UpdateTests(MultiEpochChecks, unittest.TestCase):
    algorithm = "gspo"
    update = staticmethod(step)
