import unittest

from _rollout_checks import MultiEpochChecks
from _target import load

step = load("24_cispo_step").cispo_step


class UpdateTests(MultiEpochChecks, unittest.TestCase):
    algorithm = "cispo"
    update = staticmethod(step)
