import unittest
from utils.dara_diagnostics import core_increment


class ConditionalCoreMetrics(unittest.TestCase):
    def test_count_and_weight_are_distinct(self):
        # Ray contributions .8,.1,.1; Core rejects the last two.
        out=core_increment(3,1,1.,.8)
        self.assertAlmostEqual(out['core_extra_removed_association_fraction'],2/3)
        self.assertAlmostEqual(out['core_extra_removed_contribution_fraction'],.2)

    def test_empty_ray_is_undefined_and_roundoff_is_retained(self):
        out=core_increment(0,0,0.,0.)
        self.assertIsNone(out['core_extra_removed_association_fraction'])
        self.assertIsNone(out['core_extra_removed_contribution_fraction'])
        out=core_increment(2,2,1.,1.+1e-8)
        self.assertLess(out['core_extra_removed_contribution_mass'],0) # raw residual, not hidden

    def test_invalid_paired_comparison_rejected(self):
        for args in [(2,3,1.,1.),(2,1,1.,2.),(2,1,float('nan'),1.)]:
            with self.assertRaises(ValueError): core_increment(*args)
