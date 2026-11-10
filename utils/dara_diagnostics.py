"""Paired-run mechanism statistics, independent of feature channels and quality metrics."""
import math


def core_increment(ray_count, dual_count, ray_mass, dual_mass):
    """Ratios conditional on Ray passing, computed BEFORE support filtering.

    Mass is sum_i support_i over the same original Gaussian IDs and camera(s).
    The paired accumulations may differ at the float32 atomic roundoff level.
    Undefined ratios (empty Ray set or zero mass) are JSON null, never zero.
    """
    if ray_count < 0 or not 0 <= dual_count <= ray_count:
        raise ValueError('Dual association set must be a subset of Ray')
    if not all(math.isfinite(x) and x >= 0 for x in (ray_mass, dual_mass)):
        raise ValueError('Contribution masses must be finite and nonnegative')
    if dual_mass > ray_mass + 2e-5 + 2e-4*ray_mass:
        raise ValueError('Dual mass exceeds Ray mass beyond atomic tolerance')
    removed_mass = ray_mass-dual_mass
    return dict(ray_associations=ray_count, dual_associations=dual_count,
                core_extra_removed_associations=ray_count-dual_count,
                core_extra_removed_association_fraction=(ray_count-dual_count)/ray_count if ray_count else None,
                ray_contribution_mass=ray_mass, dual_contribution_mass=dual_mass,
                core_extra_removed_contribution_mass=removed_mass,
                core_extra_removed_contribution_fraction=removed_mass/ray_mass if ray_mass else None,
                mass_definition='sum of gated support over all original Gaussian IDs, before filtering',
                mass_method='paired Ray-only minus Dual runs; float32 atomics, float64 reduction')
