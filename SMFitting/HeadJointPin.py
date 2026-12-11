"""Hold the second sphere from the top on SMPL's highest joint (15, head), at a fixed radius."""

import numpy as np

# Radius of that sphere, in m, for the template and every beta.
headSphereRadius = 0.060

# Joint 15 of the male model in the star pose for each fitting surface, in the frame of the
# text files (Y up). It is the position the GUI's "To joint" button gives
# (J_regressor @ posed vertices). betaN.obj is the body at beta N = +1, the other two are
# the base body. Recompute these if the SMPL model or a surface changes.
headJointBySurface = {
    "SMPL_starpose.obj": (0.001161, 0.378135, 0.036816),
    "SMPL_starpose_head.obj": (0.001161, 0.378135, 0.036816),
    # Female model, same star pose and the same J_regressor @ posed vertices recipe.
    "SMPL_female.obj": (0.003727, 0.339118, 0.032230),
    # examples/OBJ_female, from scripts/export_beta_objs.py (female_beta N = +1 on beta N).
    "female_base.obj": (0.003727, 0.339118, 0.032230),
    "female_beta0.obj": (0.003798, 0.353176, 0.033806),
    "female_beta1.obj": (0.004106, 0.343410, 0.036641),
    "female_beta2.obj": (0.003821, 0.343928, 0.031793),
    "female_beta3.obj": (0.003494, 0.336214, 0.031743),
    "female_beta4.obj": (0.003421, 0.340604, 0.033302),
    "female_beta5.obj": (0.003670, 0.339112, 0.035521),
    "female_beta6.obj": (0.003668, 0.338676, 0.033986),
    "female_beta7.obj": (0.004102, 0.340329, 0.032262),
    "female_beta8.obj": (0.002206, 0.339218, 0.032415),
    "female_beta9.obj": (0.004259, 0.339040, 0.032631),
    "beta0.obj": (0.001039, 0.361518, 0.035512),
    "beta1.obj": (0.000916, 0.380912, 0.041587),
    "beta2.obj": (0.001206, 0.383664, 0.037246),
    "beta3.obj": (0.001001, 0.381240, 0.038727),
    "beta4.obj": (0.000742, 0.376188, 0.035371),
    "beta5.obj": (0.001285, 0.377770, 0.038902),
    "beta6.obj": (0.001113, 0.378004, 0.038294),
    "beta7.obj": (0.001107, 0.379359, 0.035526),
    "beta8.obj": (0.002490, 0.377684, 0.037143),
    "beta9.obj": (0.001290, 0.378286, 0.037090),
}


def secondSphereFromTop(spheres):
    """Index of the second highest sphere centre, with z up (the notebooks' rotated frame)."""
    return int(np.argsort([sphere.center[2] for sphere in spheres])[-2])


def solveWithPinnedSphere(matrix, rightHandSide, sphereIndex, pinnedValues):
    """Least-squares solution of matrix @ x = rightHandSide with one sphere held fixed.

    x holds (cx, cy, cz, r) per sphere. pinnedValues is (cx, cy, cz) to fix the centre only,
    or (cx, cy, cz, r) to fix the radius too. The fixed unknowns leave the system, so all the
    others are fitted around them.
    """
    pinnedColumns = 4 * sphereIndex + np.arange(len(pinnedValues))
    freeColumns = np.delete(np.arange(matrix.shape[1]), pinnedColumns)
    solution = np.zeros(matrix.shape[1])
    solution[pinnedColumns] = pinnedValues


    solution[freeColumns] = np.linalg.lstsq(
        matrix[:, freeColumns],
        rightHandSide - matrix[:, pinnedColumns] @ solution[pinnedColumns],
        rcond=None,
    )[0]

    
    return solution
