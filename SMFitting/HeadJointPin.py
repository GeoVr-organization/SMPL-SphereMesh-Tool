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
