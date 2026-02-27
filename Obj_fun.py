import numpy as np
from Global_vars import Global_vars
from Model_MCN_ACGAN_NLF import Model_MCN_ACGAN_NLF


def objfun(Soln):
    Feat_1 = Global_vars.Feat_1
    Feat_2 = Global_vars.Feat_2
    Fitn = np.zeros(Soln.shape[0])
    dimension = len(Soln.shape)
    if dimension == 2:
        for i in range(Soln.shape[0]):
            sol = np.round(Soln[i, :]).astype(np.int16)
            Eval, predict = Model_MCN_ACGAN_NLF(Feat_1, Feat_2, sol)
            Fitn[i] = (1 / Eval[1]) + Eval[5]  # (1 / PSNR) + MSE)
        return Fitn
    else:
        sol = np.round(Soln).astype(np.int16)
        Eval, predict = Model_MCN_ACGAN_NLF(Feat_1, Feat_2, sol)
        Fitn = (1 / Eval[1]) + Eval[5]  # (1 / PSNR) + MSE)
        return Fitn
