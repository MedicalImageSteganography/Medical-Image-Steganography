import numpy as np
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mutual_info_score


def Entropy(image):
    pixels = image.flatten()
    hist, _ = np.histogram(pixels, bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]
    entropy = -np.sum(hist * np.log2(hist))
    return entropy


def mean_square_error(Gt_img, orig_img):
    orig_img = orig_img
    Gt_img = Gt_img
    error = orig_img - Gt_img
    M, N = orig_img.shape
    MSE = np.sum(error ** 2) / (M * N)
    return MSE


def normalized_absolute_error(Gt_img, orig_img):
    orig_img = orig_img
    Gt_img = Gt_img
    error = orig_img - Gt_img
    NAE = np.sum(np.abs(error)) / np.sum(orig_img)
    return NAE


def normalized_cross_correlation(Gt_img, orig_img):
    orig_img = orig_img
    Gt_img = Gt_img
    NK = np.sum(orig_img * Gt_img) / np.sum(orig_img * orig_img)
    return NK


def peak_signal_to_noise_ratio(Gt_img, orig_img):
    orig_img = orig_img
    Gt_img = Gt_img
    M, N = orig_img.shape
    error = orig_img - Gt_img
    MSE = np.sum(error ** 2) / (M * N)

    if MSE > 0:
        PSNR = 10 * np.log10((255 * 255) / MSE)
    else:
        PSNR = 99

    return PSNR


def Mutual_Info(Gt_img, orig_img):
    mutual_info = mutual_info_score(orig_img, Gt_img)
    return mutual_info


def structural_content(Gt_img, orig_img):
    orig_img = orig_img
    Gt_img = Gt_img
    SC = np.sum(orig_img ** 2) / np.sum(Gt_img ** 2)
    return SC


def SSIM(Gtimg, Orig_img):
    SSIM = ssim(Orig_img, Gtimg)
    return SSIM


def evaluation(sp, act):
    r = act
    x = sp
    abs_r = np.zeros((1, len(x[0])))
    abs_x_r = np.zeros((1, len(x[0])))
    for i in range(len(r[0])):
        abs_x_r[0, i] = abs(x[0][i] - r[0][i])
    rmse = (sum(abs_x_r[0] ** 2) / len(r[0])) ** 0.5
    mse = mean_square_error(sp, act)
    ncc = normalized_cross_correlation(sp, act)
    psnr = peak_signal_to_noise_ratio(sp, act)
    entropy = Entropy(sp)
    mi = Mutual_Info(sp, act)
    ssim = SSIM(sp, act)
    EVAL_ERR = [ssim, psnr, mi, entropy, rmse, mse, ncc]
    return EVAL_ERR
