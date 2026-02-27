import numpy as np
import pywt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import cv2 as cv

from Evaluation import evaluation
from Loss_Functions import *


# ===================== Image Preprocessing =====================
def preprocess_images(data, img_size):
    resized = np.zeros((data.shape[0], img_size, img_size, 3))
    for i in range(data.shape[0]):
        resized[i] = cv.resize(data[i], (img_size, img_size))
    return resized


# ===================== Steganography Embedding =====================
def Stegno(Cover_Images, Secret_Images):
    """
    Simple bit-plane based steganography to generate stego images
    """
    Stegnograpy_images = []
    for i in range(len(Cover_Images)):
        cover = Cover_Images[i].astype('uint8')
        secret = cv.resize(Secret_Images[i].astype('uint8'), (cover.shape[1], cover.shape[0]))
        cover_cleared = cover & 0b11111100  # clear 2 LSBs
        secret_bits = secret >> 6  # take 2 MSBs of secret
        stego = cover_cleared | secret_bits  # embed secret bits
        Stegnograpy_images.append(stego)
    return np.asarray(Stegnograpy_images)


# ===================== IWT Feature Extraction =====================
def iwt_features(images, wavelet='haar', level=1):
    """
    Integer Wavelet Transform (IWT) feature extraction for SVM
    """
    num_samples = images.shape[0]
    features = []

    for i in range(num_samples):
        img = images[i].astype(np.float32)
        coeffs = pywt.wavedec2(img, wavelet=wavelet, level=level)
        feat_vector = []
        for c in coeffs:
            if isinstance(c, tuple):
                for subband in c:
                    feat_vector.extend(subband.flatten())
            else:
                feat_vector.extend(c.flatten())
        features.append(feat_vector)
    return np.array(features, dtype=np.float32)


#  SVM + IWT Model
def Model_SVM_IWT(Cover_Images, Secret_Images, LP=None, Labels=None, test_size=0.25, kernel='rbf', C=1.0, gamma='scale'):
    if LP is None:
        LP = novel_loss

    IMAGE_SIZE = 64

    # Preprocess images
    Cover = preprocess_images(Cover_Images, IMAGE_SIZE)
    Secret_Img = []
    for i in range(Cover_Images.shape[0]):
        Secret_Img.append(Secret_Images[0])
    Secret_Img = np.asarray(Secret_Img)
    Secret = preprocess_images(Secret_Img, IMAGE_SIZE)
    Target = Stegno(Cover_Images, Secret_Img)
    Target = preprocess_images(Target, IMAGE_SIZE)

    # Flatten images to grayscale if needed for IWT
    Target_gray = np.array([cv.cvtColor(img.astype('uint8'), cv.COLOR_RGB2GRAY) for img in Target])

    # Extract IWT features
    features = iwt_features(Target_gray)

    # Normalize features
    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    # Labels for SVM
    if Labels is None:
        # Binary labels: 0 = cover, 1 = stego
        Labels = np.array([0] * len(Cover_Images) + [1] * len(Target))
        features = np.vstack((iwt_features(
            np.array(Cover_gray := np.array([cv.cvtColor(img.astype('uint8'), cv.COLOR_RGB2GRAY) for img in Cover]))),
                              features))

    X_train, X_test, y_train, y_test = train_test_split(features, Labels, test_size=test_size, shuffle=True)
    svm_model = SVC(kernel=kernel, C=C, gamma=gamma, probability=True)
    svm_model.fit(X_train, y_train)
    y_pred = svm_model.predict(X_test)
    Eval = [evaluation(np.array([y_test[i]]), np.array([y_pred[i]])) for i in range(len(y_test))]
    EVAl = np.mean(Eval, axis=0)
    return EVAl, svm_model, y_pred
