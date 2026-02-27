from tensorflow.keras.applications import VGG19
import tensorflow.keras.backend as K


def dice_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def jaccard_loss(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    union = K.sum(y_true_f) + K.sum(y_pred_f) - intersection
    return 1 - (intersection + smooth) / (union + smooth)


def pixelwise_ce_loss(y_true, y_pred):
    return K.mean(K.binary_crossentropy(y_true, y_pred))


def perceptual_loss(y_true, y_pred):
    # Simplified perceptual loss using VGG19 features
    vgg = VGG19(include_top=False, weights='imagenet', input_shape=(64, 64, 3))
    vgg.trainable = False
    y_true_feat = vgg(y_true)
    y_pred_feat = vgg(y_pred)
    return K.mean(K.square(y_true_feat - y_pred_feat))


def novel_loss(y_true, y_pred):
    squared_loss = K.square(y_true - y_pred)
    abs_loss = K.abs(y_true - y_pred)
    loss = K.mean(squared_loss + abs_loss)
    return (K.shape(y_true)[0] / 100.0) * loss
