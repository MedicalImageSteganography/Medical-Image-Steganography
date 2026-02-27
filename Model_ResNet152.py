import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet152
from tensorflow.keras.layers import (
    Input, Conv2D, UpSampling2D, Concatenate,
    Activation, BatchNormalization
)
import cv2 as cv
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

from Evaluation import evaluation
from Loss_Functions import *


def preprocess_images(data, img_size):
    resized = np.zeros((data.shape[0], img_size, img_size, 3))
    for i in range(data.shape[0]):
        resized[i] = tf.image.resize(data[i], (img_size, img_size))
    return resized


def decoder_block(x, filters):
    x = UpSampling2D(size=(2, 2))(x)
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x


def Stegno(Cover_Images, Secret_Images):
    Stegnograpy_images = []
    for i in range(len(Cover_Images)):
        print(i, len(Cover_Images))
        cover = Cover_Images[i].astype('uint8')
        secret = cv.resize(Secret_Images[i].astype('uint8'), (cover.shape[1], cover.shape[0]))
        cover_cleared = cover & 0b11111100
        secret_bits = secret >> 6
        stego = cover_cleared | secret_bits
        secret_revealed = (stego & 0b00000011) << 6
        Stegnograpy_images.append(stego)
    return np.asarray(Stegnograpy_images)


def ResNet152_Stego(input_shape=(256, 256, 3)):
    # Inputs
    cover_input = Input(shape=input_shape, name="Cover_Image")
    secret_input = Input(shape=input_shape, name="Secret_Image")

    # Shared ResNet152 Encoder
    base_model = ResNet152(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )

    for layer in base_model.layers:
        layer.trainable = False

    cover_features = base_model(cover_input)
    secret_features = base_model(secret_input)

    # Feature Fusion
    fused = Concatenate()([cover_features, secret_features])

    # Decoder
    x = decoder_block(fused, 512)
    x = decoder_block(x, 256)
    x = decoder_block(x, 128)
    x = decoder_block(x, 64)

    # Final Stego Image
    output = Conv2D(3, 1, padding="same", activation="sigmoid", name="Stego_Image")(x)

    model = Model(inputs=[cover_input, secret_input], outputs=output, name="ResNet152_Stego")
    return model


def Model_ResNet152(Cover_Images, Secret_Images, LP=None):
    if LP is None:
        LP = novel_loss
    IMAGE_SIZE = 256
    Cover = preprocess_images(Cover_Images, IMAGE_SIZE)
    Secret_Img = []
    for i in range(Cover_Images.shape[0]):
        Secret_Img.append(Secret_Images[0])
    Secret_Img = np.asarray(Secret_Img)
    Secret = preprocess_images(Secret_Img, IMAGE_SIZE)
    Target = Stegno(Cover_Images, Secret_Img)
    Target = preprocess_images(Target, IMAGE_SIZE)
    Xc_train, Xc_test, Xs_train, Xs_test, y_train, y_test = train_test_split(
        Cover, Secret, Target, test_size=0.25, shuffle=True
    )
    model = ResNet152_Stego(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    model.compile(optimizer=Adam(learning_rate=1e-4), loss=LP, metrics=["accuracy"] )
    model.summary()
    model.fit(
        [Xc_train, Xs_train], y_train, epochs=20, batch_size=8, validation_data=([Xc_test, Xs_test], y_test))
    Pred = model.predict([Xc_test, Xs_test])
    Pred = preprocess_images(Pred, Cover_Images.shape[1])
    Eval = [evaluation(y_test[i].astype("uint8"), Pred[i].astype("uint8")) for i in range(Pred.shape[0])]
    EVAl = np.mean(Eval, axis=0)
    return EVAl, Pred
