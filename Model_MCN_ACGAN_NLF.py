import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, UpSampling2D, Add, Activation, Concatenate, BatchNormalization, LeakyReLU
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
import cv2 as cv

from Evaluation import evaluation
from Loss_Functions import *


# ===================== Image Preprocessing =====================
def preprocess_images(data, img_size):
    resized = np.zeros((data.shape[0], img_size, img_size, 3))
    for i in range(data.shape[0]):
        resized[i] = tf.image.resize(data[i], (img_size, img_size))
    return resized


# ===================== Steganography =====================
def Stegno(Cover_Images, Secret_Images):
    Stegnograpy_images = []
    for i in range(len(Cover_Images)):
        cover = Cover_Images[i].astype('uint8')
        secret = cv.resize(Secret_Images[i].astype('uint8'), (cover.shape[1], cover.shape[0]))
        cover_cleared = cover & 0b11111100
        secret_bits = secret >> 6
        stego = cover_cleared | secret_bits
        Stegnograpy_images.append(stego)
    return np.asarray(Stegnograpy_images)


# ===================== Generator =====================
def generator_block(x, filters=64):
    shortcut = x
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Add()([shortcut, x])
    x = Activation("relu")(x)
    return x


# ===================== Discriminator =====================
def MCN_ACGAN_Discriminator(input_shape=(128, 128, 3)):
    img_input = Input(shape=input_shape)
    x = Conv2D(64, 3, strides=2, padding="same")(img_input)
    x = LeakyReLU(0.2)(x)
    x = Conv2D(128, 3, strides=2, padding="same")(x)
    x = LeakyReLU(0.2)(x)
    x = Conv2D(256, 3, strides=2, padding="same")(x)
    x = LeakyReLU(0.2)(x)
    x = Conv2D(512, 3, strides=2, padding="same")(x)
    x = LeakyReLU(0.2)(x)
    x = Conv2D(1, 3, padding="same", activation="sigmoid")(x)
    return Model(inputs=img_input, outputs=x, name="MCN_ACGAN_Discriminator")


def MCN_ACGAN_Generator(input_shape=(64, 64, 3), num_blocks=5, filters=64, act_fn='relu'):
    cover_input = Input(shape=input_shape, name="Cover_Image")
    secret_input = Input(shape=input_shape, name="Secret_Image")

    x = Conv2D(filters, 3, padding="same", activation=act_fn)(cover_input)

    for _ in range(num_blocks):
        shortcut = x
        x = Conv2D(filters, 3, padding="same")(x)
        x = BatchNormalization()(x)
        x = Activation(act_fn)(x)
        x = Conv2D(filters, 3, padding="same")(x)
        x = BatchNormalization()(x)
        x = Add()([shortcut, x])
        x = Activation(act_fn)(x)

    fused = Add()([x, Conv2D(filters, 3, padding="same")(secret_input)])
    x = UpSampling2D()(fused)
    x = Conv2D(filters, 3, padding="same", activation=act_fn)(x)
    x = UpSampling2D()(x)
    output = Conv2D(3, 3, padding="same", activation="sigmoid", name="Stego_Image")(x)

    return Model(inputs=[cover_input, secret_input], outputs=output, name="MCN_ACGAN_Generator")


def Model_MCN_ACGAN_NLF(Cover_Images, Secret_Images, LP=None, sol=None):
    if sol is None:
        sol = [64, 20, 1]  # filters, epochs, activation function
    if LP is None:
        LP = novel_loss
    Activation = ['Linear', 'relu', 'leaky relu', 'tanh', 'sigmoid', 'softmax']
    filters = sol[0]
    EPOCHS = sol[1]
    act_fn = Activation[int(sol[2])]
    IMAGE_SIZE = 64

    # Preprocess images
    Cover = preprocess_images(Cover_Images, IMAGE_SIZE)
    Secret_Img = np.array([Secret_Images[0] for _ in range(Cover_Images.shape[0])])
    Secret = preprocess_images(Secret_Img, IMAGE_SIZE)
    Target = Stegno(Cover_Images, Secret_Img)
    Target = preprocess_images(Target, IMAGE_SIZE)

    # Split dataset
    Xc_train, Xc_test, Xs_train, Xs_test, y_train, y_test = train_test_split(
        Cover, Secret, Target, test_size=0.25, shuffle=True
    )

    # Build generator and discriminator
    generator = MCN_ACGAN_Generator(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), num_blocks=5, filters=filters,
                                    act_fn=act_fn)
    discriminator = MCN_ACGAN_Discriminator(input_shape=(IMAGE_SIZE * 2, IMAGE_SIZE * 2, 3))
    discriminator.compile(optimizer=Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])

    # Build GAN
    discriminator.trainable = False
    gen_input_cover = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    gen_input_secret = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    gen_output = generator([gen_input_cover, gen_input_secret])
    gan_output = discriminator(UpSampling2D(size=(2, 2))(gen_output))
    gan_model = Model([gen_input_cover, gen_input_secret], gan_output, name="MCN_ACGAN_NLF")
    gan_model.compile(optimizer=Adam(1e-4), loss=LP)

    # Training loop
    BATCH_SIZE = 8
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch + 1}/{EPOCHS}")
        for i in range(0, Xc_train.shape[0], BATCH_SIZE):
            cover_batch = Xc_train[i:i + BATCH_SIZE]
            secret_batch = Xs_train[i:i + BATCH_SIZE]
            target_batch = y_train[i:i + BATCH_SIZE]

            # Train discriminator
            stego_batch = generator.predict([cover_batch, secret_batch])
            real_labels = np.ones((stego_batch.shape[0], 1, 1, 1))
            fake_labels = np.zeros((stego_batch.shape[0], 1, 1, 1))
            discriminator.train_on_batch(stego_batch, fake_labels)
            discriminator.train_on_batch(UpSampling2D(size=(2, 2))(target_batch), real_labels)

            # Train generator via GAN
            gan_model.train_on_batch([cover_batch, secret_batch], real_labels)

    # Predictions
    Pred = generator.predict([Xc_test, Xs_test])
    Pred = preprocess_images(Pred, Cover_Images.shape[1])
    Eval = [evaluation(y_test[i].astype("uint8"), Pred[i].astype("uint8")) for i in range(Pred.shape[0])]
    EVAl = np.mean(Eval, axis=0)
    return EVAl, Pred
