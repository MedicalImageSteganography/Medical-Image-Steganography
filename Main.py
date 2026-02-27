import numpy as np
import os
import cv2 as cv
from numpy import matlib
from CLO import CLO
from FFO import FFO
from Global_vars import Global_vars
from Loss_Functions import *
from MFO import MFO
from Model_MCN_ACGAN_NLF import Model_MCN_ACGAN_NLF
from Model_MediSR_Net import Model_MediSR_Net
from Model_ResNet152 import Model_ResNet152
from Model_SVM_IWT import Model_SVM_IWT
from OOA import OOA
from Obj_fun import objfun
from PROPOSED import PROPOSED
from Plot_Results import *

no_of_dataset = 3


def Read_image(Image_path):
    Image = cv.imread(Image_path)
    img = cv.resize(Image, (512, 512))
    img = np.uint8(img)
    return img


# Read the Dataset 1
an = 0
if an == 1:
    Datasets = './Datasets/Dataset_1/'
    data_path = os.listdir(Datasets)
    Images = []
    count = 0
    for n in range(len(data_path)):
        test_rain_fold = Datasets + data_path[n]
        test_rain_path = os.listdir(test_rain_fold)
        for i in range(len(test_rain_path)):
            classes_fold = test_rain_fold + '/' + test_rain_path[i]
            classes_path = os.listdir(classes_fold)
            for j in range(len(classes_path)):
                print(n, len(data_path), i, len(test_rain_path), j, len(classes_path), count)
                Image_path = classes_fold + '/' + classes_path[j]
                Image = Read_image(Image_path)
                Images.append(Image)
                count += 1
    index = np.arange(len(Images))
    np.random.shuffle(index)
    Images = np.asarray(Images)
    Shuffled_Images = Images[index]
    np.save('Index_1.npy', index)
    np.save('Images_1.npy', Shuffled_Images)


# Read the Dataset 2
an = 0
if an == 1:
    Datasets = './Datasets/Dataset_2/Data/'
    data_path = os.listdir(Datasets)
    Images = []
    count = 0
    for n in range(len(data_path)):
        test_rain_fold = Datasets + data_path[n]
        test_rain_path = os.listdir(test_rain_fold)
        for i in range(len(test_rain_path)):
            classes_fold = test_rain_fold + '/' + test_rain_path[i]
            classes_path = os.listdir(classes_fold)
            for j in range(len(classes_path)):
                print(n, len(data_path), i, len(test_rain_path), j, len(classes_path), count)
                Image_path = classes_fold + '/' + classes_path[j]
                Image = Read_image(Image_path)
                Images.append(Image)
                count += 1
    index = np.arange(len(Images))
    np.random.shuffle(index)
    Images = np.asarray(Images)
    Shuffled_Images = Images[index]
    np.save('Index_2.npy', index)
    np.save('Images_2.npy', Shuffled_Images)


# Read the Dataset 3
an = 0
if an == 1:
    Datasets = './Datasets/Dataset_3/CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone/'
    data_path = os.listdir(Datasets)
    Images = []
    count = 0
    for n in range(len(data_path)):
        classes_fold = Datasets + data_path[n]
        classes_path = os.listdir(classes_fold)
        for j in range(500):  # len(classes_path)
            print(n, len(data_path), j, len(classes_path), count)
            Image_path = classes_fold + '/' + classes_path[j]
            Image = Read_image(Image_path)
            Images.append(Image)
            count += 1
    index = np.arange(len(Images))
    np.random.shuffle(index)
    Images = np.asarray(Images)
    Shuffled_Images = Images[index]
    np.save('Index_3.npy', index)
    np.save('Images_3.npy', Shuffled_Images)


# Read Secret Image
an = 0
if an == 1:
    image = []
    Image = cv.imread('./Datasets/Secret Image/Org_1.jpg')
    image.append(Image)
    np.save('Secret_Image.npy', np.asarray(image))


# Optimization for Steganography
an = 0
if an == 1:
    FITNESS = []
    BESTSOL = []
    for n in range(no_of_dataset):
        Feat = np.load('Images_' + str(n + 1) + '.npy', allow_pickle=True)
        Secret_Image = np.load('Secret_Image.npy', allow_pickle=True)
        Global_vars.Feat_1 = Feat
        Global_vars.Feat_2 = Secret_Image
        Npop = 10
        Chlen = 3  # hidden neuron count, epoches, Activation function in MCN-ACGAN-NLF
        xmin = matlib.repmat(np.asarray([5, 5, 1]), Npop, 1)
        xmax = matlib.repmat(np.asarray([255, 50, 5]), Npop, 1)
        fname = objfun
        initsol = np.zeros((Npop, Chlen))
        for p1 in range(initsol.shape[0]):
            for p2 in range(initsol.shape[1]):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        Max_iter = 50

        print("CLO...")
        [bestfit1, fitness1, bestsol1, time1] = CLO(initsol, fname, xmin, xmax, Max_iter)  # CLO

        print("MFO...")
        [bestfit2, fitness2, bestsol2, time2] = MFO(initsol, fname, xmin, xmax, Max_iter)  # MFO

        print("FFO...")
        [bestfit3, fitness3, bestsol3, time3] = FFO(initsol, fname, xmin, xmax, Max_iter)  # FFO

        print("OOA...")
        [bestfit4, fitness4, bestsol4, time4] = OOA(initsol, fname, xmin, xmax, Max_iter)  # OOA

        print("PROPOSED...")
        [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)  # IOOA

        BestSol_CLS = [bestsol1.squeeze(), bestsol2.squeeze(), bestsol3.squeeze(), bestsol4.squeeze(),
                       bestsol5.squeeze()]
        fitness = [fitness1.squeeze(), fitness2.squeeze(), fitness3.squeeze(), fitness4.squeeze(), fitness5.squeeze()]

        FITNESS.append(fitness)
        BESTSOL.append(BestSol_CLS)
    np.save('Fitness.npy', np.asarray(FITNESS))
    np.save('BestSol_cls.npy', np.asarray(BESTSOL))  # Save the Bestsol

# Steganography
an = 0
if an == 1:
    Eval_all = []
    for n in range(no_of_dataset):
        Feat = np.load('Images_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Feat
        Secret_Image = np.load('Secret_Image.npy', allow_pickle=True)  # Load the Target
        BestSol = np.load('BestSol_cls.npy', allow_pickle=True)[n]  # Load the BestSolution
        EVAL = []
        # Loss = ['Pixel-wise Cross-Entropy Loss', 'Dice Loss', 'Jaccard Loss', 'Perceptual Loss', 'Novel Loss']
        Loss = [pixelwise_ce_loss, dice_loss, jaccard_loss, perceptual_loss, novel_loss]
        for LP in range(len(Loss)):
            Eval = np.zeros((10, 7))
            for j in range(BestSol.shape[0]):
                sol = BestSol[j, :]
                Eval[j, :], pred0 = Model_MCN_ACGAN_NLF(Feat, Secret_Image, sol=sol, LP=Loss[LP])
            Eval[5, :], pred1 = Model_MediSR_Net(Feat, Secret_Image, LP=Loss[LP])
            Eval[6, :], pred2 = Model_ResNet152(Feat, Secret_Image, LP=Loss[LP])
            Eval[7, :], pred3 = Model_SVM_IWT(Feat, Secret_Image, LP=Loss[LP])
            Eval[8, :], pred4 = Model_MCN_ACGAN_NLF(Feat, Secret_Image, LP=Loss[LP])
            Eval[9, :] = Eval[4, :]
            EVAL.append(Eval)
        Eval_all.append(EVAL)
    np.save('Eval_all_Loss.npy', np.asarray(Eval_all))

plot_conv()
Plot_Loss()
Plot_Batch_Size()
Image_Results()
Sample_Image()
