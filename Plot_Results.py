import numpy as np
from prettytable import PrettyTable
import matplotlib.pyplot as plt
from matplotlib import pylab
import cv2 as cv
import matplotlib.colors as mcolors

no_of_dataset = 3


def stats(val):
    v = np.zeros(5)
    v[0] = max(val)
    v[1] = min(val)
    v[2] = np.mean(val)
    v[3] = np.median(val)
    v[4] = np.std(val)
    return v


def plot_conv():
    Dataset = ['Dataset 1', 'Dataset 2', 'Dataset 3']
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['Terms', 'CLO-MCN-ACGAN', 'MFO-MCN-ACGAN', 'FFO-MCN-ACGAN', 'OOA-MCN-ACGAN', 'RSSOO-MCN-ACGAN']
    for i in range(Fitness.shape[0]):
        Terms = ['Worst', 'Best', 'Mean', 'Median', 'Std']
        Conv_Graph = np.zeros((Fitness.shape[1], 5))
        for j in range(len(Algorithm) - 1):
            Conv_Graph[j, :] = stats(Fitness[i, j, :])
        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
        print('-------------------------------------------------- Statistical Report', str(Dataset[i]),
              # print('-------------------------------------------------- Statistical Report',
              ' Dataset --------------------------------------------------')

        print(Table)
        length = np.arange(Fitness.shape[-1])
        Conv_Graph = Fitness[i]
        plt.plot(length, Conv_Graph[0, :], color='#e50000', linewidth=3, markersize=12, label=Algorithm[1])
        plt.plot(length, Conv_Graph[1, :], color='#0504aa', linewidth=3, markersize=12, label=Algorithm[2])
        plt.plot(length, Conv_Graph[2, :], color='#76cd26', linewidth=3, markersize=12, label=Algorithm[3])
        plt.plot(length, Conv_Graph[3, :], color='#b0054b', linewidth=3, markersize=12, label=Algorithm[4])
        plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, markersize=12, label=Algorithm[5])
        plt.xlabel('Iteration')
        plt.ylabel('Cost Function')
        plt.legend(loc=1)
        plt.savefig("./Results/Convergence_%s.png" % (Dataset[i]))
        # plt.savefig("./Results/Convergence.png")
        fig = pylab.gcf()
        fig.canvas.manager.set_window_title('Convergence Curve of ' + str(Dataset[i]))
        # fig.canvas.manager.set_window_title('Convergence Curve')
        plt.show()


# https://www.geeksforgeeks.org/deep-learning/loss-functions-in-deep-learning/

def darken_color(hex_color, factor=0.5):
    rgb = mcolors.hex2color(hex_color)
    dark_rgb = tuple([max(0, c * factor) for c in rgb])
    return mcolors.to_hex(dark_rgb)


def Plot_Loss():
    eval = np.load('Eval_all_LF.npy', allow_pickle=True)  # Eval_all_LF Eval_all_Loss
    Terms = ['SSIM', 'PSNR', 'MI', 'Entropy', 'RMSE', 'MSE', 'NCC']
    Graph_Terms = [0, 1, 2, 3, 4, 5, 6]
    Algorithms = ['CLO-MCN-ACGAN', 'MFO-MCN-ACGAN', 'FFO-MCN-ACGAN', 'OOA-MCN-ACGAN', 'RSSOO-MCN-ACGAN']
    Classifiers = ['MediSR-Net', 'ResNet152', 'SVM', 'MCN-CGAN', 'RSSOO-MCN-ACGAN']
    Loss_Functions = ['Pixel-wise \nCross-Entropy Loss', 'Dice Loss', 'Jaccard Loss', 'Perceptual Loss',
                      'Novel Loss']
    for n in range(eval.shape[0]):
        for j in range(len(Graph_Terms)):
            # Graph = eval[n, :5, :, Graph_Terms[j]]
            Graphs = eval[n, Graph_Terms[j], :, :5]
            Graph = np.transpose(Graphs)
            Alg_Graph = np.array([Graph[:, 0], Graph[:, 1], Graph[:, 2], Graph[:, 3], Graph[:, 4]])
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', 'black']
            Darker_colors = [darken_color(c, factor=0.8) for c in colors]
            fig, ax = plt.subplots(figsize=(10, 6))
            x_smooth = np.linspace(0, len(Loss_Functions) - 1, 300)
            x = np.arange(len(Loss_Functions))
            for i, alg in enumerate(Algorithms):
                y = Alg_Graph[i]
                y_smooth = np.interp(x_smooth, x, y)
                ax.plot(x_smooth, y_smooth, linewidth=5, color=colors[i])

                if i == 0 or i == 4:  # 1st and 5th algorithm → label at 1st loss function
                    label_index = 0
                elif i == 1:  # 2nd algorithm → 2nd loss function
                    label_index = 1
                elif i == 2:  # 3rd algorithm → 3rd loss function
                    label_index = 2
                elif i == 3:  # 4th algorithm → 4th loss function
                    label_index = 3
                else:
                    continue  # safeguard (won't trigger)
                label_x = x[label_index]
                label_y = y[label_index]

                ax.text(label_x, label_y * 1.003, alg,
                        fontsize=12, fontweight='bold', color=Darker_colors[i], ha='center', va='bottom', alpha=0.8)

            if Graph_Terms[j] == 0 or Graph_Terms[j] == 1 or Graph_Terms[j] == 2 or Graph_Terms[j] == 3:
                global_peak = np.max(Alg_Graph)
                global_idx = np.unravel_index(np.argmax(Alg_Graph), Alg_Graph.shape)
            else:
                global_peak = np.min(Alg_Graph)
                global_idx = np.unravel_index(np.argmin(Alg_Graph), Alg_Graph.shape)

            peak_x = x[global_idx[1]]
            peak_y = global_peak
            ax.plot(peak_x, peak_y, 'ro', markersize=10)
            ax.plot([peak_x, peak_x], [ax.get_ylim()[0], peak_y], linestyle='--', color='cyan', linewidth=3)  # 82cafc cyan
            ax.plot([ax.get_xlim()[0], peak_x], [peak_y, peak_y], linestyle='--', color='cyan', linewidth=3)
            ax.annotate('Best ' + str(Terms[Graph_Terms[j]]), (peak_x + 0.2, peak_y * 1.001), fontsize=12, weight='bold', color='cyan')
            ax.set_xticks(x)
            ax.set_xticklabels(Loss_Functions, fontsize=12)
            ax.set_xlabel("Loss Functions", fontsize=14, fontweight='bold', color='#35530a')
            ax.set_ylabel(Terms[Graph_Terms[j]], fontsize=14, fontweight='bold', color='#35530a')
            y_min = np.min(Alg_Graph)
            y_max = np.max(Alg_Graph)
            margin = (y_max - y_min) * 0.2
            ax.set_ylim(y_min - margin, y_max + margin)
            # Styling like original image
            ax.spines['bottom'].set_color('red')
            ax.spines['bottom'].set_linewidth(4)
            ax.spines['left'].set_color('red')
            ax.spines['left'].set_linewidth(4)
            ax.spines['top'].set_color('black')
            ax.spines['top'].set_linewidth(3)
            ax.spines['right'].set_color('black')
            ax.spines['right'].set_linewidth(3)

            ax.grid(True, which='major', axis='both', color='#929591', linestyle='-', linewidth=1, alpha=0.9)
            ax.set_axisbelow(True)
            plt.tight_layout()
            path = "./Results/Dataset %s Loss %s Alg.png" % (n + 1, Terms[Graph_Terms[j]])
            fig = pylab.gcf()
            fig.canvas.manager.set_window_title('Loss Function vs ' + Terms[Graph_Terms[j]] + ' of Algorithms of Dataset' + str(n+1))
            plt.savefig(path)
            plt.show()

            Mtd_Graph = np.array([Graph[:, 5], Graph[:, 6], Graph[:, 7], Graph[:, 8], Graph[:, 4]])
            colors = ['#de7e5d', '#0cff0c', '#0652ff', '#fe2c54', 'black']
            Darker_colors = [darken_color(c, factor=0.8) for c in colors]
            fig, ax = plt.subplots(figsize=(10, 6))
            x_smooth = np.linspace(0, len(Loss_Functions) - 1, 300)
            x = np.arange(len(Loss_Functions))
            for i, cls in enumerate(Classifiers):
                y = Mtd_Graph[i]
                y_smooth = np.interp(x_smooth, x, y)
                ax.plot(x_smooth, y_smooth, linewidth=5, color=colors[i])
                if i == 0 or i == 4:  # 1st and 5th algorithm → label at 1st loss function
                    label_index = 0
                elif i == 1:  # 2nd algorithm → 2nd loss function
                    label_index = 1
                elif i == 2:  # 3rd algorithm → 3rd loss function
                    label_index = 2
                elif i == 3:  # 4th algorithm → 4th loss function
                    label_index = 3
                else:
                    continue  # safeguard (won't trigger)
                label_x = x[label_index]
                label_y = y[label_index]
                ax.text(label_x, label_y * 1.003, cls,
                        fontsize=12, fontweight='bold', color=Darker_colors[i], ha='center', va='bottom', alpha=0.8)
            if Graph_Terms[j] == 0 or Graph_Terms[j] == 1 or Graph_Terms[j] == 2 or Graph_Terms[j] == 3:
                global_peak = np.max(Alg_Graph)
                global_idx = np.unravel_index(np.argmax(Alg_Graph), Alg_Graph.shape)
            else:
                global_peak = np.min(Alg_Graph)
                global_idx = np.unravel_index(np.argmin(Alg_Graph), Alg_Graph.shape)
            peak_x = x[global_idx[1]]
            peak_y = global_peak
            ax.plot(peak_x, peak_y, 'ro', markersize=10)
            ax.plot([peak_x, peak_x], [ax.get_ylim()[0], peak_y], linestyle='--', color='cyan', linewidth=2)
            ax.plot([ax.get_xlim()[0], peak_x], [peak_y, peak_y], linestyle='--', color='cyan', linewidth=2)
            ax.annotate('Best ' + str(Terms[Graph_Terms[j]]), (peak_x + 0.2, peak_y * 1.001), fontsize=12, weight='bold', color='cyan')
            ax.set_xticks(x)
            ax.set_xticklabels(Loss_Functions, fontsize=12)
            ax.set_xlabel("Loss Functions", fontsize=14, fontweight='bold', color='#35530a')
            ax.set_ylabel(Terms[Graph_Terms[j]], fontsize=14, fontweight='bold', color='#35530a')
            y_min = np.min(Alg_Graph)
            y_max = np.max(Alg_Graph)
            margin = (y_max - y_min) * 0.2
            ax.set_ylim(y_min - margin, y_max + margin)
            ax.spines['bottom'].set_color('red')
            ax.spines['bottom'].set_linewidth(4)
            ax.spines['left'].set_color('red')
            ax.spines['left'].set_linewidth(4)
            ax.spines['top'].set_color('black')
            ax.spines['top'].set_linewidth(3)
            ax.spines['right'].set_color('black')
            ax.spines['right'].set_linewidth(3)
            ax.grid(True, which='major', axis='both', color='#929591', linestyle='-', linewidth=1, alpha=0.9)
            ax.set_axisbelow(True)
            plt.tight_layout()
            path = "./Results/Dataset %s Loss %s Mtd.png" % (n + 1, Terms[Graph_Terms[j]])
            fig = pylab.gcf()
            fig.canvas.manager.set_window_title('Loss Function vs ' + Terms[Graph_Terms[j]] + ' of Classifier of Dataset' + str(n+1))
            plt.savefig(path)
            plt.show()


def Plot_Batch_Size():
    eval = np.load('Eval_all_BS.npy', allow_pickle=True)
    Terms = ['SSIM', 'PSNR', 'MI', 'Entropy', 'RMSE', 'MSE', 'NCC']
    Table_Term = [0, 1, 2, 3, 4, 5, 6]
    Batch_Size = ['4', '8', '16', '32', '64']
    Algorithm = ['Batch Size', 'CLO-MCN-ACGAN', 'MFO-MCN-ACGAN', 'FFO-MCN-ACGAN', 'OOA-MCN-ACGAN', 'RSSOO-MCN-ACGAN']
    Classifier = ['Batch Size', 'MediSR-Net', 'ResNet152', 'SVM', 'MCN-CGAN', 'RSSOO-MCN-ACGAN']
    for n in range(eval.shape[0]):
        for k in range(len(Table_Term)):
            value = eval[n, :5, :, Table_Term[k]]
            Table = PrettyTable()
            Table.add_column(Algorithm[0], Batch_Size)
            for j in range(len(Algorithm) - 1):
                Table.add_column(Algorithm[j + 1], value[:, j])
            print('--------------------------------------------------', str(Terms[Table_Term[k]]),
                  ' Batch Size vs Algorithm Comparison Dataset ' + str(
                      n + 1) + ' --------------------------------------------------')
            print(Table)

            Table = PrettyTable()
            Table.add_column(Classifier[0], Batch_Size)
            for j in range(len(Classifier) - 1):
                Table.add_column(Classifier[j + 1], value[:, len(Algorithm) + j - 1])
            print('-------------------------------------------------- ', str(Terms[Table_Term[k]]),
                  'Batch Size vs Classifier Comparison Dataset ' + str(
                      n + 1) + ' --------------------------------------------------')
            print(Table)


def Image_Results():
    for n in range(no_of_dataset):
        Image = np.load('Images_' + str(n + 1) + '.npy', allow_pickle=True)
        Secret_Images = np.load('Secret_Image.npy', allow_pickle=True)
        Stegno_Images = np.load('Steganography_Image_' + str(n + 1) + '.npy', allow_pickle=True)
        for i in range(10, 15):
            Clean = Image[i]
            Secret = Secret_Images[0]
            Stegno = Stegno_Images[i]
            cv.imshow('Original Image', Clean)
            cv.imshow('Secret Image', Secret)
            cv.imshow('Stegno Image', Stegno)
            cv.waitKey(750)
            cv.imwrite('./Results/Image_Results/Dataset_' + str(n + 1) + '_Original_image_' + str(i - 9) + '.png', Clean)
            cv.imwrite('./Results/Image_Results/Dataset_' + str(n + 1) + '_Secret_image' + str(i - 9) + '.png', Secret)
            cv.imwrite('./Results/Image_Results/Dataset_' + str(n + 1) + '_Stegno_image' + str(i - 9) + '.png',
                       Stegno)


def Sample_Image():
    for n in range(no_of_dataset):
        Image = np.load('Images_' + str(n + 1) + '.npy', allow_pickle=True)
        for i in range(5):
            img = Image[i]
            cv.imshow('Original Image', img)
            cv.waitKey(750)
            cv.imwrite('./Results/Sample_Image/Dataset_' + str(n + 1) + '_image_' + str(i + 1) + '.png', img)


if __name__ == '__main__':
    plot_conv()
    Plot_Loss()
    Plot_Batch_Size()
    Image_Results()
    Sample_Image()
