from ml.neural_net import NeuralNetwork
from ml.dataset import *
from helpers.general_helpers import *
from helpers.model_constructors import get_nn_model
from torch.utils.data import DataLoader, random_split
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


device = torch.device("cpu")


def nn_stats():
    model = get_nn_model()

    alldata = LichessDataset("./datasets/lichess_2018jan_final.ubyte", NN_READ_TYPE)

    train_size = int(0.99 * len(alldata))
    test_size = len(alldata) - train_size

    train_set, test_set = random_split(alldata, [train_size, test_size])
    train_loader, test_loader = DataLoader(train_set, batch_size = 256, shuffle = False), DataLoader(test_set, batch_size = 256, shuffle = False)
    mu = 0
    sigma = 1
    
    train_dist = test(train_loader, model, None)
    test_dist = test(test_loader, model, None)
    all_dist = np.concatenate((train_dist, test_dist))

    # train_dist = np.linspace(mu - 4*sigma, mu + 4*sigma, 100)
    # test_dist = np.linspace(mu - 4*sigma, mu + 4*sigma, 100)
    # all_dist = np.linspace(mu - 4*sigma, mu + 4*sigma, 100)


    # train_y = norm.pdf(train_dist, loc = mu, scale = sigma)
    # test_y = norm.pdf(test_dist, loc = mu, scale = sigma)
    # all_y = norm.pdf(all_dist, loc = mu, scale = sigma)

    show_plot(train_dist, label = "Training Data")
    show_plot(test_dist, label = "Testing Data")
    show_plot(all_dist, x2 = test_dist, label = "All Data")



def show_plot(x, x2 = None, label = "Some Plot"):

    plt.hist(x, bins=100, density=True, alpha=0.6, color='skyblue', label=label)
    if not x2 is None:
        plt.hist(x2, bins=100, density=True, alpha=0.6, color='red')
    plt.show()

    # plt.figure(figsize=(8, 5)) # Optional: set the figure size
    # plt.plot(x, y, label=f'Normal Distribution (Mean={mu}, Stdev={sigma})', color='blue')

    # # Optional: Add details for clarity
    # plt.title('Normal Distribution Plot')
    # plt.xlabel('Value')
    # plt.ylabel('Probability Density')
    # plt.legend()
    # plt.grid(True)

    # # 5. Display the plot
    # plt.show()


def test(dataloader, model, loss_fn):
    model.eval()
    
    dists = np.array([])

    with torch.no_grad():
        for X, y in tqdm(dataloader):
            X, y = X.to(device), y.to(device)
            pred = model(X).squeeze(1)
            
            dists = np.concatenate((dists, (pred - y).numpy()))

    return dists

nn_stats()