from ml.dataset import *
from helpers.general_helpers import *
from torch.utils.data import DataLoader, random_split
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from ml.architectures import *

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
    
    train_dist = nn_test(train_loader, model, None)
    test_dist = nn_test(test_loader, model, None)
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

def cnn_stats():
    model = get_cnn_model()

    alldata = LichessDataset("./datasets/lichess_2018jan_final.ubyte", CNN_READ_TYPE)

    train_size = int(0.99 * len(alldata))
    test_size = len(alldata) - train_size

    train_set, test_set = random_split(alldata, [train_size, test_size])
    train_loader, test_loader = DataLoader(train_set, batch_size = 256, shuffle = False), DataLoader(test_set, batch_size = 256, shuffle = False)
    
    train_dist = cnn_test(train_loader, model, None)
    test_dist = cnn_test(test_loader, model, None)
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

def threshold_dist(dist, t):
    return np.sum(abs(dist) < t) / len(dist)

def get_mae(dist):
    return abs(dist).mean()

def comp_stats():
    nn_model = get_nn_model()
    cnn_model = get_cnn_model()
    transformer_model = get_transformer_model()

    data_cnn = LichessDataset("./datasets/lichess_2018jan_final.ubyte", CNN_READ_TYPE)
    data_nn = LichessDataset("./datasets/lichess_2018jan_final.ubyte", NN_READ_TYPE)
    data_transformer = LichessDataset("./datasets/lichess_2018jan_final.ubyte", TRANSFORMER_READ_TYPE)

    test_size = 10_000
    rest = len(data_cnn) - test_size

    test_set_cnn, _ = random_split(data_cnn, [test_size, rest])
    test_set_nn, _ = random_split(data_nn, [test_size, rest])
    test_set_transformer, _ = random_split(data_transformer, [test_size, rest])

    test_loader_cnn, test_loader_nn, test_loader_transformer = DataLoader(test_set_cnn, batch_size = 256, shuffle = False), DataLoader(test_set_nn, batch_size = 256, shuffle = False), DataLoader(test_set_transformer, batch_size = 256, shuffle = False)

    nn_dist = nn_test(test_loader_nn, nn_model, None)
    print(f"nn acc [0.1] {round(threshold_dist(nn_dist, 0.1), 3)}, [0.5] {round(threshold_dist(nn_dist, 0.5), 3)}, [1.0] {round(threshold_dist(nn_dist, 1.0), 3)} mae {round(get_mae(nn_dist), 3)}")
    cnn_dist = cnn_test(test_loader_cnn, cnn_model, None)
    print(f"cnn acc [0.1] {round(threshold_dist(cnn_dist, 0.1), 3)}, [0.5] {round(threshold_dist(cnn_dist, 0.5), 3)}, [1.0] {round(threshold_dist(cnn_dist, 1.0), 3)} mae {round(get_mae(cnn_dist), 3)}")
    transformer_dist = transformer_test(test_loader_transformer, transformer_model, None)
    print(f"transformer acc [0.1] {round(threshold_dist(transformer_dist, 0.1), 3)}, [0.5] {round(threshold_dist(transformer_dist, 0.5), 3)}, [1.0] {round(threshold_dist(transformer_dist, 1.0), 3)} mae {round(get_mae(transformer_dist), 3)}")

    show_plot(nn_dist, x2 = cnn_dist, x3=transformer_dist, label = "Testing Data")

def show_plot(x, x2 = None, x3 = None, label = "Some Plot"):

    plt.hist(x, bins=100, density=True, alpha=0.3, color='skyblue', label=label)
    if not x2 is None:
        plt.hist(x2, bins=100, density=True, alpha=0.3, color='red')
    if not x3 is None:
        plt.hist(x3, bins=100, density=True, alpha=0.3, color='yellow')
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


def nn_test(dataloader, model, loss_fn):
    model.eval()
    
    dists = np.array([])

    with torch.no_grad():
        for X, y in tqdm(dataloader):
            X, y = X.to(device), y.to(device)
            pred = model(X).squeeze(1)
            
            dists = np.concatenate((dists, (pred - y).numpy()))

    return dists

def cnn_test(dataloader, model, loss_fn):
    model.eval()
    
    dists = np.array([])

    with torch.no_grad():
        
        for (x1, x2, y) in tqdm(dataloader):
            x1, x2, y = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True), y.to(device, non_blocking=True)

            pred = model(x1, x2).squeeze(1)

            dists = np.concatenate((dists, (pred - y).numpy()))

    return dists

def tanh_to_centipawn(x):
    eps = 1e-6

    pred_tanh = x.clamp(-1 + eps, 1 - eps)
    pred_cp = 400.0 * 0.5 * torch.log((1 + pred_tanh) / (1 - pred_tanh))

    return pred_cp


def transformer_test(dataloader, model, loss_fn):
    model.eval()
    
    dists = np.array([])

    with torch.no_grad():
        
        for (x1, y) in tqdm(dataloader):
            x1, y = x1.to(device, non_blocking=True), y.to(device, non_blocking=True)

            pred = model(x1).squeeze(1)

            pred_cp = tanh_to_centipawn(pred) / 100.0
            y_cp = tanh_to_centipawn(y) / 100.0

            dists = np.concatenate((dists, (pred_cp - y_cp).numpy()))

    return dists


# cnn_stats()
# nn_stats()
comp_stats()