import torch
from torch import nn
from ml.dataset import *
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm
from ml.architectures import Transformer
import math

device = torch.device("cuda")

threshold = 0.1

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    
    batch = 0
    for (X, y) in tqdm(dataloader):
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)

        # Compute prediction error
        pred = model(X).squeeze(1)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        batch += 1


def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in tqdm(dataloader):
            X, y = X.to(device), y.to(device)
            pred = model(X).squeeze(1)
            test_loss += loss_fn(pred, y).item()
            correct += ((pred - y).abs() < threshold).float().sum().item()

    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

    return correct, test_loss

def main():
    alldata = LichessDataset("./datasets/lichess_2018jan_final.ubyte", TRANSFORMER_READ_TYPE)

    train_size = int(0.99 * len(alldata))
    test_size = len(alldata) - train_size

    train_set, test_set = random_split(alldata, [train_size, test_size])

    train_loader = DataLoader(train_set, batch_size = 256, shuffle = True, num_workers=4, pin_memory=True, persistent_workers=True,)
    test_loader = DataLoader(test_set, batch_size = 256, shuffle = False)

    for X, y in test_loader:
        print(f"Shape of X [N, C, H, W]: {X.shape}")
        print(f"Shape of y: {y.shape} {y.dtype}")
        break

    model = Transformer().to(device)
    print(model)
    loss_fn = torch.nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-4, betas = (0.9, 0.98))

    epochs = 30

    lowest_l = 100
    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train(train_loader, model, loss_fn, optimizer)
        acc, l = test(test_loader, model, loss_fn)

        if l < lowest_l:
            print("NEW BEST - saved model")
            lowest_l = l
            torch.save(model.state_dict(), "ml/models/best_transformer_model.pth")

    torch.save(model.state_dict(), "ml/models/transformer.pth")

    print("Done!")

if __name__ == "__main__":
    main()