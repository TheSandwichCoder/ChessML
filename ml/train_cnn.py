import torch
from torch import nn
from ml.dataset import *
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm
from ml.architectures import ConvNeuralNetwork

device = torch.device("cuda")

    

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    
    batch = 0
    for (x1, x2, y) in tqdm(dataloader):
        x1, x2, y = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True), y.to(device, non_blocking=True)

        # Compute prediction error
        pred = model(x1, x2).squeeze(1)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        batch += 1

threshold = 0.1
def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for (x1, x2, y) in tqdm(dataloader):
            x1, x2, y = x1.to(device, non_blocking=True), x2.to(device, non_blocking=True), y.to(device, non_blocking=True)

            pred = model(x1, x2).squeeze(1)

            test_loss += loss_fn(pred, y).item()
            correct += ((pred - y).abs() < threshold).float().sum().item()

    test_loss /= num_batches
    correct /= size

    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
    return correct, test_loss

def main():
    alldata = LichessDataset("./datasets/lichess_2018jan_final.ubyte", CNN_READ_TYPE)

    train_size = int(0.99 * len(alldata))
    test_size = len(alldata) - train_size

    train_set, test_set = random_split(alldata, [train_size, test_size])

    train_loader = DataLoader(train_set, batch_size = 64, shuffle = True, num_workers=4, pin_memory=True, persistent_workers=True,)
    test_loader = DataLoader(test_set, batch_size = 64, shuffle = False)

    for x1, x2, y in test_loader:
        print(f"Shape of x1 [N, C, H, W]: {x1.shape}")
        print(f"Shape of x2 [N, C, H, W]: {x2.shape}")
        print(f"Shape of y: {y.shape} {y.dtype}")
        break

    model = ConvNeuralNetwork().to(device)
    print(model)
    loss_fn = torch.nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr = 1e-5)

    epochs = 20

    highest_acc = 0
    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train(train_loader, model, loss_fn, optimizer)
        acc, l = test(test_loader, model, loss_fn)

        if acc > highest_acc:
            print("NEW BEST - saved model")
            highest_acc = acc
            torch.save(model.state_dict(), "ml/models/best_cnn_model.pth")

    torch.save(model.state_dict(), "ml/models/cnn_model.pth")

    print("Done!")

if __name__ == "__main__":
    main()