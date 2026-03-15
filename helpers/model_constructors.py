from ml.neural_net import NeuralNetwork
import torch

def get_nn_model(fp = "ml/models/nn_model.pth"):
    model = NeuralNetwork()

    model.load_state_dict(torch.load(fp))
    model.eval()

    return model
