import torch
from torch import nn
import struct
from tqdm import tqdm
from torch.utils.data import Dataset
from helpers.general_helpers import *
from helpers.chess_helpers import *
import numpy as np

NN_READ_TYPE = 0
CNN_READ_TYPE = 1
TRANSFORMER_READ_TYPE = 2

class LichessDataset(Dataset):
    def __init__(self, file_path, read_type = NN_READ_TYPE):
        self.fp = file_path

        with open(file_path, "rb") as f:
            self.magic = struct.unpack(">I", f.read(4))[0]
            self.num_positions = struct.unpack(">I", f.read(4))[0] - 1
            # self.num_positions = 100000 # limit
            self.feature_bytes = struct.unpack(">I", f.read(4))[0]
            self.label_bytes = struct.unpack(">I", f.read(4))[0]

        self.header_size = 16
        self.record_size = self.feature_bytes + self.label_bytes

        self.read_type = read_type

        # self.feature_arr = torch.zeros(self.num_positions, 1030, dtype=torch.float32)
        # self.label_arr = torch.zeros(self.num_positions, 1, dtype=torch.float32)
        # self.load_dataset()

    def __len__(self):
        return self.num_positions
    
        
    def load_dataset(self):
        print("LOADING DATA")
        with open(self.fp, "rb") as f:
            for i in tqdm(range(self.num_positions)):
                # TOOD - CNN VERSION
                feat, lab = self.get_item(f, i)
                
                self.feature_arr[i] = feat
                self.label_arr[i] = lab
    
    def get_item(self, f, idx):
        if idx < 0 or idx >= self.num_positions:
            raise IndexError("idx out of range")

        offset = self.header_size + idx * self.record_size

        f.seek(offset)
        # feature_data = f.read(self.feature_bytes)
        # label_data = f.read(self.label_bytes)

        bitboards = struct.unpack(">16Q", f.read(128))
        other_info = struct.unpack(">B", f.read(1))[0]
        color = struct.unpack(">B", f.read(1))[0]

        # divide by 100 because my dumb ass forgot to normalize it (centipawn)
        label = struct.unpack(">h", f.read(self.label_bytes))[0] / 100
        
        bb_tensor = bitboards_to_tensor(bitboards)
        extra_tensor = torch.cat([extra_info_to_tensor(other_info), color_to_tensor(color)], dim=0)

        label = torch.tensor(label, dtype = torch.float32)

        if self.read_type == NN_READ_TYPE:
            features = torch.cat([bb_tensor.flatten(), extra_tensor], dim=0)
            return features, label
        
        elif self.read_type == CNN_READ_TYPE:
            return bb_tensor.reshape((16, 8, 8)), extra_tensor, label
        
        elif self.read_type == TRANSFORMER_READ_TYPE:
            return tokenize_tensor(bb_tensor, extra_tensor)
        
        else:
            raise KeyError("invalid read type")
        
    def __getitem__(self, idx):
        with open(self.fp, "rb") as f:
            return self.get_item(f, idx)
        # return self.feature_arr[idx], self.label_arr[idx]

    



        