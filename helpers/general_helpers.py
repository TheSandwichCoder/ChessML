import numpy as np
import torch

def invert_bits(b):
  """Inverts all bits of a 64-bit bitboard."""
  return b ^ (1<<64) - 1

def bitboards_to_tensor(bitboards):
    arr = np.asarray(bitboards, dtype=np.uint64)
    byte_view = arr.view(np.uint8).reshape(-1, 8)
    bits = np.unpackbits(byte_view, axis=1, bitorder="little")
    return torch.from_numpy(bits.astype(np.float32)).view(-1)   # 16 * 64 = 1024
    
def extra_info_to_tensor(extra):
    x = torch.zeros(5, dtype = torch.float32)
    en_passant = extra & 0b1111

    extra = extra >> 4
    bqs = (extra >> 0) & 1
    bks = (extra >> 1) & 1
    wqs = (extra >> 2) & 1
    wks = (extra >> 3) & 1

    x[0] = float(wks)
    x[1] = float(wqs)
    x[2] = float(bqs)
    x[3] = float(bks)
    x[4] = float(en_passant)

    return x

def color_to_tensor(col):
    if col == 1:
        return torch.tensor([1])
    else:
        return torch.tensor([-1])
    