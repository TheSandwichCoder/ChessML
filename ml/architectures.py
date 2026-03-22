import torch
from torch import nn
import math

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(1030, 16384),
            nn.ReLU(),
            nn.Linear(16384, 4096),
            nn.ReLU(),
            nn.Linear(4096, 1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        final = self.linear_relu_stack(x)
        return final

class ConvNeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # self.conv_stack = nn.Sequential(
        #     nn.Conv2d(16, 32, 4, padding = 2),
        #     nn.ReLU(),
        #     nn.Conv2d(32, 64, 3, padding = 1),
        #     nn.ReLU(),
        #     nn.MaxPool2d(2, 2),
        #     nn.Conv2d(64, 32, 2),
        # )
        self.conv_stack = nn.Sequential(
            nn.Conv2d(16, 32, 4, padding = 3),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding = 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 2, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 2),
        )

        self.fcn_stack = nn.Sequential(
            nn.Linear(1158, 4096),
            nn.ReLU(),
            nn.Linear(4096, 1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x1, x2):
        x1 = self.conv_stack(x1)

        x1 = torch.flatten(x1, 1)

        x = torch.cat((x1, x2), dim=1)

        final = self.fcn_stack(x)

        return final
    

class MultiHeadAttention(nn.Module):
    def __init__(self, embed_d, num_heads):
        super(MultiHeadAttention, self).__init__()
        # Ensure that the model dimension (d_model) is divisible by the number of heads
        assert embed_d % num_heads == 0, "d_model must be divisible by num_heads"
        
        # Initialize dimensions
        self.embed_d = embed_d # Model's dimension
        self.num_heads = num_heads # Number of attention heads
        self.d_k = embed_d // num_heads # Dimension of each head's key, query, and value
        
        # Linear layers for transforming inputs
        self.W_q = nn.Linear(embed_d, embed_d) # Query transformation
        self.W_k = nn.Linear(embed_d, embed_d) # Key transformation
        self.W_v = nn.Linear(embed_d, embed_d) # Value transformation
        self.W_o = nn.Linear(embed_d, embed_d) # Output transformation
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        # Calculate attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply mask if provided (useful for preventing attention to certain parts like padding)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        
        # Softmax is applied to obtain attention probabilities
        attn_probs = torch.softmax(attn_scores, dim=-1)
        
        # Multiply by values to obtain the final output
        output = torch.matmul(attn_probs, V)
        return output
        
    def split_heads(self, x):
        # Reshape the input to have num_heads for multi-head attention
        batch_size, seq_length, _ = x.size()
        return x.view(batch_size, seq_length, self.num_heads, self.d_k).transpose(1, 2)
        
    def combine_heads(self, x):
        # Combine the multiple heads back to original shape
        batch_size, _, seq_length, d_k = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_length, self.embed_d)
        
    def forward(self, Q, K, V, mask=None):
        # Apply linear transformations and split heads
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))
        
        # Perform scaled dot-product attention
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Combine heads and apply output transformation
        output = self.W_o(self.combine_heads(attn_output))
        return output

class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

class PositionalEncoding(nn.Module):
    def __init__(self, embed_d, max_seq_length):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_seq_length, embed_d)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_d, 2).float() * -(math.log(10000.0) / embed_d))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
        
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
    
class TokenEmbedding(nn.Module):
    def __init__(self, token_d, embed_d):
        super(TokenEmbedding, self).__init__()
        self.fc = nn.Linear(token_d, embed_d)

    # takes in token and returns embed
    # Batches, n seq, token_d
    def forward(self, x):
        return self.fc(x)
    
class EncoderLayer(nn.Module):
    def __init__(self, embed_d, num_heads, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(embed_d, num_heads)
        self.feed_forward = PositionWiseFeedForward(embed_d, embed_d * 4)
        self.norm1 = nn.LayerNorm(embed_d)
        self.norm2 = nn.LayerNorm(embed_d)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        attn_output = self.self_attn(x, x, x, None)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x
    
class Transformer(nn.Module):
    def __init__(self):
        super(Transformer, self).__init__()
        self.token_d = 22
        self.embed_d = 64
        self.num_heads = 8
        self.num_layers = 6
        self.max_seq_length = self.embed_d
        self.dropout_v = 0.1

        self.dropout = nn.Dropout(self.dropout_v)
        
        self.static_embed = TokenEmbedding(self.token_d, self.embed_d)
        self.positional_embed = PositionalEncoding(self.embed_d, self.max_seq_length)

        self.ctx_embed_layers = nn.ModuleList([EncoderLayer(self.embed_d, self.num_heads, self.dropout_v) for _ in range(self.num_layers)])

        self.value_head = nn.Sequential(
            nn.Linear(self.embed_d * 64, self.embed_d * 4),
            nn.ReLU(),
            nn.Linear(self.embed_d * 4, 1),
        )


    def forward(self, tokens):
        src_embedded = self.dropout(self.positional_embed(self.static_embed(tokens)))

        enc_output = src_embedded
        for enc_layer in self.ctx_embed_layers:
            enc_output = enc_layer(enc_output)

        # board_embed = enc_output.mean(dim=1)
        z = enc_output.flatten(start_dim=1)           # [B, 64*d]

        output = self.value_head(z)

        return output
    
def get_nn_model(fp = "ml/models/best_nn_model.pth"):
    model = NeuralNetwork()

    model.load_state_dict(torch.load(fp))
    model.eval()

    return model

def get_cnn_model(fp = "ml/models/best_cnn_model.pth"):
    model = ConvNeuralNetwork()

    model.load_state_dict(torch.load(fp))
    model.eval()

    return model

def get_transformer_model(fp = "ml/models/best_transformer_model.pth"):
    model = Transformer()

    model.load_state_dict(torch.load(fp))
    model.eval()

    return model