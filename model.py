import torch
import torch.nn as nn
from torch.utils.data import TensorDataset , DataLoader, Dataset

device = "cpu"
class GRUforOptiver(nn.Module):
    def __init__(self,input_size, n_stock = 200 ,emb= 16, hidden = 128, layers = 2, dropout = 0.2):
        super().__init__()
        self.emb = nn.Embedding(n_stock, emb)
        self.gru = nn.GRU(input_size + emb, hidden_size=hidden , num_layers=layers,dropout=dropout,device=device,batch_first=True)
        self.fc =  nn.Linear(hidden,1)
    def forward(self, x, sid): 

        e = self.emb(sid)[:,None,:].expand(-1,55 , -1)
        input_x = torch.cat([x,e] , -1)
        out, _ = self.gru(input_x)
        
        return self.fc(out).squeeze(-1)
        