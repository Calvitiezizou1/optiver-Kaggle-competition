

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset , DataLoader, Dataset
import pandas as pd
import matplotlib.pyplot as plt
import gc
import os
import time
import warnings
from itertools import combinations
from warnings import simplefilter
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, TimeSeriesSplit
import time
from numba import njit, prange

from model import GRUforOptiver
from seq_RGU import seq_generator

print("import du csv")
df = pd.read_csv("/Users/martin/Desktop/BUREAU/PROJETs/Kaggle_jane_street/optiver-trading-at-the-close/train.csv")
df = df.dropna(subset=["target"])
df.reset_index(drop=True, inplace=True)

generator = seq_generator(df=df)
print("Generation du dataset \n ")
df_train_gru = generator.reduce_memory(generator.generate_all_features(generator.df_train, time_diff=False))
df_valid_gru = generator.reduce_memory(generator.generate_all_features(generator.df_valid, time_diff=False))

S= 55
EXCLUDE = ["stock_id", "seconds_in_bucket", "stock_weights", "weights_wap","target"]
FEATS = [c for c in df_train_gru.columns if c not in EXCLUDE]
print("Calcul mu et std")
mu, sd = df_train_gru[FEATS].mean(), df_train_gru[FEATS].std()+ 1e-6

def to_seq(df): 

    # convetion for Pytorch

    df = df.sort_values(["stock_id", "date_id", "seconds_in_bucket"])

    cnt = df.groupby(["stock_id", "date_id"])["seconds_in_bucket"].transform("size")
    df = df[cnt == S]

    # X = df_train_gru.groupby(["stock_id","date_id"]).filter(lambda x: len(x) == S)

    X   = df[FEATS].to_numpy(np.float32)                 # (N*S, F) PLAT, une seule copie
    y   = df["target"].to_numpy(np.float32)              # (N*S,)   PLAT
    sid = df["stock_id"].to_numpy()[::S].astype(np.int64)  # (N,)
    del df; gc.collect()

    X -= mu.to_numpy(np.float32)                         # en place (mu, sd = Series pandas)
    X /= sd.to_numpy(np.float32)
    np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(X, -10, 10, out=X)

    return X, sid, y

Xtr, Str, Ytr = to_seq(df_train_gru)
Xval, Sval, Yval = to_seq(df_valid_gru)

class DsSeq(Dataset):
    def __init__(self,X ,sid, y ,S = 55):
        super().__init__()
        self.X, self.sid, self.y, self.S = X , sid, y, S
    def __len__(self):
        return len(self.sid)
    def  __getitem__(self, idx):
        a , b = idx*self.S , (idx+1)*self.S
        return self.X[a:b], self.sid[idx], self.y[a:b]

dl_tr = DataLoader(DsSeq(Xtr.astype(np.float32), Str.astype(np.float32), Ytr.astype(np.float32)), batch_size=16, shuffle=True)
dl_va = DataLoader(DsSeq(Xval.astype(np.float32), Sval.astype(np.float32), Yval.astype(np.float32)), batch_size=16)
del df_train_gru, df_valid_gru; gc.collect()
print(" Dataloader generé, entrainemeent du model")
#


## TRAINING 
device = "cpu"
model = GRUforOptiver(input_size=len(FEATS)).to(device)
epoch = 20
early_stop = False
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001)

loss_fn = nn.L1Loss() 
print("debut entrainement")
for e in range(epoch):
    model.train()
    if early_stop:
        pass
    tr =[]
    for x, s, y in dl_tr:
        optimizer.zero_grad()
        loss = loss_fn(model(x,s) , y)
        loss.backward()
        optimizer.step()
        tr.append(loss.item())
    mae_tr = sum(tr)/len(tr)
    model.eval()
    val=[]
    with torch.no_grad():
        for x,s,y in dl_va:
            x, s, y = x.to(device), s.to(device), y.to(device)
            val.append(loss_fn(model(x, s), y).item())
    mae = sum(val) / len(val)
    print(f"epoch : {e} , train : {mae_tr} , val : {mae}")