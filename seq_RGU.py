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

is_offline = False
is_train = True
is_infer = True
max_lookback = np.nan
split_day = 435
S = 55

class seq_generator:
    def __init__(self,df):
        self.weights = [
            0.004, 0.001, 0.002, 0.006, 0.004, 0.004, 0.002, 0.006, 0.006, 0.002, 0.002, 0.008,
            0.006, 0.002, 0.008, 0.006, 0.002, 0.006, 0.004, 0.002, 0.004, 0.001, 0.006, 0.004,
            0.002, 0.002, 0.004, 0.002, 0.004, 0.004, 0.001, 0.001, 0.002, 0.002, 0.006, 0.004,
            0.004, 0.004, 0.006, 0.002, 0.002, 0.04 , 0.002, 0.002, 0.004, 0.04 , 0.002, 0.001,
            0.006, 0.004, 0.004, 0.006, 0.001, 0.004, 0.004, 0.002, 0.006, 0.004, 0.006, 0.004,
            0.006, 0.004, 0.002, 0.001, 0.002, 0.004, 0.002, 0.008, 0.004, 0.004, 0.002, 0.004,
            0.006, 0.002, 0.004, 0.004, 0.002, 0.004, 0.004, 0.004, 0.001, 0.002, 0.002, 0.008,
            0.02 , 0.004, 0.006, 0.002, 0.02 , 0.002, 0.002, 0.006, 0.004, 0.002, 0.001, 0.02,
            0.006, 0.001, 0.002, 0.004, 0.001, 0.002, 0.006, 0.006, 0.004, 0.006, 0.001, 0.002,
            0.004, 0.006, 0.006, 0.001, 0.04 , 0.006, 0.002, 0.004, 0.002, 0.002, 0.006, 0.002,
            0.002, 0.004, 0.006, 0.006, 0.002, 0.002, 0.008, 0.006, 0.004, 0.002, 0.006, 0.002,
            0.004, 0.006, 0.002, 0.004, 0.001, 0.004, 0.002, 0.004, 0.008, 0.006, 0.008, 0.002,
            0.004, 0.002, 0.001, 0.004, 0.004, 0.004, 0.006, 0.008, 0.004, 0.001, 0.001, 0.002,
            0.006, 0.004, 0.001, 0.002, 0.006, 0.004, 0.006, 0.008, 0.002, 0.002, 0.004, 0.002,
            0.04 , 0.002, 0.002, 0.004, 0.002, 0.002, 0.006, 0.02 , 0.004, 0.002, 0.006, 0.02,
            0.001, 0.002, 0.006, 0.004, 0.006, 0.004, 0.004, 0.004, 0.004, 0.002, 0.004, 0.04,
            0.002, 0.008, 0.002, 0.004, 0.001, 0.004, 0.006, 0.004,
        ]

        self.weights = {int(k):v for k,v in enumerate(self.weights)}      
        
        self.features = [
            "imbalance_size",
            "imbalance_buy_sell_flag",
            "matched_size",
            "reference_price",
            "far_price",
            "near_price",
            "bid_price",
            "ask_price",
            "bid_size",
            "ask_size",
            "wap",
            "seconds_in_bucket",
        ]


        date_threshold = 435

        self.df_train = df[df["date_id"] <= date_threshold]
        self.df_valid = df[df["date_id"] > date_threshold]
        self.df_train_target = self.df_train["target"]
        self.global_stock_id_feats = {
            "median_size": self.df_train.groupby("stock_id")["bid_size"].median() + self.df_train.groupby("stock_id")["ask_size"].median(),
            "std_size": self.df_train.groupby("stock_id")["bid_size"].std() + self.df_train.groupby("stock_id")["ask_size"].std(),
            "ptp_size": self.df_train.groupby("stock_id")["bid_size"].max() - self.df_train.groupby("stock_id")["bid_size"].min(),
            "median_price": self.df_train.groupby("stock_id")["bid_price"].median() + self.df_train.groupby("stock_id")["ask_price"].median(),
            "std_price": self.df_train.groupby("stock_id")["bid_price"].std() + self.df_train.groupby("stock_id")["ask_price"].std(),
            "ptp_price": self.df_train.groupby("stock_id")["bid_price"].max() - self.df_train.groupby("stock_id")["ask_price"].min(),
        }

    @staticmethod
    @njit(parallel=True)
    def _compute_triplet_imbalance( df_values, comb_indices) : 
        """
        df_values : Price une in the data (numpy)
        comb_indices : combinaisons possible des indice e.g : [(1,2,3) , (2,3,5) ..... ] combinaison de 3 indices seulement car tiplet imbalence
        """
        num_rows = df_values.shape[0]
        num_combinations = len(comb_indices)
        imbalance_features = np.empty((num_rows,  num_combinations))
        for i in range(num_combinations):
            a, b, c = comb_indices[i]
            for j in range(num_rows): 
                max_val = max(df_values[j,a] , df_values[j,b] , df_values[j,c])
                min_val = min(df_values[j,a] , df_values[j,b] , df_values[j,c])
                mid_val = df_values[j,a] + df_values[j,b] + df_values[j,c] - max_val - min_val
                if mid_val == min_val:
                    imbalance_features[j,i] = np.nan
                else : 
                    imbalance_features[j,i] = (max_val - mid_val) /(mid_val-min_val)
        return imbalance_features
    
    @staticmethod
    def tiplet_imb(price, df) : 

        df_values = df[price].values
        
        comb_idx =  [(price.index(a), price.index(b), price.index(c)) for a, b, c in combinations(price, 3)]

        features = seq_generator._compute_triplet_imbalance(df_values=df_values, comb_indices=comb_idx)
        columns = [f"{a}_{b}_{c}_imb2" for a, b, c in combinations(price, 3)]
        features = pd.DataFrame(features, columns=columns)

        return features
    

    def imbalance_features_GRU(self, df, time_diff):
        prices = ["reference_price", "far_price", "near_price", "ask_price", "bid_price", "wap"]
        sizes = ["matched_size", "bid_size", "ask_size", "imbalance_size"]

        # V1
        df["volume"] = df.eval("ask_size + bid_size")
        df["mid_price"] = df.eval("(ask_price + bid_price) / 2")
        df["liquidity_imbalance"] = df.eval("(bid_size-ask_size)/(bid_size+ask_size)")
        df["matched_imbalance"] = df.eval("(imbalance_size-matched_size)/(matched_size+imbalance_size)")
        df["size_imbalance"] = df.eval("bid_size / ask_size")
        df["signed_imbalance"] = df["imbalance_size"]*df["imbalance_buy_sell_flag"]

        # double imbalance
        for c in combinations(prices, 2):
            df[f"{c[0]}_{c[1]}_imb"] = df.eval(f"({c[0]} - {c[1]})/({c[0]} + {c[1]})")

        for c in [["reference_price","ask_price", "bid_price", "wap"], sizes] :
            triplet_feats = seq_generator.tiplet_imb(c, df)
            df[triplet_feats.columns] = triplet_feats.values

        # features avec du momentum etc
        df["stock_weights"] = df["stock_id"].map(self.weights)
        df["weights_wap"] =  df["stock_weights"]*df["wap"]
        df["wap_momentum"] = df.groupby('stock_id')['weights_wap'].pct_change(periods= 6)
        df["imbalance_moomentum"] = df.groupby('stock_id')['imbalance_size'].diff() / df['matched_size']
        df["price_spread"] =df["ask_price"] - df["bid_price"]
        df["spread_intensity"]  = df.groupby('stock_id')["price_spread"].diff()
        df['price_pressure'] = df['imbalance_size'] * (df['ask_price'] - df['bid_price'])
        df['market_urgency'] = df['price_spread'] * df['liquidity_imbalance']
        df['depth_pressure'] = (df['ask_size'] - df['bid_size']) * (df['far_price'] - df['near_price'])
        df['spread_depth_ratio'] = (df['ask_price'] - df['bid_price']) / (df['bid_size'] + df['ask_size'])
        df['mid_price_movement'] = df.groupby('stock_id')['mid_price'].diff(periods=5).apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        df['micro_price'] = ((df['bid_price'] * df['ask_size']) + (df['ask_price'] * df['bid_size'])) / (df['bid_size'] + df['ask_size'])
        df['relative_spread'] = (df['ask_price'] - df['bid_price']) / df['wap']
        
        for col in ['matched_size', 'imbalance_size', 'reference_price', 'imbalance_buy_sell_flag']:
            for window in [1, 2, 3, 5, 10]:
                df[f"{col}_shift_{window}"] = df.groupby('stock_id')[col].shift(window)
                df[f"{col}_ret_{window}"] = df.groupby('stock_id')[col].pct_change(window)

        if time_diff :
            for col in ['ask_price', 'bid_price', 'ask_size', 'bid_size',
                        'wap', 'near_price', 'far_price']:
                for window in [1, 2, 3, 5, 10]:
                    df[f"{col}_diff_{window}"] = df.groupby("stock_id")[col].diff(window)

        return df.replace([np.inf, -np.inf] , 0)

    def other_features(self,df):
        df["dow"] = df["date_id"] % 5
        df["dom"] = df["date_id"] % 20
        df["seconds"] = df["seconds_in_bucket"] % 60
        df["minute"] = df["seconds_in_bucket"] // 60
        df["t"] = df["seconds_in_bucket"]/540

        for key, value in self.global_stock_id_feats.items():
            df[f"global_{key}"] = df["stock_id"].map(value.to_dict())
        return df

    def generate_all_features(self,df,time_diff= False):
        cols = [c for c in df.columns if c not in ["row_id", "time_id"]]
        df = df[cols]
        df = self.imbalance_features_GRU(df, time_diff=time_diff)
        df = self.other_features(df)
        gc.collect()
        # feature_name = [i for i in df.columns if i not in ["row_id", "target", "time_id", "date_id"]]        
        return df
    
    def reduce_memory(self, df):

        for col in df.columns :
            col_type = df[col].dtype
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] =="int":
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max: 
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max: 
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max: 
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max: 
                    df[col] = df[col].astype(np.int64)
            else: 
                if c_min > np.finfo(np.float16).min and c_max <np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                else :
                    df[col] = df[col].astype(np.float32)
        return df                       


