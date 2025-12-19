import os
from time import time

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.dataset import Dataset
from data.preprocess import getData
from model.fftdr import FFTDR
from utils.earlystop import EarlyStop
from utils.evaluate import evaluate


class Exp:
    def __init__(self, config):
        self.__dict__.update(config)
        self._get_data()
        self._get_model()

        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)

    def _get_data(self):
        data = getData(
            path=self.data_dir,
            dataset=self.dataset,
            period=self.period,
            train_rate=self.train_rate
        )

        self.feature_num = data['train_data'].shape[1]
        self.time_num = data['train_time'].shape[1]
        print('\ndata shape: ')
        for k, v in data.items():
            print(k, ': ', v.shape)

        self.train_set = Dataset(
            data=data['train_data'],
            time=data['train_time'],
            stable=data['train_stable'],
            label=data['train_label'],
            window_size=self.window_size
        )
        self.valid_set = Dataset(
            data=data['valid_data'],
            time=data['valid_time'],
            stable=data['valid_stable'],
            label=data['valid_label'],
            window_size=self.window_size
        )
        self.init_set = Dataset(
            data=data['init_data'],
            time=data['init_time'],
            stable=data['init_stable'],
            label=data['init_label'],
            window_size=self.window_size
        )
        self.test_set = Dataset(
            data=data['test_data'],
            time=data['test_time'],
            stable=data['test_stable'],
            label=data['test_label'],
            window_size=self.window_size
        )

        self.train_loader = DataLoader(self.train_set, batch_size=self.batch_size, shuffle=True, drop_last=False)
        self.valid_loader = DataLoader(self.valid_set, batch_size=self.batch_size, shuffle=False, drop_last=False)
        self.init_loader = DataLoader(self.init_set, batch_size=self.batch_size, shuffle=False, drop_last=False)
        self.test_loader = DataLoader(self.test_set, batch_size=self.batch_size, shuffle=False, drop_last=False)

    def _get_model(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print('\ndevice:', self.device)

        self.model = FFTDR(
            time_steps=self.time_steps,
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            window_size=self.window_size,
            model_dim=self.model_dim,
            ff_dim=self.ff_dim,
            atten_dim=self.atten_dim,
            feature_num=self.feature_num,
            time_num=self.time_num,
            block_num=self.block_num,
            head_num=self.head_num,
            dropout=self.dropout,
            device=self.device,
            d=self.d,
            t=self.t
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        self.early_stopping = EarlyStop(patience=self.patience, path=self.model_dir + self.dataset + '_model.pkl')
        self.criterion = nn.MSELoss(reduction='mean')



    def _process_one_batch(self, batch_data, batch_time, batch_stable, train):
        batch_data = batch_data.float().to(self.device)
        batch_time = batch_time.float().to(self.device)
        batch_stable = batch_stable.float().to(self.device)

        if train:
            stable, _, recon = self.model(batch_data, batch_time, self.p)
            loss = 0.5 * self.criterion(stable, batch_stable) + \
                   0.5 * self.criterion(recon, batch_data)
            return loss
        else:
            stable, trend, recon = self.model(batch_data, batch_time, 0.00)
            return stable, trend, recon
        

    def train(self):
        for e in range(self.epochs):
            start = time()

            self.model.train()
            train_loss = []
            for (batch_data, batch_time, batch_stable, _) in tqdm(self.train_loader):
                self.optimizer.zero_grad()
                loss = self._process_one_batch(batch_data, batch_time, batch_stable, train=True)
                train_loss.append(loss.item())
                loss.backward()
                self.optimizer.step()

            with torch.no_grad():
                self.model.eval()
                valid_loss = []
                for (batch_data, batch_time, batch_stable, _) in tqdm(self.valid_loader):
                    loss = self._process_one_batch(batch_data, batch_time, batch_stable, train=True)
                    valid_loss.append(loss.item())

            train_loss, valid_loss = np.average(train_loss), np.average(valid_loss)
            end = time()
            print(f'Epoch: {e} || Train Loss: {train_loss:.6f} Valid Loss: {valid_loss:.6f} || Cost: {end - start:.4f}')

            self.early_stopping(valid_loss, self.model)
            if self.early_stopping.early_stop:
                break

        self.model.load_state_dict(torch.load(self.model_dir + self.dataset + '_model.pkl'))

    def test(self, itr: int):
        self.model.load_state_dict(torch.load(self.model_dir + self.dataset + '_model.pkl'))

        with torch.no_grad():
            self.model.eval()
            init_src, init_rec = [], []
            for (batch_data, batch_time, batch_stable, batch_label) in tqdm(self.init_loader):
                _, _, recon = self._process_one_batch(batch_data, batch_time, batch_stable, train=False)
                init_src.append(batch_data.detach().cpu().numpy()[:, -1, :])
                init_rec.append(recon.detach().cpu().numpy()[:, -1, :])

            test_label, test_src, test_rec, test_stable, test_trend = [], [], [], [], []
            for (batch_data, batch_time, batch_stable, batch_label) in tqdm(self.test_loader):
                stable, trend, recon = self._process_one_batch(batch_data, batch_time, batch_stable, train=False)
                test_stable.append(stable.detach().cpu().numpy()[:, -1, :])
                test_trend.append(trend.detach().cpu().numpy()[:, -1, :])
                test_label.append(batch_label.detach().cpu().numpy()[:, -1, :])
                test_src.append(batch_data.detach().cpu().numpy()[:, -1, :])
                test_rec.append(recon.detach().cpu().numpy()[:, -1, :])

        init_src = np.concatenate(init_src, axis=0)
        init_rec = np.concatenate(init_rec, axis=0)
        init_mse = (init_src - init_rec) ** 2

        test_label = np.concatenate(test_label, axis=0)
        test_src = np.concatenate(test_src, axis=0)
        test_rec = np.concatenate(test_rec, axis=0)
        test_stable = np.concatenate(test_stable, axis=0)
        test_trend = np.concatenate(test_trend, axis=0)
        test_mse = (test_src - test_rec) ** 2

        init_score = np.mean(init_mse, axis=-1, keepdims=True)
        test_score = np.mean(test_mse, axis=-1, keepdims=True)

        res = evaluate(init_score.reshape(-1), test_score.reshape(-1), test_label.reshape(-1), q=self.q)
        print("\n=============== " + self.dataset + " ===============")
        print(f"P: {res['precision']:.4f} || R: {res['recall']:.4f} || F1: {res['f1_score']:.4f}")
        print("=============== " + self.dataset + " ===============\n")

        self._visualize_results(
            test_data=test_src,
            test_recon=test_rec,
            test_labels=test_label,
            res=res,
            feature_idx=0,  
            itr=itr
        )

        self._visualize_components(
            test_stable=test_stable,
            test_trend=test_trend,
            test_recon=test_rec,
            res=res,
            feature_idx=0,
            itr=itr
        )
        

    def _visualize_results(self, test_data, test_recon, test_labels, res,feature_idx=0, itr=0):

        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(15, 8))
        
        plt.plot(test_data[:, feature_idx], 'b-', label='Original Data')
        plt.plot(test_recon[:, feature_idx], 'g-', alpha=0.6, label='Reconstructed')
        
        anomalies = np.where(test_labels == 1)[0]
        last_drawn_x = -float('inf')
        min_interval = 50
        thinned_pred_anomalies = []
        # Only process anomalies that would be in the plot view and respect the interval
        for anom_x in [x for x in anomalies]:
            if anom_x - last_drawn_x >= min_interval:
                thinned_pred_anomalies.append(anom_x)
                last_drawn_x = anom_x
        anomalies = np.array(thinned_pred_anomalies)


        plt.scatter(anomalies, test_data[anomalies, feature_idx], 
                   color='red', marker='x', s=100, label='True Anomalies')
        
        pred_anomalies_all = np.where(res['test_pred'] == 1)[0]
        
        
        thinned_pred_anomalies = []
        # Only process anomalies that would be in the plot view and respect the interval
        for anom_x in [x for x in pred_anomalies_all]:
            
            if anom_x in anomalies:
                thinned_pred_anomalies.append(anom_x)
        pred_anomalies = np.array(thinned_pred_anomalies, dtype=int)


        plt.scatter(pred_anomalies, test_data[pred_anomalies, feature_idx],
                   edgecolors='orange', facecolors='none', s=100, label='Predicted Anomalies')
        
        plt.title('Anomaly Detection Results Comparison')
        plt.xlabel('Time Steps')
        plt.ylabel('Feature Values')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        # plt.xlim(3000, 5000)
        os.makedirs('./results/figures', exist_ok=True)
        plt.savefig(f'./results/figures/{self.dataset}_{itr}_result.png')
        plt.close()

    def _visualize_components(self, test_stable, test_trend, test_recon, res, feature_idx=0, itr=0):
        """可视化stable, trend, recon三者
        Args:
            test_stable: stable component
            test_trend: trend component
            test_recon: reconstructed data
            res: a dictionary containing anomaly detection results
            feature_idx: feature index to display
            itr: iteration number
        """
        import matplotlib.pyplot as plt

        plt.figure(figsize=(15, 8))
        
        plt.plot(test_stable[:, feature_idx], 'c-', label='Stable Component')
        plt.plot(test_trend[:, feature_idx], 'm-', label='Trend Component')
        plt.plot(test_recon[:, feature_idx], 'y-', label='Reconstructed Data')

        

        plt.legend()
        plt.title(f'Components Visualization (feature {feature_idx}) - Itr {itr}')
        # plt.xlim(0, 500)
        plt.savefig(f'./img/{self.dataset}_components_itr{itr}_feature{feature_idx}.png')
        plt.close()