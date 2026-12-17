"""Random Forest, XGBoost and LSTM. All predict next-day log return; price = prev_close * exp(pred)."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from .data import FEATURES

SEED = 42
SEQ_LEN = 20


def to_price(prev_close, logret):
    return np.asarray(prev_close) * np.exp(logret)


def random_forest(train, test):
    m = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=20,
                              random_state=SEED, n_jobs=1)
    m.fit(train[FEATURES], train["target_logret"])
    return to_price(test["prev_close"], m.predict(test[FEATURES]))


def xgboost(train, test):
    m = XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
                     colsample_bytree=0.8, min_child_weight=20, random_state=SEED, n_jobs=1)
    m.fit(train[FEATURES], train["target_logret"])
    return to_price(test["prev_close"], m.predict(test[FEATURES]))


class LSTMNet(nn.Module):
    def __init__(self, n_feat, hidden=32):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.out(self.drop(o[:, -1])).squeeze(-1)


def _sequences(X, y, start, end):
    """Samples for rows start..end-1; each uses the SEQ_LEN rows ending at that row (past only)."""
    idx = np.arange(max(start, SEQ_LEN - 1), end)
    xs = np.stack([X[i - SEQ_LEN + 1:i + 1] for i in idx])
    return torch.tensor(xs, dtype=torch.float32), torch.tensor(y[idx], dtype=torch.float32)


def lstm(train, test, n_val, epochs=60, patience=8):
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    n_tr = len(train) - n_val                       # validation = last part of the TRAINING period
    # scalers are fit on the proper training part only (not validation, not test)
    xs = StandardScaler().fit(train[FEATURES].values[:n_tr])
    ys = StandardScaler().fit(train[["target_logret"]].values[:n_tr])
    X_all = xs.transform(np.vstack([train[FEATURES].values, test[FEATURES].values]))
    y_all = ys.transform(np.concatenate([train["target_logret"].values, test["target_logret"].values])[:, None])[:, 0]
    n_train_total = len(train)

    Xtr, ytr = _sequences(X_all, y_all, 0, n_tr)
    Xva, yva = _sequences(X_all, y_all, n_tr, n_train_total)
    Xte, _ = _sequences(X_all, y_all, n_train_total, len(X_all))   # early test windows reach back into train: past data only

    net = LSTMNet(len(FEATURES))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    g = torch.Generator().manual_seed(SEED)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)    # shuffling training minibatches only (not the time series split)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad(); loss_fn(net(Xtr[b]), ytr[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_fn(net(Xva), yva).item()
        if vl < best - 1e-6:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad():
        p = net(Xte).numpy()
    logret = ys.inverse_transform(p[:, None])[:, 0]
    info = {"epochs_run": ep + 1, "best_val_mse_scaled": best}
    return to_price(test["prev_close"], logret), info
