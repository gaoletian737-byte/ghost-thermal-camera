"""Experiment: reproduce the notebook's 22.8 dB. Compare crop size and train/eval output."""
import copy, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, h5py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import metrics, optics
from app.dip import DIPUNet, tv_loss

H5 = r"E:\Users\24317\Desktop\data cube\MASTERL1B_0800205_01_20071105_1943_1951_V02_MI\chunk_01.h5"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(crop, iters=1000, patience=50, lr=1e-3, tau=1e-3, mask="np_global", seed=100):
    t, l, h, w = crop
    with h5py.File(H5, "r") as f:
        X = np.asarray(f["gt_cube"][t:t + h, l:l + w, :], dtype=np.float32)
    if mask == "np_global":
        np.random.seed(seed); Phi = np.random.rand(*X.shape).astype(np.float32)
    else:
        Phi = optics.make_mask(*X.shape, seed)
    Y = np.sum(X * Phi, axis=2)
    Xt = None
    Pt = torch.tensor(Phi).permute(2, 0, 1).unsqueeze(0).to(dev)
    Yt = torch.tensor(Y)[None, None].to(dev)
    torch.manual_seed(0)
    z = Yt.repeat(1, 32, 1, 1); z = z + torch.randn_like(z) * 0.01
    m = DIPUNet(32, 12).to(dev); opt = torch.optim.Adam(m.parameters(), lr=lr); mse = nn.MSELoss()
    best, bw, st, t0 = 1e9, None, 0, time.time()
    for i in range(iters):
        opt.zero_grad(); Xp = m(z)
        loss = mse((Xp * Pt).sum(1, keepdim=True), Yt) + tau * tv_loss(Xp)
        loss.backward(); opt.step(); lv = loss.item()
        if lv < best - 1e-4: best, st, bw = lv, 0, copy.deepcopy(m.state_dict())
        else: st += 1
        if st >= 50 and patience: break
    out = {}
    m.load_state_dict(bw)
    m.eval()
    with torch.no_grad(): Xe = m(z).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return dict(crop=crop, iters=i + 1, sec=round(time.time() - t0, 1),
                psnr=round(metrics.psnr(X, Xe), 2), ssim=round(metrics.ssim(X, Xe), 4))


if __name__ == "__main__":
    print(dev)
    print(run((0, 0, 512, 716)))
    print(run((0, 0, 128, 128)))
