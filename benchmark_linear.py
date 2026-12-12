"""CPU benchmark. Exact and approximate use identical learned parameters."""
import argparse
import csv
from statistics import median
from time import perf_counter
import numpy as np
import torch
from moe_sdf import ModelConfig, load_shape, select_anchors, compute_loss
from moe_sdf.linear_attention import LinearMoESDF


def ms(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(31):
        start = perf_counter()
        fn()
        times.append(1000*(perf_counter()-start))
    return median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shape', default='torus')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--sigma', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--out', default='results.csv')
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load_shape(args.shape, seed=args.seed)
    test = load_shape(args.shape, seed=args.seed+10000)
    idx = np.random.default_rng(args.seed).choice(len(test.volume_points), 2048, replace=False)
    x = torch.tensor(test.volume_points[idx]).float()
    y = torch.tensor(test.volume_sdf[idx]).float()
    with open(args.out, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow('K m seed prep_ms exact_ms cached_ms speedup delta_MAE delta_RMSE exact_SDF_MAE cached_SDF_MAE'.split())
        for K in [64,128,256,512,1024]:
            torch.manual_seed(args.seed)
            rng = np.random.default_rng(args.seed)
            p,n = select_anchors(data.surface_points,data.surface_normals,K,seed=args.seed)
            net = LinearMoESDF(p,n,ModelConfig(modulation='gaussian_shared',sigma_init=args.sigma))
            opt = torch.optim.Adam(net.parameters(),lr=0.001)
            for _ in range(args.steps):
                opt.zero_grad()
                loss,_ = compute_loss(net,data.batch(64,128,rng))
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                exact = net(x)
                t = ms(lambda: net(x))
                for m in [32,64,128,256,512]:
                    for seed in range(3):
                        prep = ms(lambda: net.prepare(m,seed))
                        cache = net.prepare(m,seed)
                        pred = net.predict_cached(x,cache)
                        c = ms(lambda: net.predict_cached(x,cache))
                        delta = pred-exact
                        writer.writerow([K,m,seed,prep,t,c,t/c,delta.abs().mean().item(),
                                         delta.square().mean().sqrt().item(),
                                         (exact-y).abs().mean().item(),(pred-y).abs().mean().item()])
                file.flush()


if __name__ == '__main__':
    main()
