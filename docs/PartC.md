# Part C | Xiao Wang (xw3119)
Follow README.md to integrate with the base model.
Use the repository requirements plus PyTorch CPU. Run from the root.

    python -m pytest -q tests/test_linear_attention.py
    python benchmark_linear.py --out rerun.csv
    python benchmark_linear.py --shape path/to/watertight.obj --out mesh.csv

The supplied results.csv uses the default torus command, torch 2.15.0+cpu.
Each row uses one feature seed. Timing is per 2048 queries. Delta columns compare
against exact shared-basis predictions. SDF columns compare against labels.


## Part D integration
Use the constructor and training loop in benchmark_linear.py. The original
train.py still instantiates Part A. After training, use:

    net.eval()
    cache = net.prepare(m=128, seed=0)
    with torch.no_grad():
        exact = net(points)
        fast = net.predict_cached(points, cache)

Use points of shape (N,3) on the model device. Rebuild after training,
loading weights or changing dtype/device. Never call prepare inside the
query loop. This variant replaces the residual network, so retrain it.
For full model comparisons train Part A separately on identical data.
No Part B dependency. Change select_anchors method after merging Part B.
