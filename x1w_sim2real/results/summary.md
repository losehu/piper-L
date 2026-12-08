# X1W sim->real comparison (pi05)

- Shared validation set: sim val 160 episodes x 4 frames (12 scenes, rigid + flex bag) and real val 60 episodes x 10 frames.
- combined = mean of the sim and real means. EMA weights, fixed frames and fixed noise for every evaluation.
- Each run is shown at its selected checkpoint: the best stop_metric (E1 by sim, E2/E3/E4/E4b by real normalized action MAE).
- E4: pi05_base trained on sim + real at 50/50 per batch (batch 128 on 8 GPUs = 64 real frames per step, as in E3).
- E4b: same, but sim and real are pooled and sampled uniformly, so each batch holds them at their frame ratio
  (93.2% sim / 6.8% real, about 8.7 real frames per step of 128). E4 upsampled real ~13.6x to reach 50/50.

## Physical units (re-evaluated kept checkpoints, results/physical_eval.jsonl)

Mean absolute error of the sampled 50-step action chunk vs. the demonstration: joints j1..j6 in degrees, gripper
width in mm. "first 10 steps" = the part a robot usually executes before it re-plans.

| run | step | real joint deg | real joint deg, first 10 steps | real gripper mm | sim joint deg | sim joint deg, first 10 | sim gripper mm | combined joint deg |
|---|---|---|---|---|---|---|---|---|
| pi05_base, no training | 0 | 33.17 | 28.62 | 37.47 | 28.45 | 25.15 | 45.31 | 30.81 |
| E1 sim only | 12000 | 20.00 | 4.98 | 16.51 | 2.10 | 0.34 | 0.35 | 11.05 |
| E2 sim -> real FT | 6500 | 6.44 | 2.04 | 3.74 | 3.71 | 0.81 | 4.18 | 5.08 |
| E3 real only | 5500 | 5.99 | 1.88 | 3.86 | 7.71 | 1.27 | 10.21 | 6.85 |
| E4 sim+real co-train 50/50 | 5500 | 6.19 | 1.99 | 3.99 | 2.87 | 0.47 | 0.28 | 4.53 |
| E4b sim+real co-train, data ratio | 7500 | 6.97 | 2.44 | 4.94 | 2.28 | 0.40 | 0.25 | 4.62 |

## Normalized action MAE (same space for all runs; used for the curves and early stopping)

| run | step | real | sim | combined | real, first 10 steps | real flow loss | sim flow loss |
|---|---|---|---|---|---|---|---|
| pi05_base, no training | 0 | 0.4893 | 0.4557 | 0.4725 | 0.4155 | 0.0457 | 0.0399 |
| E1 sim only | 12000 | 0.2771 | 0.0254 | 0.1513 | 0.0856 | 0.0421 | 0.0012 |
| E2 sim -> real FT | 6500 | 0.0860 | 0.0556 | 0.0708 | 0.0275 | 0.0095 | 0.0054 |
| E3 real only | 5500 | 0.0810 | 0.1202 | 0.1006 | 0.0254 | 0.0081 | 0.0167 |
| E4 sim+real co-train 50/50 | 5500 | 0.0836 | 0.0342 | 0.0589 | 0.0268 | 0.0077 | 0.0016 |
| E4b sim+real co-train, data ratio | 7500 | 0.0957 | 0.0272 | 0.0614 | 0.0333 | 0.0072 | 0.0013 |

## Training on real data: how fast E2 and E3 get there

- E2 sim -> real FT: first eval with real normalized MAE <= 0.15 / 0.10 / 0.09 at step 1000 / 2500 / 4000; best 0.0860
- E3 real only: first eval with real normalized MAE <= 0.15 / 0.10 / 0.09 at step 1000 / 2000 / 2500; best 0.0810
- E4 sim+real co-train 50/50: first eval with real normalized MAE <= 0.15 / 0.10 / 0.09 at step 1000 / 2000 / 2500; best 0.0836
- E4b sim+real co-train, data ratio: first eval with real normalized MAE <= 0.15 / 0.10 / 0.09 at step 1500 / 5500 / never; best 0.0957
- E1 sim only stopped early at step 12000: sim/action_mae: best of last 3 evals 0.02545 vs earlier best 0.02573 (< 3% gain)
- E2 sim -> real FT stopped early at step 7000: real/action_mae: best of last 4 evals 0.08604 vs earlier best 0.08688 (< 2% gain)
- E3 real only stopped early at step 5500: real/action_mae: best of last 4 evals 0.08102 vs earlier best 0.08258 (< 2% gain)
- E4 sim+real co-train 50/50 stopped early at step 5500: real/action_mae: best of last 4 evals 0.08361 vs earlier best 0.08492 (< 2% gain)
- E4b sim+real co-train, data ratio stopped early at step 9000: real/action_mae: best of last 4 evals 0.09572 vs earlier best 0.09755; real/flow_loss: best of last 4 evals 0.00711 vs earlier best 0.00713 (all < 2% gain)

## Joint error (deg, 50-step chunk) by validation group

| run | real/forward/basket | real/forward/luban | real/reverse/basket | real/reverse/luban | sim/forward/flex | sim/forward/rigid | sim/reverse/flex | sim/reverse/rigid |
|---|---|---|---|---|---|---|---|---|
| pi05_base, no training | 31.68 | 33.71 | 32.10 | 37.74 | 27.16 | 27.74 | 29.33 | 29.57 |
| E1 sim only | 22.37 | 24.70 | 16.54 | 17.47 | 2.41 | 2.49 | 1.74 | 1.77 |
| E2 sim -> real FT | 7.70 | 5.34 | 6.40 | 5.11 | 4.11 | 4.87 | 2.90 | 2.96 |
| E3 real only | 7.12 | 4.76 | 5.91 | 5.12 | 8.22 | 8.14 | 7.40 | 7.10 |
| E4 sim+real co-train 50/50 | 7.08 | 5.16 | 6.09 | 5.60 | 3.22 | 3.51 | 2.45 | 2.28 |
| E4b sim+real co-train, data ratio | 7.61 | 6.44 | 7.06 | 6.02 | 2.78 | 2.67 | 1.83 | 1.83 |
