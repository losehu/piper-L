"""Check the SFT data loader RLinf will use: real demonstrations, our transforms, the checkpoint's norm stats."""
import dataclasses
import sys

sys.path.insert(0, "/data/nvme0/lingfang/rlco_x1w_20261206/RLinf")
import openpi.training.data_loader as _data  # noqa: E402
from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config  # noqa: E402

MODEL = "/data/nvme0/lingfang/x1w_sim2real_pi05_20261203/export/pt_e4ck_5000"
# norm_stats_path pins the checkpoint's own stats: when repo_id is overridden (as the actor worker does from
# actor.sft_data_path) get_openpi_config otherwise rewrites asset_id to the config's repo_id and finds nothing.
NORM = MODEL + "/assets/shared_sim_real"


def main():
    cfg = get_openpi_config("pi05_x1w_sim_real_co_training", model_path=MODEL,
                            repo_id="local/x1w_train_real", data_kwargs={"norm_stats_path": NORM})
    print("repo_id:", cfg.data.repo_id, "| assets:", cfg.data.assets, "| batch", cfg.batch_size)
    cfg = dataclasses.replace(cfg, num_workers=0)   # workers would re-import this module under spawn
    loader = _data.create_data_loader(cfg, framework="pytorch", shuffle=True)
    obs, actions = next(iter(loader))
    print("actions:", tuple(actions.shape), actions.dtype,
          f"range [{float(actions.min()):.3f}, {float(actions.max()):.3f}]")
    d = obs.to_dict() if hasattr(obs, "to_dict") else dict(obs)
    for k, v in sorted(d.items()):
        if isinstance(v, dict):
            for kk, vv in sorted(v.items()):
                print(f"  {k}/{kk}: {tuple(vv.shape)} {vv.dtype}")
        elif v is not None and hasattr(v, "shape"):
            print(f"  {k}: {tuple(v.shape)} {v.dtype}")
    assert actions.shape[1:] == (50, 32), actions.shape
    assert float(actions.abs().max()) <= 1.5, "normalized actions should be ~[-1,1]"
    print("\nSFT loader OK: real demonstrations, 50-step chunks, normalized with the checkpoint's own stats")


if __name__ == "__main__":
    main()
