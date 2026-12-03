"""Convert the π0.5 basket Orbax checkpoint to BF16 OpenPI SafeTensors."""
import argparse
import importlib.util
from pathlib import Path

from s600.settings import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    checkpoint, output = args.checkpoint.resolve(), args.output.resolve()
    if not (checkpoint / 'params').is_dir():
        raise ValueError('Pass a checkpoint directory containing the Orbax params directory')
    if output.exists():
        raise FileExistsError(output)

    from openpi.models.pi0_config import Pi0Config

    file = ROOT / 'vendor/openpi/examples/convert_jax_model_to_pytorch.py'
    spec = importlib.util.spec_from_file_location('piper_openpi_conversion', file)
    converter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(converter)
    converter.convert_pi0_checkpoint(str(checkpoint), 'bfloat16', str(output),
                                     Pi0Config(pi05=True, action_dim=32, action_horizon=50))


if __name__ == '__main__':
    main()
