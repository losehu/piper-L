"""Check that the SDK JSON tokenizer matches the training tokenizer for the sample prompts."""
import argparse
import json
from pathlib import Path

import numpy as np

from s600.serve import recorded_observations
from s600.settings import DEFAULT_CONFIG, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config = load(args.config)
    bundle = config['model_dir']

    import sentencepiece
    from tokenizers import Tokenizer

    original = sentencepiece.SentencePieceProcessor(model_file=str(bundle / 'tokenizer.model'))
    runtime = Tokenizer.from_file(str(bundle / 'tokenizer.json'))
    stats = json.loads((bundle / 'norm_stats.json').read_text())['norm_stats']['state']
    lower, upper = (np.asarray(stats[key]) for key in ('q01', 'q99'))
    for sample in recorded_observations(config):
        state = (sample['state'] - lower) / (upper - lower + 1e-6) * 2 - 1
        bins = np.digitize(state, np.linspace(-1, 1, 257)[:-1]) - 1
        prompt = f"Task: {sample['prompt']}, State: {' '.join(map(str, bins))};\nAction: "
        if [2, *runtime.encode(prompt, add_special_tokens=False).ids] != original.encode(prompt, add_bos=True):
            raise RuntimeError('Runtime and original tokenizer IDs differ for a recorded task')
    print('Both recorded task prompts match the training tokenizer')


if __name__ == '__main__':
    main()
