"""Assemble or verify a complete board model bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


ROLES = {'visual': '_vision_', 'lm': '_language_', 'action': '_action_ah_50_'}
TOKENIZERS = ('tokenizer.json', 'tokenizer_config.json')


def model_files(directory):
    files = list(directory.glob('*.hbm'))
    models = {}
    for role, marker in ROLES.items():
        matches = [path.name for path in files if path.name.startswith('model_002000_') and marker in path.name and path.stat().st_size]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one nonempty {role} HBM, got {matches}')
        models[role] = matches[0]
    return models


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def expected_names(directory):
    return {*model_files(directory).values(), *TOKENIZERS, 'tokenizer.model', 'norm_stats.json',
            'runtime.json', 'basket_samples.npz'}


def assemble(work, tokenizers, output):
    if output.exists():
        raise FileExistsError(output)
    compiled = work / 'compile_performance'
    models = model_files(compiled)
    runtime = json.loads((work / 'runtime_basket_template.json').read_text())
    runtime['model'].update(model_runner=models, work_path='.', norm_stats_path='./norm_stats.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pi05-hbm-', dir=output.parent) as temp:
        incoming = Path(temp) / 'model'
        incoming.mkdir()
        for name in models.values():
            shutil.copy2(compiled / name, incoming / name)
        for name in TOKENIZERS:
            shutil.copy2(tokenizers / name, incoming / name)
        shutil.copy2(work / 'model_002000/tokenizer.model', incoming / 'tokenizer.model')
        for name in ('norm_stats.json', 'basket_samples.npz'):
            shutil.copy2(work / name, incoming / name)
        (incoming / 'runtime.json').write_text(json.dumps(runtime, indent=2) + '\n')
        manifest = {name: checksum(incoming / name) for name in sorted(expected_names(incoming))}
        (incoming / 'sha256.json').write_text(json.dumps(manifest, indent=2) + '\n')
        incoming.rename(output)
    print(output)


def verify(directory):
    manifest = json.loads((directory / 'sha256.json').read_text())
    if set(manifest) != expected_names(directory):
        raise ValueError('Unexpected or missing bundle files in the checksum manifest')
    runtime = json.loads((directory / 'runtime.json').read_text())
    if runtime['model']['model_runner'] != model_files(directory):
        raise ValueError('The runtime model filenames do not match the bundle')
    for name, digest in manifest.items():
        if checksum(directory / name) != digest:
            raise ValueError(f'SHA-256 mismatch for {name}')
    print(f'All files verified in {directory}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    pack = commands.add_parser('assemble')
    for name in ('work', 'tokenizers', 'output'):
        pack.add_argument(name, type=Path)
    check = commands.add_parser('verify')
    check.add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.command == 'assemble':
        assemble(args.work, args.tokenizers, args.output)
    else:
        verify(args.directory)


if __name__ == '__main__':
    main()
