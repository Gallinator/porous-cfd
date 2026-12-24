from pathlib import Path
from datagen.data_generator import build_arg_parser
from .abc_generator import AbcGenerator
from .data_preprocess import extract, download_from_gdrive


def run():
    experiment_dir = Path(__file__).resolve().parent
    args = build_arg_parser().parse_args()
    data_root = Path(args.data_root_dir)
    data_root.mkdir(exist_ok=True, parents=True)
    if not args.meta_only:
        download_from_gdrive('1KPM2IvOa8YUUtt7yHfVA551xKat2Mdzx&confirm', 'assets/Abc.tar.gz')
        extract(experiment_dir / 'assets/Abc.tar.gz', experiment_dir / 'assets/meshes/standard')

    openfoam_cmd = f'{args.openfoam_dir}/etc/openfoam'

    generator = AbcGenerator(experiment_dir / 'assets', openfoam_cmd, args.openfoam_procs, 0.5, args.meta_only)
    generator.generate(experiment_dir / args.data_root_dir)


if __name__ == '__main__':
    run()
