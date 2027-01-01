from pathlib import Path

from datagen.data_generator import build_arg_parser
from .manufactured_generator import GeneratorManufactured


def run():
    experiment_dir = Path(__file__).resolve().parent
    args = build_arg_parser().parse_args()
    openfoam_cmd = f'{args.openfoam_dir}/etc/openfoam'

    generator = GeneratorManufactured(experiment_dir / "assets",
                                      openfoam_cmd,
                                      args.openfoam_procs,
                                      meta_only=args.meta_only)
    generator.generate(experiment_dir / args.data_root_dir)


if __name__ == '__main__':
    run()
