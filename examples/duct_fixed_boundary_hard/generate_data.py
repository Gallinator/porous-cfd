from pathlib import Path

from datagen.data_generator import build_arg_parser
from .generator_2d_fixed import Generator2DFixedHard


def run():
    experiment_dir = Path(__file__).resolve().parent
    args = build_arg_parser().parse_args()
    openfoam_cmd = f'{args.openfoam_dir}/etc/openfoam'

    generator = Generator2DFixedHard(experiment_dir / 'assets', openfoam_cmd, args.openfoam_procs, 0.5, args.meta_only)
    generator.generate(experiment_dir / args.data_root_dir)


if __name__ == '__main__':
    run()
