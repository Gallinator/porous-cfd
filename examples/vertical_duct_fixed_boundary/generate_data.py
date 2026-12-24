from pathlib import Path

from datagen.data_generator import build_arg_parser
from .generator_2d_fixed import Generator2DFixedHardTop


def generate():
    experiment_dir = Path(__file__).resolve().parent
    args = build_arg_parser().parse_args()
    openfoam_cmd = f'{args.openfoam_dir}/etc/openfoam'

    generator = Generator2DFixedHardTop(experiment_dir / 'assets', openfoam_cmd, args.openfoam_procs, 0.5, args.meta_only)
    generator.generate(experiment_dir / args.data_root_dir, 0)


if __name__ == '__main__':
    generate()
