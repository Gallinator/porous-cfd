from pathlib import Path
from numpy.random import default_rng

from common.compare import compare, build_arg_parser
from dataset.data_parser import parse_model_type
from dataset.foam_dataset import FoamDataset
from models.pipn.pipn_foam import PipnFoam, PipnFoamPp, PipnFoamPpMrg, PipnFoamPpFull


def get_model(checkpoint):
    checkpoint = experiment_dir / checkpoint
    model_type = parse_model_type(checkpoint)
    match model_type:
        case 'pipn':
            return PipnFoam.load_from_checkpoint(checkpoint)
        case 'pipn-pp':
            return PipnFoamPp.load_from_checkpoint(checkpoint)
        case 'pipn-pp-mrg':
            return PipnFoamPpMrg.load_from_checkpoint(checkpoint)
        case 'pipn-pp-full':
            return PipnFoamPpFull.load_from_checkpoint(checkpoint)
        case _:
            raise NotImplementedError


if __name__ == '__main__':
    experiment_dir = Path(__file__).resolve().parent
    args = build_arg_parser().parse_args()

    model1 = get_model(experiment_dir / args.checkpoint)
    model2 = get_model(experiment_dir / args.checkpoint_other)

    rng = default_rng(8421)
    data = FoamDataset(experiment_dir / args.data_dir,
                       args.n_internal,
                       args.n_boundary,
                       args.n_observations,
                       rng,
                       experiment_dir / args.meta_dir,
                       extra_fields=['momentError', 'div(phi)'])

    compare(args, model1, model2, data)
