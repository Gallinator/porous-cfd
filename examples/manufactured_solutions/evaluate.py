from pathlib import Path
from numpy.random import default_rng
from common.evaluation import build_arg_parser, evaluate
from dataset.data_parser import parse_model_type
from models.pipn.pipn_baseline import PipnManufactured, PipnManufacturedPorousPp
from .manufactured_dataset import ManufacturedDataset


def get_model(checkpoint):
    model_type = parse_model_type(checkpoint)
    match model_type:
        case 'pipn':
            return PipnManufactured.load_from_checkpoint(checkpoint)
        case 'pipn-pp':
            return PipnManufacturedPorousPp.load_from_checkpoint(checkpoint)
        case _:
            raise NotImplementedError


def run():
    experiment_dir = Path(__file__).resolve().parent
    args = build_arg_parser().parse_args()

    model = get_model(experiment_dir / args.checkpoint)

    rng = default_rng(8421)
    data = ManufacturedDataset(experiment_dir / args.data_dir,
                               args.n_internal,
                               args.n_boundary,
                               50,
                               1
                               , rng,
                               experiment_dir / args.meta_dir)

    evaluate(args, model, data, True, None, None)


if __name__ == '__main__':
    run()
