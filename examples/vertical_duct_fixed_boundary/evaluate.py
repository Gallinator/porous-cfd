import os
from pathlib import Path
from typing import Any
import numpy as np
import pandas
from numpy.random import default_rng

from common.evaluation import build_arg_parser, evaluate, get_pressure_drop
from dataset.data_parser import parse_model_type
from dataset.foam_data import FoamData
from dataset.foam_dataset import FoamDataset
from .vertical_duct_dataset import VerticalDuctDataset
from models.pipn.pipn_foam import PipnFoam, PipnFoamPp, PipnFoamPpMrg, PipnFoamPpFull
from visualization.common import plot_multi_bar


def get_model(checkpoint):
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


def sample_process(data: FoamDataset, predicted: FoamData, target: FoamData, extras: FoamData) -> dict[str, Any]:
    p_scaler = data.normalizers['p'].to()
    tgt_drop = get_pressure_drop(p_scaler.inverse_transform(target['inlet']['p']),
                                 p_scaler.inverse_transform(target['outlet']['p']))
    pred_drop = get_pressure_drop(p_scaler.inverse_transform(predicted['inlet']['p']),
                                  p_scaler.inverse_transform(predicted['outlet']['p']))

    return {'Predicted drop': pred_drop.item(),
            'Target drop': tgt_drop.item()}


def postprocess_fn(data: FoamDataset, results: dict[str, Any], plots_path: Path):
    mean_tgt_drop = np.mean(results['Predicted drop'])
    mean_pred_drop = np.mean(results['Target drop'])
    plot_multi_bar('Pressure drop', {'Predicted': [mean_pred_drop], 'True': [mean_tgt_drop]},
                   ['$p$'], plots_path)

    pressure_drop =  abs(mean_pred_drop - mean_tgt_drop)
    if os.path.exists(f'{plots_path}/Errors.csv'):
        df = pandas.read_csv(f'{plots_path}/Errors.csv')
        df.loc['Pressure drop'] = {'$p$': pressure_drop}
        df.to_csv(f'{plots_path}/Errors.csv')
    else:
        print(f"Pressure Drop MAE: {pressure_drop}")


def evaluate_model():
    experiment_dir = Path(__file__).resolve().parent
    args = build_arg_parser().parse_args()

    model = get_model(experiment_dir / args.checkpoint)

    rng = default_rng(8421)
    data = VerticalDuctDataset(experiment_dir / args.data_dir,
                               args.n_internal,
                               args.n_boundary,
                               args.n_observations,
                               rng, experiment_dir / args.meta_dir,
                               extra_fields=['momentError', 'div(phi)'])

    evaluate(args, model, data, True, sample_process, postprocess_fn)


if __name__ == '__main__':
    evaluate_model()
