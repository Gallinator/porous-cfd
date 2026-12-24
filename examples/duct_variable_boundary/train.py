from pathlib import Path
from numpy.random import default_rng

from common.training import train, build_arg_parser
from dataset.foam_dataset import FoamDataset
from models.losses import FixedLossScaler, RelobraloScaler
from models.pi_gano.pi_gano import PiGano, PiGanoFull
from models.pi_gano.pi_gano_pp import PiGanoPp
from models.pi_gano.pi_gano_pp_full import PiGanoPpFull


def get_loss_scaler(args):
    if args.loss_scaler == 'relobralo':
        return RelobraloScaler(9, alpha=1 - 0.995)
    else:
        return FixedLossScaler({'continuity': [1],
                                'momentum': [1] * 2,
                                'boundary': [1] * 3,
                                'observations': [100] * 3})


def get_model(args, normalizers):
    loss_scaler = get_loss_scaler(args)
    variable_boundaries = {'Subdomains': ['inlet', 'internal'], 'Features': ['U-inlet', 'd', 'f']}
    n_dim = 2
    n_boundary_id = 4
    match args.model:
        case 'pi-gano':
            return PiGano(nu=1489.4e-6,
                          out_features=3,
                          branch_layers=[8, 128, 352, 352, 352],
                          geometry_layers=[n_dim + n_boundary_id + 1, 64, 176, 176, 176],
                          local_layers=[n_dim, 64, 176, 176, 176],
                          n_operators=4,
                          operator_dropout=[0, 0.1, 0.1, 0],
                          scalers=normalizers,
                          variable_boundaries=variable_boundaries,
                          loss_scaler=loss_scaler)
        case 'pi-gano-full':
            return PiGanoFull(nu=1489.4e-6,
                              out_features=3,
                              branch_layers=[8, 128, 352, 352, 352],
                              geometry_layers=[n_dim + n_boundary_id + 1, 64, 176, 176, 176],
                              local_layers=[n_dim, 64, 176, 176, 176],
                              n_operators=4,
                              operator_dropout=[0, 0.1, 0.1, 0],
                              scalers=normalizers,
                              variable_boundaries=variable_boundaries,
                              loss_scaler=loss_scaler)
        case 'pi-gano-pp':
            return PiGanoPp(nu=1489.4e-6,
                            out_features=3,
                            branch_layers=[8, 128, 352, 352, 352],
                            geometry_layers=[[n_dim * 2 + n_boundary_id, 64, 64],
                                             [64 + n_dim, 176, 176],
                                             [176 + n_dim, 176, 176]],
                            geometry_radius=[0.5, 1],
                            geometry_fraction=[0.5, 0.25],
                            local_layers=[n_dim, 64, 176, 176, 176],
                            n_operators=4,
                            operator_dropout=[0, 0.1, 0.1, 0],
                            scalers=normalizers,
                            variable_boundaries=variable_boundaries,
                            loss_scaler=loss_scaler,
                            max_neighbors=32)
        case 'pi-gano-pp-full':
            return PiGanoPpFull(nu=1489.4e-6,
                                out_features=3,
                                branch_layers=[8, 128, 256, 256, 256],
                                enc_layers=[[n_dim * 2 + n_boundary_id + 1, 64, 64, 128],
                                            [128 + n_dim, 128, 128, 256],
                                            [256 + n_dim, 512]],
                                enc_radius=[0.5, 1],
                                enc_fraction=[0.5, 0.25],
                                dec_layers=[[512 + 256, 256, 256],
                                            [128 + 256, 128, 128],
                                            [128 + n_dim + n_boundary_id + 1, 128, 128, 128, 4]],
                                dec_k=[3, 3, 3],
                                fp_dropout=[0., 0., [0., 0.2, 0.2, 0.]],
                                scalers=normalizers,
                                loss_scaler=loss_scaler,
                                variable_boundaries=variable_boundaries)
        case _:
            raise NotImplementedError


def run():
    experiment_dir = Path(__file__).resolve().parent
    args = build_arg_parser().parse_args()

    n_internal = args.n_internal
    n_boundary = args.n_boundary
    n_obs = args.n_observations

    rng = default_rng(8421)
    train_data = FoamDataset(experiment_dir / args.train_dir, n_internal, n_boundary, n_obs, rng=rng)
    val_data = FoamDataset(experiment_dir / args.val_dir,
                           n_internal,
                           n_boundary,
                           n_obs,
                           rng=rng,
                           meta_dir=experiment_dir / args.train_dir)

    model = get_model(args, train_data.normalizers)

    train(args, model, train_data, val_data)


if __name__ == '__main__':
    run()
