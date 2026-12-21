import argparse
import json
import os
import time
import random


def reset_random_seeds(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser():
    parser = argparse.ArgumentParser(
        description="DeShift probabilistic time series forecasting",
        epilog="For the eight benchmark configurations, use bash scripts/train.sh --help.",
    )

    # basic config
    parser.add_argument('--is_training', action='store_true', help='status')
    parser.add_argument('--model_id', type=str, default='ETTh2_96_192', help='model id')
    parser.add_argument('--model', type=str, default='PatchTST',
                        help='forecasting backbone, e.g. Chronos2, PatchTST or iTransformer')

    # data loader
    parser.add_argument('--data', type=str, default='custom', help='dataset type')
    parser.add_argument('--data_name', type=str, default='custom', help='ETTh2')
    parser.add_argument('--root_path', type=str, default='./dataset/ETT-small/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh2.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')


    ##Model save path: checkpoints, pre-trained conditional network model save path: pretrain_checkpoints
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')
    parser.add_argument('--pretrain_checkpoints', type=str, default='./pretrain_checkpoints/', help='location of condition model checkpoints')
    # Diffusion settings
    parser.add_argument('--diffusion_config_dir', type=str, default='./models/configs/toy_8gauss.yml',
                        help='')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=192, help='prediction sequence length')

    # model define
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')

    ## Point Prediction Model ##
    # PatchTST
    parser.add_argument('--fc_dropout', type=float, default=0.05, help='fully connected dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')

    # NSformer
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[64, 64],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # Sparse-VQ
    parser.add_argument('--wFFN', type=int, default=1, help='use FFN layer')
    parser.add_argument('--svq', type=int, default=1, help='use sparse vector quantized')
    parser.add_argument('--codebook_size', type=int, default=128, help='codebook_size in sparse vector quantized')
    parser.add_argument('--sout', type=int, default=0, help='sparse linear for output')
    parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--length', type=int, default=96)
    parser.add_argument('--num_codebook', type=int, default=4, help='number of codebooks in sparse vector quantized')

    # iTransformer
    parser.add_argument('--use_norm', type=int, default=1, help='use norm and denorm')

    # Chronos2 condition model
    parser.add_argument('--chronos_model_path', type=str, default='amazon/chronos-2', help='Chronos2 model path or HF id')
    parser.add_argument('--chronos_device_map', type=str, default='cuda', help='Chronos2 device_map')
    parser.add_argument('--chronos_batch_size', type=int, default=256, help='Chronos2 inference batch size')
    parser.add_argument('--chronos_context_length', type=int, default=96, help='Chronos2 context length')

    # Condition Network Model Parameter
    parser.add_argument('--d_model_c', type=int, default=512, help='dimension of condition_model')
    parser.add_argument('--n_heads_c', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers_c', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers_c', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor_c', type=int, default=3, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.05, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data')

    parser.add_argument('--denoise_model', type=str, default='PatchDN', help='denoise_model')

    # PatchDN
    parser.add_argument('--patch_size', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--depth', type=int, default=1, help='depth')
    parser.add_argument('--d_model_d', type=int, default=512, help='dimension of denoise model')
    parser.add_argument('--n_heads_d', type=int, default=8, help='num of heads')

    # U-Net
    parser.add_argument('--ddpm_inp_embed', type=int, default=256)
    parser.add_argument('--ddpm_dim_diff_steps', type=int, default=256)
    parser.add_argument('--ddpm_channels_conv', type=int, default=256)
    parser.add_argument('--ddpm_channels_fusion_I', type=int, default=256)
    parser.add_argument('--ddpm_layers_inp', type=int, default=5)
    parser.add_argument('--ddpm_layers_I', type=int, default=5)
    parser.add_argument('--ddpm_layers_II', type=int, default=5)
    parser.add_argument('--cond_ddpm_num_layers', type=int, default=5)
    parser.add_argument('--cond_ddpm_channels_conv', type=int, default=64)

    # Series Decomposition
    parser.add_argument('--decomposition', action='store_true', help='decomposition')
    parser.add_argument('--kernel_size', type=int, default=15, help='kernel_size length')
    parser.add_argument('--fourier_factor', type=float, default=1.0, help='factor in computing `top_k`')

    # optimization
    parser.add_argument('--num_workers', type=int, default=4, help=argparse.SUPPRESS)
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=200, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')  # 32
    parser.add_argument('--test_batch_size', type=int, default=8, help='evaluation batch size')
    parser.add_argument('--patience', type=int, default=15, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate for diffusion model')
    parser.add_argument('--des', type=str, default='Exp', help='exp description')
    parser.add_argument('--loss', type=str, default='mse', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=1, help='gpu')
    parser.add_argument('--use_multi_gpu', type=bool, default=False, help='use multiple gpus')
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device IDs for multiple GPUs')
    parser.add_argument('--seed', type=int, default=2021, help='random seed')

    # Diffusion and sampling
    parser.add_argument('--timesteps', type=int, default=1000, help='')
    parser.add_argument('--sampling_timesteps', type=int, default=50, help='')
    parser.add_argument('--fastsample', action='store_true', help='')
    parser.add_argument('--type_sampler', type=str, default='none', help='sampler (none, DPM_solver or DDIM)')
    parser.add_argument('--DPMsolver_step', type=int, default=20, help='')
    parser.add_argument('--eta', type=float, default=1, help='')
    parser.add_argument('--parameterization', type=str, default="noise", help='')
    parser.add_argument('--bias', action='store_true', help='')
    parser.add_argument('--use_pretraining_condition', action='store_true', help='')
    parser.add_argument('--forecast_residual_scale', type=float, default=1.0,
                        help='scale applied to the generated residual before adding the deterministic forecast')
    parser.add_argument('--evaluation_split', type=str, default='test', choices=['val', 'test'],
                        help='data split used by evaluation-only runs')
    parser.add_argument('--test_sample_depart', type=int, default=0,
                        help='override the number of chunks used to generate test trajectories')
    parser.add_argument('--test_batch_start', type=int, default=0,
                        help='inclusive test-loader batch index for sharded evaluation')
    parser.add_argument('--test_batch_end', type=int, default=-1,
                        help='exclusive test-loader batch index for sharded evaluation; negative means all')
    parser.add_argument('--test_shard_output', type=str, default='',
                        help='optional NPZ path containing mergeable sharded metric states')
    parser.add_argument('--point_median_weight', type=float, default=0.0,
                        help='blend point forecast between sample mean (0) and sample median (1)')
    parser.add_argument('--point_search_scales', type=str, default='',
                        help='comma-separated residual scales evaluated from the same generated trajectories')
    parser.add_argument('--point_search_median_weights', type=str, default='',
                        help='comma-separated mean/median blend weights evaluated from the same trajectories')

    # Optional backbone experiments
    optional = parser.add_argument_group("Optional variants outside the benchmark presets")
    optional.add_argument('--cond_pred_model_requires_grad', action='store_true',
                          help='allow gradients through a pretrained point backbone')
    optional.add_argument('--from_scratch', '--from_scrach', dest='from_scrach', action='store_true',
                          help='skip loading a point backbone checkpoint')
    optional.add_argument('--freeze_after_10_epochs', '--scrach_10_stop', dest='scrach_10_stop',
                          action='store_true', help='freeze the point backbone after ten epochs')
    optional.add_argument('--bias_y_0', action='store_true', help='use a decomposed residual target')
    optional.add_argument('--condition_lora_adapter', action='store_true',
                        help='fit a lightweight LoRA adapter for the condition model on ordered validation data before test')
    optional.add_argument('--condition_lora_targets', type=str, default='model.head.linear',
                        help='comma-separated nn.Linear module names for condition LoRA')
    optional.add_argument('--condition_lora_rank', type=int, default=4)
    optional.add_argument('--condition_lora_alpha', type=float, default=8.0)
    optional.add_argument('--condition_lora_dropout', type=float, default=0.0)
    optional.add_argument('--condition_lora_lr', type=float, default=0.001)
    optional.add_argument('--condition_lora_weight_decay', type=float, default=0.0)
    optional.add_argument('--condition_lora_epochs', type=int, default=1)

    optional.add_argument('--condition_norm_adapter', action='store_true',
                        help='add zero-initialized trainable adapters after condition model norm layers')
    optional.add_argument('--condition_norm_adapter_targets', type=str, default='norm_attn,norm_ffn',
                        help='comma-separated condition model norm module names')
    optional.add_argument('--condition_norm_adapter_layer_outputs', action='store_true',
                        help='also add zero-initialized adapters to condition encoder layer outputs')
    optional.add_argument('--condition_norm_adapter_layer_fragment', type=str, default='encoder.layers',
                        help='name fragment for condition encoder layers')
    optional.add_argument('--condition_norm_adapter_lr', type=float, default=0.001)
    optional.add_argument('--condition_norm_adapter_weight_decay', type=float, default=0.0)
    optional.add_argument('--condition_norm_adapter_val_epochs', type=int, default=1)

    # Shift-Calibrated Adapter (SCA)
    parser.add_argument('--condition_norm_moment_adapter', action='store_true',
                        help='validation-calibrated scalar moment adapters on every frozen Chronos2 RMSNorm')
    parser.add_argument('--condition_norm_moment_adapter_lr', type=float, default=0.001)
    parser.add_argument('--condition_norm_moment_adapter_weight_decay', type=float, default=0.0)
    parser.add_argument('--condition_norm_moment_adapter_val_epochs', type=int, default=5,
                        help='ordered validation calibration epochs before residual-model training')
    parser.add_argument('--condition_norm_moment_adapter_batch_size', type=int, default=4,
                        help='Chronos2 adapter update mini-batch size within each ordered validation batch')
    parser.add_argument('--condition_norm_moment_adapter_recency_floor', type=float, default=0.5,
                        help='minimum chronological validation-update weight before normalization')
    parser.add_argument('--condition_norm_moment_adapter_recency_power', type=float, default=1.0,
                        help='recency-weight curvature; larger values emphasize newer validation windows')
    parser.add_argument('--condition_norm_moment_adapter_strength', type=float, default=1.0,
                        help='scale applied to a loaded moment-adapter checkpoint during evaluation')

    # Prototype conditioning
    parser.add_argument('--condition_prototype_fusion', default='prototype_only',
                        choices=['prototype_only', 'additive'],
                        help='PatchDN conditioning with prototypes: prototype_only (default) or '
                             'additive (include the forecast embedding as in the original release)')
    parser.add_argument('--condition_prototype_num', type=int, default=40,
                        help='number of learnable prototypes in the denoiser condition (0 disables)')
    parser.add_argument('--condition_prototype_scope', type=str, default='global',
                        choices=['global', 'per_variable'],
                        help='global sample-level prototype pool or an independent pool per variable')
    parser.add_argument('--condition_prototype_mode', choices=['hard', 'weighted'], default='hard',
                        help='prototype selection mode: weighted or hard')
    parser.add_argument('--condition_prototype_temperature', type=float, default=1.0,
                        help='softmax temperature for weighted prototype selection')
    parser.add_argument('--condition_prototype_swav_weight', type=float, default=0.0,
                        help='weight of the SwAV loss (0 disables)')
    parser.add_argument('--condition_prototype_swav_temperature', type=float, default=0.1,
                        help='prototype-logit temperature used by SwAV')
    parser.add_argument('--condition_prototype_swav_sinkhorn_epsilon', type=float, default=0.05,
                        help='Sinkhorn regularization temperature for SwAV assignments')
    parser.add_argument('--condition_prototype_swav_sinkhorn_iterations', type=int, default=3,
                        help='number of Sinkhorn-Knopp iterations for SwAV assignments')
    parser.add_argument('--condition_prototype_swav_view_dropout', type=float, default=0.1,
                        help='feature dropout used to make the two SwAV MLP views')

    parser.add_argument('--profile_efficiency', action='store_true',
                        help='record phase timing, CUDA peak memory, and parameter counts')
    parser.add_argument('--profile_label', type=str, default='')
    parser.add_argument('--profile_output', type=str, default='')

    return parser


def run(args):
    import numpy as np
    import setproctitle
    import torch

    setproctitle.setproctitle('DeShift')
    if args.type_sampler == 'DPM_solver' and not (args.use_gpu and torch.cuda.is_available()):
        raise SystemExit('DeShift DPM-Solver evaluation requires a CUDA-enabled PyTorch installation and GPU.')

    from models.exp.exp_main import Exp_Main

    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.seed == -1:
        fix_seed = np.random.randint(2147483647)
    else:
        fix_seed = args.seed

    print('Using seed:', fix_seed)

    reset_random_seeds(fix_seed)

    if args.use_gpu:
        if args.use_multi_gpu:
            args.devices = args.devices.replace(' ', '')
            device_ids = args.devices.split(',')
            args.device_ids = [int(id_) for id_ in device_ids]
            args.gpu = args.device_ids[0]
        else:
            torch.cuda.set_device(args.gpu)

    print('Args in experiment:')
    print(args)

    Exp = Exp_Main

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            setting = '{}_ts{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.decomposition,
                args.timesteps,
                args.denoise_model,
                args.model_id,
                args.model,
                args.data_name,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model_c,
                args.n_heads_c,
                args.e_layers_c,
                args.d_layers_c,
                args.d_ff,
                args.factor_c,
                args.embed,
                args.distil,
                args.des, ii)

            if args.profile_efficiency and args.use_gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            init_start = time.perf_counter()
            exp = Exp(args)  # set experiments
            if args.profile_efficiency and args.use_gpu:
                torch.cuda.synchronize()
            init_seconds = time.perf_counter() - init_start
            init_peak_bytes = (
                torch.cuda.max_memory_allocated() if args.profile_efficiency and args.use_gpu else 0
            )

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            if args.profile_efficiency and args.use_gpu:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            train_start = time.perf_counter()
            exp.train(setting)
            if args.profile_efficiency and args.use_gpu:
                torch.cuda.synchronize()
            train_seconds = time.perf_counter() - train_start
            train_peak_bytes = (
                torch.cuda.max_memory_allocated() if args.profile_efficiency and args.use_gpu else 0
            )

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            test_windows = len(exp._get_data(flag='test')[0]) if args.profile_efficiency else 0
            if args.profile_efficiency and args.use_gpu:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            test_start = time.perf_counter()
            reset_random_seeds(fix_seed)
            exp.test(setting)
            if args.profile_efficiency and args.use_gpu:
                torch.cuda.synchronize()
            test_seconds = time.perf_counter() - test_start
            test_peak_bytes = (
                torch.cuda.max_memory_allocated() if args.profile_efficiency and args.use_gpu else 0
            )

            if args.profile_efficiency:
                parameter_groups = [exp.model, exp.cond_pred_model]
                pipeline = getattr(exp.cond_pred_model, 'pipeline', None)
                if pipeline is not None and hasattr(pipeline, 'model'):
                    parameter_groups.append(pipeline.model)
                unique_parameters = {}
                for module in parameter_groups:
                    for parameter in module.parameters():
                        unique_parameters[id(parameter)] = parameter
                adapter_parameters = getattr(exp, 'condition_norm_moment_adapter_params', [])
                profile = {
                    'label': args.profile_label,
                    'dataset': args.data_name,
                    'seed': args.seed,
                    'prototype_num': args.condition_prototype_num,
                    'prototype_fusion': args.condition_prototype_fusion if args.condition_prototype_num > 0 else None,
                    'init_seconds': init_seconds,
                    'train_seconds': train_seconds,
                    'test_seconds': test_seconds,
                    'test_windows': test_windows,
                    'test_windows_per_second': test_windows / max(test_seconds, 1e-12),
                    'init_peak_memory_gib': init_peak_bytes / (1024 ** 3),
                    'train_peak_memory_gib': train_peak_bytes / (1024 ** 3),
                    'test_peak_memory_gib': test_peak_bytes / (1024 ** 3),
                    'peak_memory_gib': max(init_peak_bytes, train_peak_bytes, test_peak_bytes) / (1024 ** 3),
                    'total_parameters': sum(parameter.numel() for parameter in unique_parameters.values()),
                    'diffusion_trainable_parameters': sum(
                        parameter.numel() for parameter in exp.model.parameters() if parameter.requires_grad
                    ),
                    'adapter_parameters': sum(parameter.numel() for parameter in adapter_parameters),
                }
                print('EFFICIENCY_PROFILE: {}'.format(json.dumps(profile, sort_keys=True)), flush=True)
                if args.profile_output:
                    output_dir = os.path.dirname(args.profile_output)
                    if output_dir:
                        os.makedirs(output_dir, exist_ok=True)
                    with open(args.profile_output, 'a', encoding='utf-8') as handle:
                        handle.write(json.dumps(profile, sort_keys=True) + '\n')

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else:
        ii = 0
        setting = '{}_ts{}_{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                                                                                                      args.decomposition,
                                                                                                      args.timesteps,
                                                                                                      args.denoise_model,
                                                                                                      args.model_id,
                                                                                                      args.model,
                                                                                                      args.data_name,
                                                                                                      args.features,
                                                                                                      args.seq_len,
                                                                                                      args.label_len,
                                                                                                      args.pred_len,
                                                                                                      args.d_model_c,
                                                                                                      args.n_heads_c,
                                                                                                      args.e_layers_c,
                                                                                                      args.d_layers_c,
                                                                                                      args.d_ff,
                                                                                                      args.factor_c,
                                                                                                      args.embed,
                                                                                                      args.distil,
                                                                                                      args.des, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        reset_random_seeds(fix_seed)
        exp.test(setting, test=1)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    run(build_parser().parse_args())
