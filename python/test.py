#!/usr/bin/python3
import sys
import os
import argparse
import traceback
import random
import math
import time
import logging
import json
import numpy as np
from collections import defaultdict
from typing import Dict, List

import torch
import torch.nn
from torch.optim.swa_utils import AveragedModel

from katago.train import modelconfigs
from katago.train.model_pytorch import Model, ExtraOutputs, MetadataEncoder
from katago.train.metrics_pytorch import Metrics
from katago.train import data_processing_pytorch
from katago.train import trainloop_helpers
from katago.train.load_model import load_model

# HANDLE COMMAND AND ARGS -------------------------------------------------------------------

if __name__ == "__main__":

    description = """
    Test neural net on Go positions from npz files of batches from selfplay.
    """

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-npzdir', help='Directory with npz data', required=True)
    parser.add_argument('-model-kind', help='If specified, use this model kind instead of config', required=False)
    parser.add_argument('-config', help='Path to model.config.json', required=False)
    parser.add_argument('-checkpoint', help='Checkpoint to test', required=False)
    parser.add_argument('-pos-len', help='Spatial length of expected training data', type=int, required=True)
    parser.add_argument('-batch-size', help='Batch size to use for testing', type=int, required=True)
    parser.add_argument('-use-swa', help='Use SWA model', action="store_true", required=False)
    parser.add_argument('-max-batches', help='Maximum number of batches for testing', type=int, required=False)
    parser.add_argument('-gpu-idx', help='GPU idx', type=int, required=False)
    parser.add_argument('-print-norm', help='Names of outputs to print norms comma separated', type=str, required=False)
    parser.add_argument('-list-available-outputs', help='Print names of outputs available', action="store_true", required=False)
    parser.add_argument('-no-compile', help='Do not torch.compile the model', action="store_true", required=False)
    parser.add_argument('-no-tf32', help='Do not enable TF32 (high) float32 matmul precision', action="store_true", required=False)

    args = vars(parser.parse_args())

def main(args):
    npzdir = args["npzdir"]
    model_kind = args["model_kind"]
    config_file = args["config"]
    checkpoint_file = args["checkpoint"]
    pos_len = args["pos_len"]
    batch_size = args["batch_size"]
    use_swa = args["use_swa"]
    max_batches = args["max_batches"]
    gpu_idx = args["gpu_idx"]
    list_available_outputs = args["list_available_outputs"]
    no_compile = args["no_compile"]
    no_tf32 = args["no_tf32"]

    norm_layer_names = []
    if args["print_norm"]:
        for layername in args["print_norm"].split(','):
            if layername.strip():
                norm_layer_names.append(layername.strip())

    soft_policy_weight_scale = 1.0
    value_loss_scale = 1.0
    td_value_loss_scales = [0.4, 0.4, 0.4]

    world_size = 1
    rank = 0

    # SET UP LOGGING -------------------------------------------------------------

    logging.root.handlers = []
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(stream=sys.stdout)
        ],
    )
    np.set_printoptions(linewidth=150)

    logging.info(str(sys.argv))

    # FIGURE OUT GPU ------------------------------------------------------------
    if gpu_idx is not None:
        torch.cuda.set_device(gpu_idx)
        logging.info("Using GPU device: " + torch.cuda.get_device_name())
        device = torch.device("cuda", gpu_idx)
    elif torch.cuda.is_available():
        logging.info("Using GPU device: " + torch.cuda.get_device_name())
        device = torch.device("cuda")
    else:
        logging.warning("WARNING: No GPU, using CPU")
        device = torch.device("cpu")

    # LOAD MODEL ---------------------------------------------------------------------

    swa_model = None
    if checkpoint_file is None:
        logging.info("Initializing new model since no checkpoint provided")
        assert (model_kind is None) != (config_file is None), "Must provide exactly one of -model-kind and -config if no checkpoint"

        if model_kind is not None:
            model_config = modelconfigs.config_of_name[model_kind]
        else:
            with open(config_file,"r") as f:
                model_config = json.load(f)
        logging.info(str(model_config))

        model = Model(model_config,pos_len)
        model.initialize()
        model.to(device)
    else:
        model, swa_model, _ = load_model(checkpoint_file, use_swa, device=device, pos_len=pos_len, verbose=True)
        model_config = model.config

    metrics_obj = Metrics(world_size,model)

    # Raw model is always used for postprocessing/metrics
    # Forward pass through the (optionally) torch.compile, and/or using SWA
    raw_model = swa_model if swa_model is not None else model
    if no_compile:
        logging.info("torch.compile disabled by -no-compile flag")
        forward_model = raw_model
    else:
        logging.info("Using torch.compile mode=default")
        # Same compile setup as training. Without it, a flex-attention model compiled as one graph can compute
        # wrong outputs.
        trainloop_helpers.configure_model_for_compile(raw_model)
        forward_model = torch.compile(raw_model, mode="default")

    if not no_tf32:
        torch.set_float32_matmul_precision('high')
        logging.info("float32 matmul precision set to high (TF32)")

    # METRICS -----------------------------------------------------------------------------------
    def detensorify_metrics(metrics):
        ret = {}
        for key in metrics:
            if isinstance(metrics[key], torch.Tensor):
                ret[key] = metrics[key].detach().cpu().item()
            else:
                ret[key] = metrics[key]
        return ret

    def accumulate_metrics(metric_sums, metric_weights, metrics, batch_size, decay):
        if decay != 1.0:
            for metric in metric_sums:
                if metric.endswith("_sum"):
                    metric_sums[metric] *= decay
                    metric_weights[metric] *= decay

        for metric in metrics:
            if not metric.endswith("_batch"):
                metric_sums[metric] += metrics[metric]
                metric_weights[metric] += batch_size
            else:
                metric_sums[metric] += metrics[metric]
                metric_weights[metric] += 1

    def log_metrics(prefix, metric_sums, metric_weights, metrics, sum_norms, num_samples_tested, metrics_out):
        metrics_to_print = {}
        for metric in metric_sums:
            if metric.endswith("_sum"):
                metrics_to_print[metric[:-4]] = metric_sums[metric] / metric_weights[metric]
            elif metric.endswith("_batch"):
                metrics_to_print[metric] = metric_sums[metric] / metric_weights[metric]
                metric_sums[metric] *= 0.001
                metric_weights[metric] *= 0.001
            else:
                metrics_to_print[metric] = metric_sums[metric]
        for metric in metrics:
            if metric not in metric_sums:
                metrics_to_print[metric] = metrics[metric]

        logging.info(prefix + ", ".join(["%s = %f" % (metric, metrics_to_print[metric]) for metric in metrics_to_print]))
        if metrics_out:
            metrics_out.write(json.dumps(metrics_to_print) + "\n")

        for name in sum_norms:
            avg_norm = sum_norms[name] / num_samples_tested
            logging.info(f"{name} {avg_norm:.6f}")

        if metrics_out:
            metrics_out.flush()

    torch.backends.cudnn.benchmark = True

    # Validate
    logging.info("Beginning test!")
    val_files = [os.path.join(npzdir,fname) for fname in os.listdir(npzdir) if fname.endswith(".npz")]
    if len(val_files) == 0:
        raise Exception("No npz files in " + npzdir)
    val_files = sorted(val_files)

    with torch.no_grad():
        model.eval()
        if swa_model is not None:
            swa_model.eval()
        has_meta = raw_model.get_has_metadata_encoder()
        val_metric_sums = defaultdict(float)
        val_metric_weights = defaultdict(float)
        sum_norms = defaultdict(float)
        num_batches_tested = 0
        num_samples_tested = 0
        total_inference_time = 0.0
        is_first_batch = True
        for batch in data_processing_pytorch.read_npz_training_data(
            val_files,
            batch_size,
            world_size,
            rank,
            pos_len,
            device,
            randomize_symmetries=False,
            include_meta=has_meta,
            model_config=model_config,
        ):
            if max_batches is not None and num_batches_tested >= max_batches:
                break

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            extra_outputs = ExtraOutputs(norm_layer_names)
            # if model.get_has_metadata_encoder():
            #     extra_outputs.add_requested([MetadataEncoder.OUTMEAN_KEY,MetadataEncoder.OUTLOGVAR_KEY])

            start.record()
            model_outputs = forward_model(
                batch["binaryInputNCHW"],
                batch["globalInputNC"],
                input_meta=(batch["metadataInputNC"] if has_meta else None),
                extra_outputs=extra_outputs,
            )
            end.record()
            torch.cuda.synchronize()
            time_elapsed = start.elapsed_time(end) / 1000.0

            if list_available_outputs:
                for available_output in extra_outputs.available:
                    logging.info(f"Available output: {available_output}")
                list_available_outputs = False

            postprocessed = raw_model.postprocess_output(model_outputs)
            metrics = metrics_obj.metrics_dict_batchwise(
                raw_model,
                postprocessed,
                extra_outputs,
                batch,
                is_training=False,
                soft_policy_weight_scale=soft_policy_weight_scale,
                disable_optimistic_policy=False,
                meta_kata_only_soft_policy=False,
                value_loss_scale=value_loss_scale,
                td_value_loss_scales=td_value_loss_scales,
                seki_loss_scale=1.0,
                variance_time_loss_scale=1.0,
                main_loss_scale=1.0,
                intermediate_loss_scale=None,
            )
            metrics = detensorify_metrics(metrics)

            # Ignore first batch, treat as a warmup so timings are a bit more accurate.
            # (With torch.compile this first batch also absorbs the one-time compilation cost.)
            if is_first_batch:
                is_first_batch = False
                continue

            for norm_layer_name in norm_layer_names:
                activations = extra_outputs.returned[norm_layer_name]
                non_batch_dims = list(range(1,len(activations.shape)))
                sum_norms[norm_layer_name] += torch.sum(torch.sqrt(torch.mean(torch.square(activations),dim=non_batch_dims)),dim=0).item()

            accumulate_metrics(val_metric_sums, val_metric_weights, metrics, batch_size, decay=1.0)

            num_batches_tested += 1
            num_samples_tested += batch_size
            total_inference_time += time_elapsed

            if num_batches_tested % 5 == 0:
                remainder = num_batches_tested // 5
                while remainder > 1 and remainder % 2 == 0:
                    remainder = remainder // 2
                if remainder in [1,3,5,7,9]:
                    metrics["num_batches"] = num_batches_tested
                    metrics["num_samples"] = num_samples_tested
                    metrics["inferencetime"] = total_inference_time
                    metrics["time/1ksamp"] = total_inference_time / num_samples_tested * 1000.0
                    log_metrics("STATS SO FAR: ", val_metric_sums, val_metric_weights, metrics, sum_norms, num_samples_tested, None)

        metrics["num_batches"] = num_batches_tested
        metrics["num_samples"] = num_samples_tested
        metrics["inferencetime"] = total_inference_time
        metrics["time/1ksamp"] = total_inference_time / num_samples_tested * 1000.0
        log_metrics("FINAL: ", val_metric_sums, val_metric_weights, metrics, sum_norms, num_samples_tested, None)


if __name__ == "__main__":
    main(args)
