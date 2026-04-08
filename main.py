import argparse
import datetime
import pathlib
import queue
import sys
import time
import cv2
import lietorch
import torch
import tqdm
import yaml
from mast3r_slam.global_opt import FactorGraph

from mast3r_slam.config import load_config, config, set_global_config
from mast3r_slam.dataloader import Intrinsics, load_dataset
import mast3r_slam.evaluate as eval
from mast3r_slam.gaussian_mapper import run_gaussian_mapper
from mast3r_slam.gaussian_state import create_gaussian_shared_state
from mast3r_slam.frame import Mode, SharedKeyframes, SharedStates, create_frame
from mast3r_slam.mast3r_utils import (
    load_mast3r,
    load_retriever,
    mast3r_inference_mono,
)
from mast3r_slam.multiprocess_utils import new_queue, try_get_msg
from mast3r_slam.tracker import FrameTracker
from mast3r_slam.visualization import WindowMsg, run_visualization
import torch.multiprocessing as mp


def relocalization(frame, keyframes, factor_graph, retrieval_database):
    # we are adding and then removing from the keyframe, so we need to be careful.
    # The lock slows viz down but safer this way...
    with keyframes.lock:
        kf_idx = []
        retrieval_inds = retrieval_database.update(
            frame,
            add_after_query=False,
            k=config["retrieval"]["k"],
            min_thresh=config["retrieval"]["min_thresh"],
        )
        kf_idx += retrieval_inds
        successful_loop_closure = False
        if kf_idx:
            keyframes.append(frame)
            n_kf = len(keyframes)
            kf_idx = list(kf_idx)  # convert to list
            frame_idx = [n_kf - 1] * len(kf_idx)
            print("RELOCALIZING against kf ", n_kf - 1, " and ", kf_idx)
            if factor_graph.add_factors(
                frame_idx,
                kf_idx,
                config["reloc"]["min_match_frac"],
                is_reloc=config["reloc"]["strict"],
            ):
                retrieval_database.update(
                    frame,
                    add_after_query=True,
                    k=config["retrieval"]["k"],
                    min_thresh=config["retrieval"]["min_thresh"],
                )
                print("Success! Relocalized")
                successful_loop_closure = True
                keyframes.T_WC[n_kf - 1] = keyframes.T_WC[kf_idx[0]].clone()
            else:
                keyframes.pop_last()
                print("Failed to relocalize")

        if successful_loop_closure:
            if config["use_calib"]:
                factor_graph.solve_GN_calib()
            else:
                factor_graph.solve_GN_rays()
        return successful_loop_closure


def publish_gs_pose_updates(states, keyframes, gs_queue, unique_idx):
    if gs_queue is None or unique_idx is None:
        return
    idx_list = unique_idx.detach().cpu().tolist()
    if len(idx_list) == 0:
        return
    poses = [keyframes[int(i)].T_WC.data.clone().cpu() for i in idx_list]
    try:
        gs_queue.put_nowait({"type": "pose_update", "keyframe_ids": idx_list, "T_WC": poses})
    except queue.Full:
        with states.lock:
            states.gs_queue_drops.value += 1


def run_backend(states, keyframes, gs_queue=None, gs_cfg=None):
    mode = states.get_mode()
    if mode == Mode.INIT or states.is_paused():
        return
    if mode == Mode.RELOC:
        frame = states.get_frame()
        success = relocalization(frame, keyframes, factor_graph, retrieval_database)
        if success:
            states.set_mode(Mode.TRACKING)
        states.dequeue_reloc()
        return
    idx = -1
    with states.lock:
        if len(states.global_optimizer_tasks) > 0:
            idx = states.global_optimizer_tasks[0]
    if idx == -1:
        return
    # Graph Construction
    kf_idx = []
    # k to previous consecutive keyframes
    n_consec = 1
    for j in range(min(n_consec, idx)):
        kf_idx.append(idx - 1 - j)
    frame = keyframes[idx]
    retrieval_inds = retrieval_database.update(
        frame,
        add_after_query=True,
        k=config["retrieval"]["k"],
        min_thresh=config["retrieval"]["min_thresh"],
    )
    kf_idx += retrieval_inds

    lc_inds = set(retrieval_inds)
    lc_inds.discard(idx - 1)
    if len(lc_inds) > 0:
        print("Database retrieval", idx, ": ", lc_inds)

    kf_idx = set(kf_idx)  # Remove duplicates by using set
    kf_idx.discard(idx)  # Remove current kf idx if included
    kf_idx = list(kf_idx)  # convert to list
    frame_idx = [idx] * len(kf_idx)
    if kf_idx:
        factor_graph.add_factors(
            kf_idx, frame_idx, config["local_opt"]["min_match_frac"]
        )

    with states.lock:
        states.edges_ii[:] = factor_graph.ii.cpu().tolist()
        states.edges_jj[:] = factor_graph.jj.cpu().tolist()

    if config["use_calib"]:
        factor_graph.solve_GN_calib()
    else:
        factor_graph.solve_GN_rays()
    if gs_queue is not None and gs_cfg is not None and gs_cfg.get("pose_sync_mode", "keyframe_only") == "keyframe_only":
        publish_gs_pose_updates(states, keyframes, gs_queue, factor_graph.get_unique_kf_idx())

    with states.lock:
        if len(states.global_optimizer_tasks) > 0:
            idx = states.global_optimizer_tasks.pop(0)


def enqueue_gs_keyframe(states, keyframes, gs_queue, force=False):
    if gs_queue is None:
        return
    kf_idx = len(keyframes) - 1
    if kf_idx < 0:
        return
    if (not force) and states.gs_last_keyframe_sent.value >= kf_idx:
        return
    kf = keyframes[kf_idx]
    msg = {
        "type": "keyframe",
        "keyframe_id": int(kf_idx),
        "T_WC": kf.T_WC.data.clone().cpu(),
        "img_shape": kf.img_shape.clone().cpu(),
        "X_canon": kf.X_canon.clone().cpu(),
        "C": kf.get_average_conf().clone().cpu(),
        "uimg": kf.uimg.clone().cpu(),
    }
    try:
        gs_queue.put_nowait(msg)
    except queue.Full:
        with states.lock:
            states.gs_queue_drops.value += 1
    else:
        with states.lock:
            states.gs_last_keyframe_sent.value = kf_idx


if __name__ == "__main__":
    mp.set_start_method("spawn")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_grad_enabled(False)
    device = "cuda:0"
    save_frames = False
    datetime_now = str(datetime.datetime.now()).replace(" ", "_")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="datasets/tum/rgbd_dataset_freiburg1_desk")
    parser.add_argument("--config", default="config/base.yaml")
    parser.add_argument("--save-as", default="default")
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--calib", default="")
    parser.add_argument("--gs-enable", action="store_true")
    parser.add_argument("--gs-export-format", choices=["splat", "ply"], default="")

    args = parser.parse_args()

    load_config(args.config)
    print(args.dataset)
    print(config)

    manager = mp.Manager()
    main2viz = new_queue(manager, args.no_viz)
    viz2main = new_queue(manager, args.no_viz)

    dataset = load_dataset(args.dataset)
    dataset.subsample(config["dataset"]["subsample"])
    h, w = dataset.get_img_shape()[0]

    if args.calib:
        with open(args.calib, "r") as f:
            intrinsics = yaml.load(f, Loader=yaml.SafeLoader)
        config["use_calib"] = True
        dataset.use_calibration = True
        dataset.camera_intrinsics = Intrinsics.from_calib(
            dataset.img_size,
            intrinsics["width"],
            intrinsics["height"],
            intrinsics["calibration"],
        )

    keyframes = SharedKeyframes(manager, h, w)
    states = SharedStates(manager, h, w)
    gs_shared_state = create_gaussian_shared_state(manager)
    gs_queue = None
    gs_proc = None

    if not args.no_viz:
        viz = mp.Process(
            target=run_visualization,
            args=(config, states, keyframes, main2viz, viz2main),
        )
        viz.start()

    model = load_mast3r(device=device)
    model.share_memory()

    has_calib = dataset.has_calib()
    use_calib = config["use_calib"]

    if use_calib and not has_calib:
        print("[Warning] No calibration provided for this dataset!")
        sys.exit(0)
    K = None
    if use_calib:
        K = torch.from_numpy(dataset.camera_intrinsics.K_frame).to(
            device, dtype=torch.float32
        )
        keyframes.set_intrinsics(K)

    # remove the trajectory from the previous run
    if dataset.save_results:
        save_dir, seq_name = eval.prepare_savedir(args, dataset)
        traj_file = save_dir / f"{seq_name}.txt"
        recon_file = save_dir / f"{seq_name}.ply"
        if traj_file.exists():
            traj_file.unlink()
        if recon_file.exists():
            recon_file.unlink()

    tracker = FrameTracker(model, keyframes, device)
    last_msg = WindowMsg()

    factor_graph = FactorGraph(model, keyframes, K, device)
    retrieval_database = load_retriever(model)
    gs_cfg = config.get("gaussian_mapping", {})
    gs_enabled = bool(gs_cfg.get("enabled", False) or args.gs_enable)
    if gs_enabled:
        gs_queue = manager.Queue(maxsize=int(gs_cfg.get("queue_size", 4)))
        gs_proc = mp.Process(
            target=run_gaussian_mapper,
            args=(gs_cfg, gs_queue, gs_shared_state),
        )
        gs_proc.start()

    i = 0
    fps_timer = time.time()

    frames = []

    while True:
        mode = states.get_mode()
        msg = try_get_msg(viz2main)
        last_msg = msg if msg is not None else last_msg
        if last_msg.is_terminated:
            states.set_mode(Mode.TERMINATED)
            break

        if last_msg.is_paused and not last_msg.next:
            states.pause()
            time.sleep(0.01)
            continue

        if not last_msg.is_paused:
            states.unpause()

        if i == len(dataset):
            states.set_mode(Mode.TERMINATED)
            break

        timestamp, img = dataset[i]
        if save_frames:
            frames.append(img)

        # get frames last camera pose
        T_WC = (
            lietorch.Sim3.Identity(1, device=device)
            if i == 0
            else states.get_frame().T_WC
        )
        frame = create_frame(i, img, T_WC, img_size=dataset.img_size, device=device)

        if mode == Mode.INIT:
            # Initialize via mono inference, and encoded features neeed for database
            X_init, C_init = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X_init, C_init)
            keyframes.append(frame)
            states.queue_global_optimization(len(keyframes) - 1)
            if gs_enabled and gs_cfg.get("update_on_keyframes_only", True):
                enqueue_gs_keyframe(states, keyframes, gs_queue)
            states.set_mode(Mode.TRACKING)
            states.set_frame(frame)
            i += 1
            continue

        if mode == Mode.TRACKING:
            add_new_kf, match_info, try_reloc = tracker.track(frame)
            if try_reloc:
                states.set_mode(Mode.RELOC)
            states.set_frame(frame)

        elif mode == Mode.RELOC:
            X, C = mast3r_inference_mono(model, frame)
            frame.update_pointmap(X, C)
            states.set_frame(frame)
            states.queue_reloc()
        else:
            raise Exception("Invalid mode")

        if add_new_kf:
            keyframes.append(frame)
            states.queue_global_optimization(len(keyframes) - 1)
            if gs_enabled and gs_cfg.get("update_on_keyframes_only", True):
                enqueue_gs_keyframe(states, keyframes, gs_queue)
                if int(gs_cfg.get("prune_every_n_keyframes", 0)) > 0:
                    kf_idx = len(keyframes) - 1
                    if kf_idx > 0 and kf_idx % int(gs_cfg["prune_every_n_keyframes"]) == 0:
                        try:
                            gs_queue.put_nowait({"type": "heavy_prune"})
                        except queue.Full:
                            pass

        if gs_enabled and torch.cuda.is_available():
            mem_gb = torch.cuda.memory_allocated() / (1024**3)
            if mem_gb > float(gs_cfg.get("memory_guard_gb", 7.0)) and bool(
                gs_cfg.get("heavy_prune_on_memory_guard", True)
            ):
                try:
                    gs_queue.put_nowait({"type": "heavy_prune"})
                except queue.Full:
                    pass

        if gs_enabled:
            with states.lock:
                states.gs_mapper_alive.value = int(gs_shared_state["mapper_alive"].value)
                states.gs_last_num_gaussians.value = int(gs_shared_state["num_gaussians"].value)
        run_backend(states, keyframes, gs_queue=gs_queue, gs_cfg=gs_cfg)

        # log time
        if i % 30 == 0:
            FPS = i / (time.time() - fps_timer)
            print(f"FPS: {FPS}")
        i += 1

    if dataset.save_results:
        save_dir, seq_name = eval.prepare_savedir(args, dataset)
        eval.save_traj(save_dir, f"{seq_name}.txt", dataset.timestamps, keyframes)
        eval.save_reconstruction(
            save_dir,
            f"{seq_name}.ply",
            keyframes,
            last_msg.C_conf_threshold,
        )
        eval.save_keyframes(
            save_dir / "keyframes" / seq_name, dataset.timestamps, keyframes
        )
        if gs_enabled and gs_queue is not None:
            export_format = args.gs_export_format or gs_cfg.get("export_format", "splat")
            ext = "npz" if export_format == "splat" else "ply"
            gs_output = save_dir / f"{seq_name}.{ext}"
            gs_queue.put({"type": "export", "path": str(gs_output), "format": export_format})
    if save_frames:
        savedir = pathlib.Path(f"logs/frames/{datetime_now}")
        savedir.mkdir(exist_ok=True, parents=True)
        for i, frame in tqdm.tqdm(enumerate(frames), total=len(frames)):
            frame = (frame * 255).clip(0, 255)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(f"{savedir}/{i}.png", frame)

    print("done")
    if gs_queue is not None:
        gs_queue.put({"type": "shutdown"})
    if gs_proc is not None:
        gs_proc.join()
    if not args.no_viz:
        viz.join()
