"""CLI interface to the video processing backend.

Terminal sends commands to the video processing backend via REST API. To perform
video processing tasks, a configuration YAML file has to be provided.
"""

from pathlib import Path
import os
import sys
import yaml
import json
import logging
import argparse
import subprocess

from extractor.common import get_group_name, merge_dicts, remove_none, \
    replace_empty_fields
from extractor.preprocessing import split_tiffs, interpolation
from extractor import tracking, quadrilaterals, cropping



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(command):
    proc = subprocess.Popen(command, shell=isinstance(command, str), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        sys.stdout.write(line.decode("utf-8"))
    if proc.wait() != 0:
        raise RuntimeError("OpenSfM reconstruction failed; see command output")


def main(work_dir, observer=None, tasks=None):
    # An optional observer measures the same calls used by the regular CLI.
    def run_stage(name, function, *args, **kwargs):
        if observer is None:
            return function(*args, **kwargs)
        return observer.call(name, function, *args, **kwargs)


    # load config file
    config = yaml.safe_load(open(os.path.join(work_dir, "config.yml"), "r"))
    tasks = config["tasks"] if tasks is None else tasks
    logger.info("The following tasks will be run: {}".format(tasks))

    # Check optional native dependencies before expensive segmentation or output replacement.
    native_imports = []
    if any(task.startswith("opensfm_") for task in (tasks or [])):
        native_imports.append("from opensfm import pyfeatures, pygeometry, pybundle")
    if "refine_triangulation" in (tasks or []):
        native_imports.append("import g2o")
    if native_imports:
        opensfm_root = Path(__file__).resolve().parent / "extractor/mapping/OpenSfM"
        check = subprocess.run(
            [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(opensfm_root)!r}); " + "; ".join(native_imports)],
            capture_output=True, text=True,
        )
        if check.returncode:
            raise RuntimeError(
                "Native mapping dependencies are missing or incompatible with this Python. "
                "Run bash scripts/setup.sh (or python scripts/install_native.py after installing "
                "the OS build packages). Use --tasks to run extraction only.\n" + check.stderr
            )

    default_settings = yaml.safe_load(open(Path(__file__).resolve().with_name("defaults.yml"), "r"))

    for videogroup in config["groups"]:
        group_name = get_group_name(videogroup)

        # IR/RGB selection
        try:
            ir_or_rgb = videogroup["ir_or_rgb"]
            assert ir_or_rgb in ["ir", "rgb"], "Unknown image mode selection {}".format(ir_or_rgb)
        except KeyError:  # for backward compatibility
            ir_or_rgb = "ir"
        logger.info("Selected {} frames for processing".format(ir_or_rgb.upper()))

        # load algorithm settings and merged with defaults
        try:
            settings = videogroup["settings"]
        except KeyError:
            settings = {}

        replace_empty_fields(default_settings)
        settings = merge_dicts(default_settings, remove_none(settings))

        # write dataset version info into workdir
        os.makedirs(os.path.join(work_dir, group_name), exist_ok=True)
        version_info = {
            "dataset_version": "v2"
        }
        json.dump(version_info, open(os.path.join(work_dir, group_name, "version.json"), "w"))

        if tasks is None:
            continue

        # split video sequences into frames
        if "split_sequences" in tasks:
            logger.info("Splitting raw video files into individual frames")
            video_dir = os.path.join(work_dir, group_name, "videos")
            output_dir = os.path.join(work_dir, group_name, "splitted")
            run_stage("split_sequences", split_tiffs.run, video_dir, output_dir, **settings["split_sequences"])

        # piecewise linear interpolation of low-frequency GPS measurements
        if "interpolate_gps" in tasks:
            logger.info("Interpolating GPS trajectory")
            frames_root = os.path.join(work_dir, group_name, "splitted")
            run_stage("interpolate_gps", interpolation.run, frames_root, **settings["interpolate_gps"])

        # segment PV modules
        if "segment_pv_modules" in tasks:
            from extractor.segmentation import inference
            logger.info("Segmenting PV modules")
            frames_root = os.path.join(work_dir, group_name, "splitted")
            output_dir = os.path.join(work_dir, group_name, "segmented")
            run_stage("segment_pv_modules", inference.run, frames_root, output_dir, ir_or_rgb,
                **settings["segment_pv_modules"])

        # track PV modules in subsequent frames
        if "track_pv_modules" in tasks:
            logger.info("Tracking PV modules in subsequent frames")
            frames_root = os.path.join(work_dir, group_name, "splitted")
            inference_root = os.path.join(work_dir, group_name, "segmented")
            output_dir = os.path.join(work_dir, group_name, "tracking")
            run_stage("track_pv_modules", tracking.run, frames_root, inference_root, output_dir,
                ir_or_rgb, **settings["track_pv_modules"])

        # compute module corners
        if "compute_pv_module_quadrilaterals" in tasks:
            logger.info("Estimating bounding quadrilaterals for PV modules")
            frames_root = os.path.join(work_dir, group_name, "splitted")
            inference_root = os.path.join(work_dir, group_name, "segmented")
            tracks_root = os.path.join(work_dir, group_name, "tracking")
            output_dir = os.path.join(work_dir, group_name, "quadrilaterals")
            run_stage("compute_pv_module_quadrilaterals", quadrilaterals.run, frames_root, inference_root, tracks_root,
                output_dir, ir_or_rgb, **settings["compute_pv_module_quadrilaterals"])

        # prepare data for 3D reconstruction with OpenSfM
        if "prepare_opensfm" in tasks:
            from extractor.mapping import prepare_opensfm
            for cluster in videogroup["clusters"]:
                logger.info("Preparing data for OpenSfM reconstruction")
                frames_root = os.path.join(work_dir, group_name, "splitted")
                calibration_root = videogroup["cam_params_dir"]
                output_dir = os.path.join(work_dir, group_name, "mapping")
                opensfm_settings = settings["opensfm"]
                run_stage("prepare_opensfm", prepare_opensfm.run, cluster, frames_root, calibration_root,
                    output_dir, opensfm_settings, ir_or_rgb,
                    **settings["prepare_opensfm"])

        # run OpenSfM for 3D reconstruction
        opensfm_tasks = [
            "opensfm_extract_metadata",
            "opensfm_detect_features",
            "opensfm_match_features",
            "opensfm_create_tracks",
            "opensfm_reconstruct"
        ]
        if any([t in opensfm_tasks for t in tasks]):
            opensfm_bin = str(Path(__file__).resolve().parent / "extractor/mapping/OpenSfM/bin/opensfm_main.py")
            for cluster in videogroup["clusters"]:
                mapping_root = os.path.join(
                    work_dir, group_name, "mapping",
                    "cluster_{:06d}".format(cluster["cluster_idx"]))

                # determine which OpenSfM commands to run
                for task in tasks:
                    if task[:7] == "opensfm":
                        logger.info("Running %s", task)
                        command = [sys.executable, opensfm_bin, task[8:], mapping_root]
                        run_stage(task, run_command, command)

        if "triangulate_pv_modules" in tasks:
            from extractor.mapping import triangulate_modules
            mapping_root = os.path.join(work_dir, group_name, "mapping")
            tracks_root = os.path.join(work_dir, group_name, "tracking")
            quads_root = os.path.join(work_dir, group_name, "quadrilaterals")
            run_stage("triangulate_pv_modules", triangulate_modules.run, mapping_root, tracks_root, quads_root,
                **settings["triangulate_pv_modules"])

        if "refine_triangulation" in tasks:
            from extractor.mapping import refine_triangulation
            mapping_root = os.path.join(work_dir, group_name, "mapping")
            run_stage("refine_triangulation", refine_triangulation.run, mapping_root, **settings["refine_triangulation"])

        if "crop_pv_modules" in tasks:
            logger.info("Cropping PV module patches")
            frames_root = os.path.join(work_dir, group_name, "splitted")
            quads_root = os.path.join(work_dir, group_name, "quadrilaterals")
            mapping_root = os.path.join(work_dir, group_name, "mapping")
            output_dir = os.path.join(work_dir, group_name, "patches")
            run_stage("crop_pv_modules", cropping.run, frames_root, quads_root, mapping_root, output_dir,
                ir_or_rgb, **settings["crop_pv_modules"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('workdir', type=str,
        help="Path of to the working directory.")
    parser.add_argument('--tasks', nargs='+',
        help="Run only these tasks in pipeline order (overrides config.yml).")
    args = parser.parse_args()

    main(args.workdir, tasks=args.tasks)
