"""
The ``jetank`` command line: commands, arguments and their help.

Layer: app
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Final

from jetank.app.pose_review import DEFAULT_PORT as REVIEW_PORT
from jetank.app.prelabel_command import DEFAULT_DRAFT_CONFIDENCE
from jetank.app.scene_review import DEFAULT_PORT as SCENE_REVIEW_PORT
from jetank.domain.measurement import DEFAULT_RELIABLE_RATE

DESCRIPTION: Final = "Command-line entry point: ``jetank <command>``."
DEFAULT_WARMUP_FRAMES: Final = 15
DEFAULT_MEASURE_S: Final = 10.0
DEFAULT_MEASURE_DIRECTORY: Final = Path("data/measurements")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jetank", description=DESCRIPTION)
    parser.add_argument("--config", type=Path, help="YAML configuration file")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("config", help="print the resolved configuration as JSON")

    snapshot = commands.add_parser("snapshot", help="capture one camera frame to an image file")
    snapshot.add_argument("output", type=Path, help="image path, e.g. frame.jpg")
    snapshot.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP_FRAMES,
        help="frames to discard first so auto-exposure can settle (default: %(default)s)",
    )

    commands.add_parser(
        "teleop", help="serve a remote-control web page (no authentication: trusted LAN only)"
    )
    commands.add_parser(
        "display", help="show hostname, IP address and battery on the OLED until Ctrl-C"
    )

    gripper = commands.add_parser(
        "gripper", help="read the gripper, or move it (then it goes limp again on exit)"
    )
    gripper.add_argument("action", choices=["status", "open", "close", "set"])
    gripper.add_argument(
        "opening", nargs="?", type=float, help="for 'set': 0.0 = closed ... 1.0 = open"
    )

    arm = commands.add_parser("arm", help="read the arm joints and the gripper (moves nothing)")
    arm.add_argument("action", choices=["status"])

    poses = commands.add_parser(
        "poses",
        help="taught grasp records: 'summary' prints which animals fit and poses for the config; "
        "'review' serves a page to look through, relabel and delete them (no robot needed)",
    )
    poses.add_argument("action", nargs="?", choices=["summary", "review"], default="summary")
    poses.add_argument(
        "--directory", type=Path, help="records directory (default: teach.directory)"
    )
    poses.add_argument(
        "--host",
        default="0.0.0.0",  # reachable from the LAN on purpose, like teleop
        help="'review': interface to listen on (default: %(default)s; 127.0.0.1 = this machine)",
    )
    poses.add_argument(
        "--port", type=int, default=REVIEW_PORT, help="'review': TCP port (default: %(default)s)"
    )
    scenes = commands.add_parser(
        "scenes",
        help="recorded scenes: 'summary' counts them per room, light and with or without toy "
        "animals; 'review' serves a page to fix their labels and delete them (no robot needed); "
        "'export' copies the images into the labelling folder; 'prelabel' lets the camera "
        "model draft drawings for the images not labelled yet",
    )
    scenes.add_argument(
        "action",
        nargs="?",
        choices=["summary", "review", "export", "prelabel"],
        default="summary",
    )
    scenes.add_argument(
        "--directory", type=Path, help="scenes directory (default: scenes.directory)"
    )
    scenes.add_argument(
        "--host",
        default="0.0.0.0",  # reachable from the LAN on purpose, like teleop
        help="'review': interface to listen on (default: %(default)s; 127.0.0.1 = this machine)",
    )
    scenes.add_argument(
        "--port",
        type=int,
        default=SCENE_REVIEW_PORT,
        help="'review': TCP port (default: %(default)s)",
    )
    scenes.add_argument(
        "--to",
        type=Path,
        help="'export', 'prelabel': labelling folder (default: dataset.labelling_directory)",
    )
    scenes.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_DRAFT_CONFIDENCE,
        help="'prelabel': draft boxes scoring at least this (default: %(default)s)",
    )
    analyze = commands.add_parser(
        "analyze",
        help="run the camera model (detector config) on saved images; moves nothing",
    )
    analyze.add_argument("images", nargs="+", type=Path, help="JPEG/PNG files, e.g. scenes")
    analyze.add_argument(
        "--output", type=Path, help="write the images with floor and detections drawn here"
    )
    measure = commands.add_parser(
        "measure",
        help="perception speed, delay and detection range: holds the arm in the search pose "
        "and runs the camera model for each distance to a toy that you type in (never drives); "
        "'--report' prints the saved results without the robot",
    )
    measure.add_argument(
        "--duration",
        type=float,
        default=DEFAULT_MEASURE_S,
        help="seconds per distance (default: %(default)s)",
    )
    measure.add_argument(
        "--label",
        help="detection label to measure (default: the toy model's first non-floor class)",
    )
    measure.add_argument(
        "--note", default="", help="stored with every run, e.g. 'carpet, daylight, cow'"
    )
    measure.add_argument(
        "--pose",
        default="search",
        help="arm pose to hold (default: %(default)s); 'none' leaves the arm limp",
    )
    measure.add_argument(
        "--directory",
        type=Path,
        default=DEFAULT_MEASURE_DIRECTORY,
        help="results directory (default: %(default)s)",
    )
    measure.add_argument(
        "--reliable",
        type=float,
        default=DEFAULT_RELIABLE_RATE,
        help="share of confirmed frames for a reliable distance (default: %(default)s)",
    )
    measure.add_argument(
        "--report", action="store_true", help="print the saved results; opens no hardware"
    )
    face = commands.add_parser(
        "face",
        help="turn in place until the nearest toy is straight ahead, then stop (M2); "
        "MOVES THE TRACKS: test with them lifted first",
    )
    face.add_argument(
        "--label",
        help="detection label of the toys (default: the toy model's first non-floor class)",
    )
    face.add_argument(
        "--pose",
        default="search",
        help="arm pose to hold (default: %(default)s); 'none' leaves the arm limp",
    )
    face.add_argument("--repeat", action="store_true", help="after each attempt, Enter faces again")
    face.add_argument(
        "--forward",
        type=float,
        help="forward command 0-1 added to every turn (default: facing.turn_forward): 0 turns "
        "in place, the turn command pivots on the inner track, more drives an arc; MOVES "
        "THE ROBOT FORWARD: clear the area",
    )
    face.add_argument(
        "--calibrate",
        action="store_true",
        help="instead: measure the turn rate, one full turn left and one right, with a toy "
        "in view; results are appended to <directory>/turn_rate.jsonl",
    )
    face.add_argument(
        "--speed",
        type=float,
        help="turn command 0-1 (default: facing.turn_speed); with --calibrate, measure the "
        "rate at this command",
    )
    face.add_argument(
        "--note", default="", help="with --calibrate: stored with every result, e.g. 'carpet'"
    )
    face.add_argument(
        "--directory",
        type=Path,
        default=DEFAULT_MEASURE_DIRECTORY,
        help="with --calibrate: where the results file is (default: %(default)s)",
    )
    approach = commands.add_parser(
        "approach",
        help="face the nearest toy, then drive up to it until it is in the grasp zone, then "
        "stop (M3); DRIVES THE ROBOT, no obstacle check: clear the area",
    )
    approach.add_argument(
        "--label",
        help="detection label of the toys (default: the toy model's first non-floor class)",
    )
    approach.add_argument(
        "--pose",
        default="search",
        help="arm pose to hold (default: %(default)s); 'none' leaves the arm limp",
    )
    approach.add_argument(
        "--repeat", action="store_true", help="after each attempt, Enter approaches again"
    )
    grasp = commands.add_parser(
        "grasp",
        help="face and approach the nearest toy, grasp it and check that it came off the "
        "floor, then put it back (M4); a miss is tried again; every attempt is saved in the "
        "animal's folder under grasp.memory_directory; DRIVES THE ROBOT AND "
        "MOVES THE ARM: clear the area",
    )
    grasp.add_argument(
        "--animal",
        default="unknown",
        help="which toy it is, e.g. 'cow': the folder the attempt is saved in (default: "
        "%(default)s)",
    )
    grasp.add_argument(
        "--label",
        help="detection label of the toys (default: the toy model's first non-floor class)",
    )
    grasp.add_argument("--floor", help="floor type for the records, e.g. 'tile' or 'carpet'")
    grasp.add_argument(
        "--tries",
        type=int,
        help="grasps per run, the first included; 1 = no automatic retry (default: "
        "grasp.max_tries)",
    )
    grasp.add_argument("--repeat", action="store_true", help="after each run, Enter starts another")
    grasp.add_argument(
        "--deliver",
        action="store_true",
        help="carry a lifted toy to the drop-off marker and put it down there (M5)",
    )
    commands.add_parser(
        "deliver",
        help="try the way to the drop-off with empty jaws: find the marker, drive there, go "
        "through putting a toy down, back away (M5); DRIVES THE ROBOT AND MOVES THE ARM: clear "
        "the area",
    )
    runs = commands.add_parser(
        "runs",
        help="the recorded grasp runs: 'list' them, 'show' one step by step, or 'note' what you "
        'saw, e.g. jetank runs note "gripped by the neck"',
    )
    runs.add_argument("action", choices=["list", "show", "note"])
    runs.add_argument("text", nargs="?", help="the note")
    runs.add_argument("--run", help="ID of the run (default: the last one)")
    dataset = commands.add_parser(
        "dataset",
        help="'build': check the outlines drawn on the exported scenes and write the YOLO "
        "segmentation dataset for training",
    )
    dataset.add_argument("action", choices=["build"])
    dataset.add_argument("--scenes", type=Path, help="scenes directory (default: scenes.directory)")
    dataset.add_argument(
        "--labelling",
        type=Path,
        help="folder with the drawings (default: dataset.labelling_directory)",
    )
    dataset.add_argument(
        "--to", type=Path, help="dataset folder to write (default: dataset.directory)"
    )
    return parser
