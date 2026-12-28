"""Witness VFX offline pipeline. Run with pipeline/.venv/bin/python."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("generate-sample", help="film a synthetic .witness take")
    sample.add_argument("--out", type=Path, required=True)
    sample.add_argument("--frames", type=int, default=48)
    for name, text in (("calibrate", "solve the rig offset and audio sync"), ("render-bg", "render Cycles backgrounds and light probes"),
                       ("roto", "pull alpha mattes without a green screen"), ("relight-composite", "relight, composite and write the viewer pack")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--take", type=Path, required=True)
        if name == "render-bg":
            command.add_argument("--scenes", default="workshop,canyon,nebula")
            command.add_argument("--samples", type=int, default=24)
    options = parser.parse_args()
    if options.command == "generate-sample":
        from sample import generate
        generate(options.out, options.frames)
    elif options.command == "calibrate":
        from calibrate import calibrate
        calibrate(options.take)
    elif options.command == "render-bg":
        from render_bg import render_backgrounds
        render_backgrounds(options.take, options.scenes.split(","), options.samples)
    elif options.command == "roto":
        from roto import roto
        roto(options.take)
    else:
        from relight import relight_composite
        relight_composite(options.take)


if __name__ == "__main__":
    main()
