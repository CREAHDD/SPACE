import argparse
import copy
import json

from trainer import start


def _json_value(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _apply_overrides(config, overrides):
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must use key=value syntax: {item!r}")
        key, raw_value = item.split("=", 1)
        if not key:
            raise ValueError(f"Override key is empty: {item!r}")
        config[key] = _json_value(raw_value)


def _device_list(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    return [part.strip() for part in str(value).split(",") if part.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Run SPACE class-incremental learning experiments.")
    parser.add_argument("--config", required=True, help="Path to a SPACE JSON configuration.")
    parser.add_argument("--device", default="auto", help="auto, cpu, GPU index, or comma-separated GPU indices.")
    parser.add_argument("--seed", type=int, action="append", help="Run only this seed; repeat for multiple seeds.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a JSON field. Values are parsed as JSON when possible.",
    )
    parser.add_argument("--debug", action="store_true", help="Use one batch per epoch for a smoke run.")
    parser.add_argument("--save-checkpoint", action="store_true", help="Save a checkpoint after every task.")
    return parser.parse_args()


def main():
    cli = parse_args()
    with open(cli.config, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    _apply_overrides(config, cli.override)

    seeds = cli.seed if cli.seed is not None else config.get("seed", [0])
    if not isinstance(seeds, list):
        seeds = [seeds]

    for seed in seeds:
        run_args = copy.deepcopy(config)
        run_args.update(
            {
                "config": cli.config,
                "seed": int(seed),
                "device": _device_list(cli.device),
                "debug": bool(cli.debug),
                "save_checkpoint": bool(cli.save_checkpoint),
            }
        )
        start(run_args)


if __name__ == "__main__":
    main()
