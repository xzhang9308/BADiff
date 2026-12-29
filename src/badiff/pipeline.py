# Copyright (c) NTUITIVE. All rights reserved.
# Licensed under the NTUitive Dual License Agreement.
# Non-Commercial Use Only.
# See LICENSE for details.

"""Joint training across sampling grids and rate budgets."""

from functools import partial
import gc
import json
from time import monotonic

import torch

from . import shared as run
from .common import ALLOWED, GRIDS, STAGE, TEST
from .protocol import check_state


def export():
    """Validate a single set of parameters on all inference grids before publication."""
    from .calibration import decision

    if run.rank != 0:
        return
    state = dict(
        **run.read("joint"),
        stop=run.read("final_stop"),
        family=run.FAMILY,
        dataset=run.DATASET,
        recipe=run.binding(),
        train_grids=list(GRIDS),
        byte_range=[ALLOWED.start, ALLOWED.stop - 1],
    )
    check_state(state, run.binding(), run.FAMILY, run.DATASET)
    views = run.engines(state, grids=TEST, testing=True)
    for steps, engine in views.items():
        engine.policy.check_grid(engine.native)
        decision(state["stop"], steps, run.DEVICE)
    run.save("shared", state)


def restore(steps):
    """Restore only the requested grid, using the same weights and stopping rule."""
    from .calibration import decision

    state = run.read("shared")
    check_state(state, run.binding(), run.FAMILY, run.DATASET)
    engine = run.engines(state, grids=(steps,), testing=True)[steps]
    engine.policy.check_grid(engine.native)
    return engine, decision(state["stop"], steps, run.DEVICE)


def stages():
    from . import calibration, joint, routing, teachers, warmup

    # A completed output supersedes its temporary trajectory caches. When only
    # part of a collection exists, each worker validates and fills its shard.
    yield "warm", (teachers.collect, warmup.warm)
    for i in (1, 2):
        yield f"route{i}", (partial(routing.collect, i), partial(routing.fit, i))
    yield "initial", (joint.initialize,)
    yield "stop", (calibration.capture, calibration.fit)
    yield "joint", (joint.capture, joint.fit)
    yield "final_stop", (partial(calibration.capture, True), partial(calibration.fit, True))
    yield "shared", (export,)


def execute(name, action):
    torch.manual_seed(STAGE)
    start = monotonic()
    if run.rank == 0:
        print("Starting", name, flush=True)
    action()
    run.barrier()
    gc.collect()
    if run.DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    if run.rank == 0:
        with (run.ROOT / "stages.jsonl").open("a") as log:
            log.write(json.dumps(dict(stage=name, seconds=monotonic() - start)) + "\n")


def start():
    if run.present("shared"):
        check_state(run.read("shared"), run.binding(), run.FAMILY, run.DATASET)
        return
    for output, actions in stages():
        if run.present(output):
            continue
        for action in actions:
            fn = action.func if isinstance(action, partial) else action
            execute(f"{output}/{fn.__name__}", action)
        if not run.present(output):
            raise RuntimeError(f"Training did not produce {output}")
    if run.rank == 0:
        print("Completed", run.path("shared"), flush=True)
