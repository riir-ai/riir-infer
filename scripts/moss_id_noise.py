"""Offline code-ID noise experiment. Run with the same dependencies as moss_trace."""

import sys
import tempfile
from copy import deepcopy
from pathlib import Path

from moss_trace import LOCAL, MODEL, Model_pb2, checked


def rewrite(blob):
    model = Model_pb2.Model.FromString(blob)
    function = model.mlProgram.functions["frame_16"]
    desc = next(f for f in model.description.functions if f.name == "frame_16")
    noise = next(x for x in function.inputs if x.name == "gumbel")
    description = next(x for x in desc.input if x.name == "gumbel")
    for i in range(16):
        inp = function.inputs.add()
        inp.CopyFrom(noise)
        inp.name = f"noise_{i}"
        dims = inp.type.tensorType.dimensions
        dims[0].constant.size = 1
        dims[1].constant.size = 1024
        arg = desc.input.add()
        arg.CopyFrom(description)
        arg.name = inp.name
        arg.type.multiArrayType.shape[:] = [1, 1024]
    function.inputs.remove(noise)
    desc.input.remove(description)
    (block,) = function.block_specializations.values()
    ops = list(block.operations)
    del block.operations[:]
    slices = {}
    count = 0
    for op in ops:
        if op.type == "slice_by_index" and op.inputs["x"].arguments[0].name == "gumbel":
            out = op.outputs[0]
            slices[out.name] = deepcopy(out)
            continue
        if op.type == "topk":
            top = op
        if op.type == "add":
            for arg in op.inputs.values():
                name = arg.arguments[0].name
                if name not in slices:
                    continue
                if top.outputs[0].name not in [v.arguments[0].name for v in op.inputs.values()]:
                    raise ValueError("unexpected score path")
                gather = block.operations.add()
                gather.type = "gather_along_axis"
                gather.inputs["x"].arguments.add().name = f"noise_{count}"
                gather.inputs["indices"].arguments.add().name = top.outputs[1].name
                gather.inputs["axis"].CopyFrom(top.inputs["axis"])
                gather.inputs["validate_indices"].CopyFrom(top.inputs["ascending"])
                result = gather.outputs.add()
                result.CopyFrom(slices.pop(name))
                result.name = f"noise_by_id_{count}"
                arg.arguments[0].name = result.name
                count += 1
        block.operations.append(op)
    if count != 16 or slices:
        raise ValueError("missing codebook")
    return model.SerializeToString(deterministic=True)


def main(root, dest):
    dest.mkdir(exist_ok=False)
    for name, pin in LOCAL.items():
        data = checked(root / "LocalDecoder.mlpackage" / name, pin)
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(rewrite(data) if name == MODEL else data)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--trace":
        from moss_trace import run
        with tempfile.TemporaryDirectory() as scratch:
            run(Path(sys.argv[2]), Path(sys.argv[3]), Path(scratch), rewrite)
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
