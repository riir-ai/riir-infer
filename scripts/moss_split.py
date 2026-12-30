"""Offline 1392 experiment. uv run --with coremltools==9.0 --with blake3 scripts/moss_split.py ROOT NEW_ROOT"""

import blake3
import sys
from pathlib import Path

from coremltools.proto import FeatureTypes_pb2, Model_pb2

PACKAGE = "GlobalDecoder.mlpackage"
DATA = "Data/com.apple.CoreML/"
MODEL = DATA + "model.mlmodel"
PINS = {
    "Manifest.json": "bb9c1200d2906498d54e66a5c20c1ad00cab8fec85017fcca6f2a0b3783f1e1f",
    MODEL: "5d10eca5fb1efe74596907af10e196ef4aa3f27c5f3aef3eadbabae630576a26",
    DATA + "weights/weight.bin": "2b7aebfedb16ce628b9ecfff0abbf9b77a40a81a9c168ba2f3404c67b403c60d",
}


def split(blob):
    model = Model_pb2.Model.FromString(blob)
    for desc in model.description.functions:
        fn = model.mlProgram.functions[desc.name]
        (block,) = fn.block_specializations.values()
        ops = [op for op in block.operations if op.type != "const"]
        if [op.type for op in ops[:6]] != [
            "add", "greater_equal", "add", "select", "gather", "reduce_sum"
        ]:
            raise ValueError(desc.name)
        gathered = ops[4].outputs[0]
        shape = [dim.constant.size for dim in gathered.type.tensorType.dimensions]
        if shape != [*desc.input[0].type.multiArrayType.shape, 768]:
            raise ValueError(shape)
        # Keep the original SSA name so consumers and reduction order stay intact.
        fn.inputs[0].CopyFrom(gathered)
        desc.input[0].name = gathered.name
        tensor = desc.input[0].type.multiArrayType
        tensor.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT16
        tensor.shape[:] = shape
        for op in ops[:5]:
            block.operations.remove(op)
        used = {a.name for op in block.operations for arg in op.inputs.values()
                for a in arg.arguments}
        for op in list(block.operations):
            if op.type == "const" and op.outputs[0].name not in used:
                block.operations.remove(op)
    return model.SerializeToString(deterministic=True)


def main(root, target):
    dest = target / PACKAGE
    dest.mkdir(parents=True, exist_ok=False)
    for name, expected in PINS.items():
        data = (root / PACKAGE / name).read_bytes()
        if blake3.blake3(data).hexdigest() != expected:
            raise ValueError(f"wrong source digest for {name}")
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            out.write(split(data) if name == MODEL else data)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
