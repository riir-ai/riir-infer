#!/usr/bin/env bash
# Build four separate copies to avoid any extra dispatch in production or timing.
set -euo pipefail
cd "$(dirname "$0")/../.."
case $(uname -m) in arm64|aarch64) ;; *) echo 'requires AArch64' >&2; exit 1;; esac
dest=${1:?pass a new scratch directory}
mkdir "$dest"
dest=$(cd "$dest" && pwd)
flags=(--edition 2024 -C opt-level=3 -C codegen-units=1 -C target-cpu=native)
rustc -Vv
libs=()
for arm in base two positions four wide; do
    cp -R src "$dest/$arm"
    if [[ $arm != base ]]; then
        file="$dest/$arm/gemm.rs"
        # Require exactly one whole-line NT call site. Never redirect NN or ATA.
        [[ $(grep -c '^[[:space:]]*mk4x16($' "$file") == 1 ]]
        kernel=$arm
        case $arm in two) kernel='two::<1>';; wide) kernel='two::<4>';; esac
        sed "s/^\([[:space:]]*\)mk4x16(\$/\1tiles::$kernel(/" src/gemm.rs > "$file"
        grep -q "tiles::$kernel(" "$file"
        cp probes/neon/tiles.rs "$dest/$arm/tiles.rs"
        printf '\n#[allow(dead_code)]\n#[path = "tiles.rs"]\nmod tiles;\n' >> "$file"
    fi
    rustc "${flags[@]}" --crate-type=rlib --crate-name "$arm" "$dest/$arm/lib.rs" -o "$dest/lib$arm.rlib"
    libs+=(--extern "$arm=$dest/lib$arm.rlib")
done
rustc "${flags[@]}" "${libs[@]}" probes/neon/compare.rs -o "$dest/compare"
"$dest/compare"
