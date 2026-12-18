#!/usr/bin/env bash
# Run in a quiet exclusive lane with --time, otherwise parity only.
# Instrument only an archived zero-dependency crate. The bank is scoped to
# one immutable model and cleared before its parameters can be dropped.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
if [[ $# -gt 1 || ( $# == 1 && $1 != --time ) ]]; then exit 2; fi
test "$(uname -m)" = arm64
dir=$(mktemp -d /tmp/whole1334.XXXXXXXX)
trap 'rm -rf "$dir"' EXIT
git archive 6e533dc55:crates/riir-infer-bytepatch | tar xf - -C "$dir"
export RUSTUP_TOOLCHAIN=1.99.0 THREADS=1 CARGO_TARGET_DIR="$dir/target"
cd "$dir"
sed -i '' 's/use crate::gemm::{gemm_nn, gemm_nt};/use crate::gemm::{gemm_nn, probe as gemm_nt};/' src/cpd.rs
sed -i '' 's/use crate::gemm::gemm_nt;/use crate::gemm::probe as gemm_nt;/' src/megabyte.rs
cat >>src/gemm.rs <<'EOF'

use std::{cell::RefCell,collections::HashMap};
type Bank=HashMap<(usize,usize,usize),PackedNt16>;
thread_local! {
 static BANK:RefCell<Bank>=RefCell::default();
 static MODE:std::cell::Cell<u8>=const{std::cell::Cell::new(0)};
}
pub fn mode(x:u8){ MODE.set(x); }
pub fn clear(){ BANK.with_borrow_mut(|b|b.clear()); }
pub fn stats()->(usize,usize){ BANK.with_borrow(|b|(b.len(),b.values().map(|v|v.wpf.len()*4).sum())) }
pub fn probe(a:&[f32],w:&[f32],m:usize,k:usize,n:usize,c:&mut [f32],th:usize) {
 let key=(w.as_ptr() as usize,k,n);
 match MODE.get() {
  0=>gemm_nt(a,w,m,k,n,c,th),
  1=>BANK.with_borrow_mut(|b|{
   let p=b.entry(key).or_insert_with(||PackedNt16::pack(w,k,n));
   assert_eq!(p.wpf,pack_nt16(w,k,n));
   gemm_nt_packed(a,w,p,m,k,n,c,th)
  }),
  _=>BANK.with_borrow(|b|gemm_nt_packed(a,w,&b[&key],m,k,n,c,th))
 }
}
EOF
cat >examples/whole.rs <<'EOF'
use riir_infer_bytepatch::{cpd::Cpd,megabyte::Mega,gemm::*,rng::Rng};
use std::{hint::black_box,time::Instant};
fn cell(name:&str,mut f:impl FnMut()->(Vec<u8>,Vec<f32>),timed:bool){
 clear();mode(0);let reference=f(); assert!(!reference.0.is_empty()&&!reference.1.is_empty()&&reference.1.iter().all(|x|x.is_finite()));
 for arm in [1,2]{
  mode(arm); let actual=f(); assert_eq!(actual.0,reference.0);assert!(actual.1.iter().map(|x|x.to_bits()).eq(reference.1.iter().map(|x|x.to_bits())));
 }
 let (packs,bytes)=stats(); assert!(packs>0&&bytes>0);
 println!("{name} parity pass bytes={bytes} packs={packs} logits={}",reference.1.len());
 if timed{
 let mut pairs=Vec::new();
 for i in 0..21{
 let mut ns=[0.0;2];
 for j in 0..2{
 let index=(i+j)%2;mode((index*2) as u8);
 let start=Instant::now();
 for _ in 0..32{black_box(black_box(&mut f)());}
 ns[index]=start.elapsed().as_nanos() as f64/32.;
 }
 assert!(ns[0]>0.&&ns[1]>0.);
 pairs.push(ns[1]/ns[0]);
 }
 pairs.sort_by(f64::total_cmp);
 println!("{name} median packed/plain={} wins={}/21",pairs[10],pairs.iter().filter(|&&x|x<1.).count());
 }
 mode(0);clear();
}
fn main(){
 let timed=std::env::args().any(|a|a=="--time");
 let mut r=Rng::new(1334);
 let c=Cpd::new(Default::default(),&mut r);
 let h=r.normal_vec(c.cfg.d_model,1.);
 cell("cpd",||c.step_generate(&mut c.new_cache(),black_box(&h),b"a",0.,0,&mut Rng::new(4),Some(false),None),timed);
 let g=Mega::new(Default::default(),&mut r);
 let h=r.normal_vec(2*g.cfg.d_model,1.);
 cell("mega",||{
 let mut t=vec![0;2*g.cfg.k]; let mut scores=Vec::new();
 for j in 0..g.cfg.k{
 let y=g.forward(black_box(&h),1,2,&t);
 let row=&y[256*j..256*(j+1)];
 t[g.cfg.k+j]=(0..256).reduce(|a,b|if row[b]>row[a]{b}else{a}).unwrap() as u8;
 scores.extend_from_slice(row);
 }
 (t,scores)
 },timed)
}
EOF
rustfmt --edition 2024 examples/whole.rs src/gemm.rs
cargo refine fix --no-verify examples/whole.rs
cargo clippy --offline --example whole -- -D warnings
cargo build --offline --release --example whole
target/release/examples/whole
if [[ ${1:-} == --time ]]; then
    for run in 1 2; do
        echo "run $run"
        "$root/../riir-reflex/scripts/bench_preflight.sh"
        target/release/examples/whole --time
    done
fi
