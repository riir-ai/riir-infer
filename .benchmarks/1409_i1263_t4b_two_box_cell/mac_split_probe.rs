use std::io::{Read,Write,IoSlice};use std::time::Instant;
// Same shape as TcpTransport::send_frame: 64 frames of 512x5120 f32, keyed BLAKE3 then vectored write.
fn main(){
 let n=512*5120*4usize; let mut p=vec![0u8;n]; let mut x=1u64;
 for b in p.iter_mut(){x^=x<<13;x^=x>>7;x^=x<<17;*b=x as u8;}
 let key=[7u8;32];
 let mac=|c:u64,p:&[u8]|{let mut h=blake3::Hasher::new_keyed(&key);h.update(&[0,1]);h.update(&c.to_le_bytes());h.update(p);h.finalize()};
 for r in 0..5{
  let t=Instant::now();let mut s=0u8;for c in 0..64{s^=mac(c,&p).as_bytes()[0];}
  let m=t.elapsed().as_secs_f64()*1e3;
  let l=std::net::TcpListener::bind("127.0.0.1:0").unwrap();let a=l.local_addr().unwrap();
  let j=std::thread::spawn(move||{let(mut k,_)=l.accept().unwrap();let mut b=vec![0u8;n];let mut t=0usize;loop{match k.read(&mut b){Ok(0)|Err(_)=>break,Ok(q)=>t+=q}}t});
  let mut k=std::net::TcpStream::connect(a).unwrap();k.set_nodelay(true).unwrap();
  let t=Instant::now();
  for _ in 0..64{let mut o=0;while o<n{o+=k.write_vectored(&[IoSlice::new(&p[o..])]).unwrap();}}
  let w=t.elapsed().as_secs_f64()*1e3;drop(k);let got=j.join().unwrap();
  println!("round {r}: mac {m:.1} ms, loopback write {w:.1} ms (bytes {got}, x{s})");
 }}
