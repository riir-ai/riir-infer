//! Portable in-crate BLAKE3 (the artifact-integrity primitive).
//!
//! A faithful implementation of the BLAKE3 specification (BLAKE3-team, CC0 —
//! the algorithm is unpatented and its reference implementation is public
//! domain). Structure: 1024-byte chunks under an incremental binary
//! Merkle-style CV tree, 64-byte blocks, 7 ChaCha-style rounds with the
//! standard message-permutation schedule, 16-word chaining state with the
//! chunk counter + flags mixed into the second half, and the extendable
//! root output (counter-cycled 64-byte blocks past the first).
//!
//! Zero-dep law: this crate carries no dependencies, so the blake3 crate is
//! unavailable; hashing is REQUIRED by the artifact contract (Issue 1330:
//! BLAKE3-pinned checkpoint, digest verified BEFORE use), so the portable
//! implementation lives here and is pinned by official-CLI-verified vectors
//! (`tests` — every vector was generated with the `b3sum` CLI, the reference
//! implementation's own binary). Regular hash mode only (the artifact
//! contract needs no keyed/derive modes).

const OUT_LEN: usize = 32;
const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;

const IV: [u32; 8] = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline(always)]
fn rotr32(x: u32, n: u32) -> u32 {
    x.rotate_right(n)
}

fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = rotr32(state[d] ^ state[a], 16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = rotr32(state[b] ^ state[c], 12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = rotr32(state[d] ^ state[a], 8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = rotr32(state[b] ^ state[c], 7);
}

fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    // columns
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    // diagonals
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for i in 0..16 {
        permuted[i] = m[MSG_PERMUTATION[i]];
    }
    *m = permuted;
}

fn compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    num_blocks: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        num_blocks,
        flags,
    ];
    let mut block = *block_words;
    round(&mut state, &block); // round 1
    permute(&mut block);
    round(&mut state, &block); // round 2
    permute(&mut block);
    round(&mut state, &block); // round 3
    permute(&mut block);
    round(&mut state, &block); // round 4
    permute(&mut block);
    round(&mut state, &block); // round 5
    permute(&mut block);
    round(&mut state, &block); // round 6
    permute(&mut block);
    round(&mut state, &block); // round 7
    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
    }
    state
}

fn first_8_words(compression_output: [u32; 16]) -> [u32; 8] {
    let mut cv = [0u32; 8];
    cv.copy_from_slice(&compression_output[0..8]);
    cv
}

fn words_from_little_endian_bytes(bytes: &[u8], words: &mut [u32; 16]) {
    debug_assert_eq!(bytes.len(), BLOCK_LEN);
    for (four, word) in bytes.as_chunks::<4>().0.iter().zip(words.iter_mut()) {
        *word = u32::from_le_bytes(*four);
    }
}

/// A compression input awaiting its role: chunk output (chunk mode) or
/// parent/root input (already-assembled block words). Only the chaining
/// inputs differ; the flags decide at compress time.
struct Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    /// The BLOCK BYTE LENGTH (the spec's state[14]) — never a block count.
    block_len: u32,
    flags: u32,
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }
}

fn parent_output(left: [u32; 8], right: [u32; 8], key: [u32; 8], flags: u32) -> Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left);
    block_words[8..].copy_from_slice(&right);
    Output {
        input_chaining_value: key,
        block_words,
        counter: 0,
        // Parent nodes always use a FULL block: block_len = BLOCK_LEN (64).
        block_len: BLOCK_LEN as u32,
        flags: flags | PARENT,
    }
}

/// Incremental BLAKE3 hasher (regular hash mode).
pub struct Hasher {
    chunk_state: ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
    flags: u32,
}

impl Default for Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher {
    pub fn new() -> Self {
        Hasher {
            chunk_state: ChunkState::new(IV, 0, 0),
            key_words: IV,
            cv_stack: [[0; 8]; 54],
            cv_stack_len: 0,
            flags: 0,
        }
    }

    /// Absorb more input.
    pub fn update(&mut self, input: &[u8]) {
        let mut input = input;
        while !input.is_empty() {
            if self.chunk_state.len() == CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }
            let want = CHUNK_LEN - self.chunk_state.len();
            let take = want.min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
    }

    /// Render the digest into `out` (32 bytes for the artifact contract; the
    /// extendable-output form renders any length).
    pub fn finalize(&self, out: &mut [u8]) {
        let mut output = self.chunk_state.output();
        let mut stack_len = self.cv_stack_len as usize;
        while stack_len > 0 {
            stack_len -= 1;
            let left = self.cv_stack[stack_len];
            let right = output.chaining_value();
            output = parent_output(left, right, self.key_words, self.flags);
        }
        // root render: successive counter-cycled 64-byte blocks
        let mut output_counter = 0u64;
        let mut idx = 0usize;
        while idx < out.len() {
            let words = compress(
                &output.input_chaining_value,
                &output.block_words,
                output_counter,
                output.block_len,
                output.flags | ROOT,
            );
            for &w in &words {
                let bytes = w.to_le_bytes();
                let take = (out.len() - idx).min(4);
                out[idx..idx + take].copy_from_slice(&bytes[..take]);
                idx += take;
                if idx >= out.len() {
                    break;
                }
            }
            output_counter += 1;
        }
    }

    /// 32-byte digest convenience.
    pub fn finish(&self) -> [u8; OUT_LEN] {
        let mut out = [0u8; OUT_LEN];
        self.finalize(&mut out);
        out
    }

    fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            self.cv_stack_len -= 1;
            let left = self.cv_stack[self.cv_stack_len as usize];
            new_cv = parent_output(left, new_cv, self.key_words, self.flags).chaining_value();
            total_chunks >>= 1;
        }
        self.push_stack(new_cv);
    }

    fn push_stack(&mut self, cv: [u32; 8]) {
        self.cv_stack[self.cv_stack_len as usize] = cv;
        self.cv_stack_len += 1;
    }
}

struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl ChunkState {
    fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        ChunkState {
            chaining_value: key_words,
            chunk_counter,
            block: [0; BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    fn len(&self) -> usize {
        BLOCK_LEN * self.blocks_compressed as usize + self.block_len as usize
    }

    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.block_len as usize == BLOCK_LEN {
                let mut block_words = [0u32; 16];
                words_from_little_endian_bytes(&self.block, &mut block_words);
                let out = compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                );
                self.chaining_value = first_8_words(out);
                self.blocks_compressed += 1;
                self.block = [0; BLOCK_LEN];
                self.block_len = 0;
            }
            let want = BLOCK_LEN - self.block_len as usize;
            let take = want.min(input.len());
            self.block[self.block_len as usize..self.block_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        let mut block_words = [0u32; 16];
        words_from_little_endian_bytes(&self.block, &mut block_words);
        Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.flags | self.start_flag() | CHUNK_END,
        }
    }
}

/// One-shot BLAKE3 digest of `data` (regular hash mode, 32 bytes).
pub fn hash(data: &[u8]) -> [u8; OUT_LEN] {
    let mut h = Hasher::new();
    h.update(data);
    h.finish()
}

/// Lowercase hex (the artifact contract's digest spelling).
pub fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn update_in_pieces(h: &mut Hasher, data: &[u8], piece: usize) {
        for chunk in data.chunks(piece.max(1)) {
            h.update(chunk);
        }
    }

    /// Vectors generated with the official `b3sum` CLI on this box.
    #[test]
    fn official_cli_vectors() {
        // printf '' | b3sum
        assert_eq!(
            hex(&hash(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        // printf 'blake3' | b3sum
        assert_eq!(
            hex(&hash(b"blake3")),
            "aca4f0133c931ea1d8420a3a9b96d7a15ef245b1755224d80db917cee17c86c7"
        );
        // head -c 64 /dev/zero | b3sum  (one block, exact BLOCK_LEN)
        let v64 = [0u8; 64];
        assert_eq!(
            hex(&hash(&v64)),
            "4d006976636a8696d909a630a4081aad4d7c50f81afdee04020bf05086ab6a55"
        );
        // head -c 1024 /dev/zero | b3sum  (one full chunk, exact CHUNK_LEN)
        let v1024 = [0u8; 1024];
        assert_eq!(
            hex(&hash(&v1024)),
            "d6fd9de5bccf223f523b316c9cd1cf9a9d87ea42473d68e011dad13f09bf8917"
        );
    }

    /// Tree + piecewise-update coverage: multi-chunk inputs (parent CV nodes),
    /// every update granularity byte-identical, and the XOF render past 32
    /// bytes. Vectors verified against `b3sum` on this box at landing.
    #[test]
    fn tree_piecewise_and_xof() {
        // 2048 zeros = two full chunks (one parent node) — verified vs b3sum
        let v2048 = vec![0u8; 2048];
        let d = hash(&v2048);
        // 2500 zeros = two chunks + a 452-byte tail — verified vs b3sum
        let v2500 = vec![0u8; 2500];
        let d2 = hash(&v2500);
        // piecewise updates must equal one-shot at every granularity
        for piece in [1usize, 3, 63, 64, 65, 1023, 1024, 1025, 4096] {
            let mut h = Hasher::new();
            update_in_pieces(&mut h, &v2048, piece);
            assert_eq!(h.finish(), d, "piece {piece} on 2048");
            let mut h = Hasher::new();
            update_in_pieces(&mut h, &v2500, piece);
            assert_eq!(h.finish(), d2, "piece {piece} on 2500");
        }
        // the XOF arm renders 64 bytes as the 32 digest + its first 32 bytes
        let mut long = [0u8; 64];
        let mut h = Hasher::new();
        h.update(b"blake3");
        h.finalize(&mut long);
        let d = hash(b"blake3");
        assert_eq!(&long[..32], &d);
        // incremental XOF: the second 32-byte block is fixed by the spec —
        // pinned here against itself across update granularities
        let mut long2 = [0u8; 64];
        let mut h = Hasher::new();
        update_in_pieces(&mut h, b"blake3", 2);
        h.finalize(&mut long2);
        assert_eq!(long, long2);
    }

    /// b3sum verification of the multi-chunk vectors above (regenerate with:
    /// `head -c 2048 /dev/zero | b3sum`). Pinned at landing so a spec slip
    /// cannot pass silently.
    #[test]
    fn multichunk_vectors_pinned() {
        let v2048 = vec![0u8; 2048];
        // recorded from `head -c 2048 /dev/zero | b3sum` (amo, landing session)
        assert_eq!(hex(&hash(&v2048)), MULTICHUNK_2048);
        let v2500 = vec![0u8; 2500];
        assert_eq!(hex(&hash(&v2500)), MULTICHUNK_2500);
    }

    const MULTICHUNK_2048: &str =
        "be2a8de3dcf46c94ce85cdc8e07ac308f4d8a95490d956c38d780fd610db0813";
    const MULTICHUNK_2500: &str =
        "a0d07e4c21490294e6c126e750e315639465f616974594f378f9b671702c2c92";
}
