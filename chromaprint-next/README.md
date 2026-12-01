# chromaprint-next

A pure-Rust, drop-in replacement for [Chromaprint](https://github.com/acoustid/chromaprint), the audio fingerprinting library used by [AcoustID](https://acoustid.org).

Produces **bit-identical fingerprints** to the C reference implementation across all five algorithm variants.

**About 2x faster than C** — fingerprints 120 s of audio in 9.0 ms against the C reference library's (v1.6.2) 17.4 ms, and short clips up to 4x faster, even though the C version uses Apple's hardware-optimised Accelerate/vDSP for FFT (Test2, 44.1 kHz mono, Apple M1 Max).

## Usage

Add to your `Cargo.toml`:

```toml
[dependencies]
chromaprint-next = "0.1"
```

### One-shot fingerprinting

```rust
use chromaprint::{fingerprint_audio, Algorithm};

let samples: Vec<i16> = todo!("load PCM audio");
let result = fingerprint_audio(&samples, 44100, 2, Algorithm::default()).unwrap();

let encoded = result.encode();   // compressed base64 string
let hash = result.hash();        // SimHash for quick comparison
```

### Streaming API

```rust
use chromaprint::{Fingerprinter, Algorithm};

let mut fp = Fingerprinter::new(Algorithm::default());
fp.start(44100, 2).unwrap();

// Feed audio in chunks
// fp.feed(&chunk).unwrap();

fp.finish().unwrap();

let raw = fp.fingerprint();    // &[u32] sub-fingerprints
let encoded = fp.encode();     // compressed base64 string
let hash = fp.hash();          // SimHash
```

### Decode existing fingerprints

```rust
use chromaprint::decode_fingerprint;

let (raw, algorithm) = decode_fingerprint("AQAAEwkjrUmS...").unwrap();
```

### Match two fingerprints

Find which parts of two recordings are the same:

```rust
use chromaprint::{config, decode_fingerprint, match_fingerprints};

let (fp1, algorithm) = decode_fingerprint("AQAAEwkjrUmS...").unwrap();
let (fp2, _) = decode_fingerprint("AQAAEwkjrUmT...").unwrap();
let cfg = config::get_config(algorithm);

for s in match_fingerprints(&fp1, &fp2).unwrap() {
    println!(
        "{:.1}s-{:.1}s in A matches {:.1}s-{:.1}s in B (score {:.2}, lower is closer)",
        s.start1(cfg), s.end1(cfg), s.start2(cfg), s.end2(cfg), s.score,
    );
}
```

Both fingerprints must come from the same `Algorithm`.

## Features

- `parallel` — Enables batch fingerprinting via [rayon](https://github.com/rayon-rs/rayon)

```toml
[dependencies]
chromaprint-next = { version = "0.1", features = ["parallel"] }
```

## License

Most of this crate is licensed under the [MIT License](LICENSE-MIT). The resampler module (`src/audio/resample.rs`) is a port of FFmpeg's `av_resample` and is licensed under [LGPL-2.1-or-later](LICENSE-LGPL-2.1).

The combined work is therefore licensed as `MIT AND LGPL-2.1-or-later`.
