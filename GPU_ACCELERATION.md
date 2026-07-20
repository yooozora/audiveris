# Experimental OpenCL morphology acceleration

This fork accelerates the full-page gray-level closing used while detecting beams. The reference
Java implementation remains available and is always the fallback. No CUDA toolkit is required;
the implementation uses the OpenCL runtime supplied by the GPU driver through JOCL 2.0.6.

This is deliberately a narrow first step. Profiling showed that moving Audiveris' small neural
network to a GPU would not be useful, while `MorphoProcessor.close(ByteProcessor)` was the largest
single method on the bundled sample page.

## Backend control

Use one Audiveris constant:

```text
-constant org.audiveris.omr.image.MorphoProcessor.backend=AUTO
```

The accepted values are:

- `AUTO` (default): try OpenCL for images containing at least 1,000,000 pixels.
- `CPU`: always use the reference Java implementation.
- `OPENCL`: prefer OpenCL for eligible images.

Both `AUTO` and `OPENCL` fall back to CPU if a GPU, OpenCL driver, native binding, program build, or
kernel invocation is unavailable. Small glyph images stay on the CPU to avoid transfer and dispatch
overhead. The eligibility threshold can be adjusted separately with:

```text
-constant org.audiveris.omr.image.MorphoProcessor.minOpenClPixels=1000000
```

Each eligible closing operation writes a compact timing record to the Audiveris log. For example:

```text
Morphology backend=OPENCL requested=OPENCL device="NVIDIA GeForce RTX 4080" pixels=8412450 initMs=135.752 uploadMs=1.448 dilationMs=0.902 erosionMs=0.872 downloadMs=0.702 hostCopyMs=1.775 totalMs=142.154
```

`totalMs` is accelerator wall time, including initialization, buffer setup/cleanup, and the atomic
host copies that protect CPU fallback. The equivalent CPU record includes the requested backend,
pixel count, and total time. This makes it possible for an external caller such as Score2DAW to
confirm the effective backend and collect A/B timings without parsing the complete processing log.

## Build and run the bundled one-page benchmark

Audiveris currently requires a full JDK 25 to build:

```powershell
$env:JAVA_HOME = 'C:\path\to\jdk-25'
.\gradlew.bat :app:test :app:installDist
```

The benchmark script uses page 1 of the repository's bundled `SchbAvMaSample.pdf`, creates a fresh
temporary/output directory for every run, fixes the OpenCL eligibility threshold, enables the
existing stage watches, and prints both the morphology timing line and the exported MusicXML
payload SHA-256:

```powershell
.\dev\benchmark-opencl-morphology.ps1 -Backend CPU
.\dev\benchmark-opencl-morphology.ps1 -Backend OPENCL
```

Pass `-SequentialSystems` when reduced scheduling noise matters more than normal Audiveris
throughput. Normal Score2DAW A/B runs should keep the default parallel-system behavior because that
is the production baseline.

## Measured result

Environment: Audiveris 5.11.0 source, OpenJDK 25.0.3, Ryzen 7 9800X3D, NVIDIA GeForce RTX 4080,
driver 591.44, `processSystemsInParallel=true`, one `2550 x 3299` bundled sample page. The table shows
three interleaved fresh-process trials per backend after the atomic fallback implementation was
complete.

| Measurement | CPU trials | OpenCL trials | Median change |
| --- | ---: | ---: | ---: |
| Full-page morphology close | 877, 839, 887 ms | 149, 139, 142 ms | 6.17x faster |
| `BEAMS` compute step | 1465, 1436, 1632 ms | 827, 743, 790 ms | 1.85x faster |
| Total OMR step compute | 6176, 6093, 6419 ms | 5604, 5610, 5568 ms | 9.3% lower |
| End-to-end wall time | 12811, 12688, 14340 ms | 13312, 13459, 13785 ms | 5.1% higher |

The OpenCL morphology result matched the CPU result byte-for-byte in fixed random and edge-pattern
tests. The exported MusicXML payload also had the same SHA-256 in all six end-to-end runs:

```text
1847C7C3C078FA5C23BD194C0DF03DF8B67B195820F2CA27DE945BEA34B23100
```

`.omr` internal XML is not a suitable byte-level oracle because repeated CPU runs already assign
different persistent graph IDs. Use the exported MusicXML payload plus targeted pixel parity tests
for deterministic comparisons, and separately verify that each `.omr` project reopens.

The accelerated kernel and `BEAMS` step improved consistently, but this one-page sample did not
show an end-to-end median wall-time win: unrelated startup, OCR, persistence, and scheduling work
was noisier than the saved morphology time. These numbers are therefore a focused smoke benchmark,
not a whole-corpus performance or recognition acceptance result. Dense multi-page scores and other
GPUs still need representative testing.

## Next target

The next worthwhile GPU target is batched note-head template scoring. A future OpenCL or CUDA scorer
should first be compared against the existing `Template.evaluate` implementation before it is wired
into note-head search.
