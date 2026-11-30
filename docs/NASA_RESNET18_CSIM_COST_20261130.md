# Cost of an optional 2,400-nucleus ResNet18 NEF simulation

The qualified serial launcher calls the pinned Kneron 0.33.1 KL720 executable once per nucleus. Across the 48 simulator witnesses it spent 9,794.34 s in direct CSIM calls (mean 204.05 s, range 200.09–215.00 s). The enclosing run took 10,128.59 s and included one additional 208.30 s public-helper diagnostic. Extrapolating the direct mean gives **136.03 hours (5.67 days)** of serial simulation for 2,400 cases, before input conversion, integrity checks and output writes. Simply scaling the entire recorded invocation would give 140.67 hours and would multiply one-time costs. The optional development simulator study remains unexecuted.

## Measured two-process schedule

The installed `sys_flow.csim_utils.run_csim` accepts multiple independent configuration directories. Its `n_thread=2` option invokes GNU Parallel with two jobs. Each process receives one image using the original fixed batch-one graph, with separate output files. The qualified template's internal `multithreads` setting remains zero. The pinned module SHA256 is `608563b37efd4b4ae888cff8edabadcaa5071f4c3e39edd9f7908820871a261a`.

On November 30, two previously qualified nonzero training witnesses ran concurrently with the original NEF and their archived SDK-packed inputs. Two live CSIM processes were observed. All six ordinary output, signed INT16 transport and descriptor files matched their original hashes. The scheduler finished in **259.53 s**. Those same two inputs previously took 213.73 and 201.28 s separately, or **415.01 s** in total. This is a **1.60×** elapsed-time improvement against the historical measurements. The runs occurred on different days. Packing used archived bytes, and the timer covers the scheduler invocation.

The pair used **9.65 GiB** peak container memory (10,366,042,112 bytes) under a 10 GiB limit. Docker reported 11.68 GiB available across six virtual CPUs. Four CPUs were allocated to the probe. The existing serial launcher uses four CPUs and 6 GiB. A straight extrapolation of 1,200 identical two-case intervals is **86.51 hours (3.60 days)** plus overhead. This is a two-witness planning scenario. Sustained speed, peak memory and disk performance on the entire cohort remain unmeasured. The signed qualification runner still uses one worker. Any future parallel runner must preserve per-input identities, comparators, partial failure evidence and the complete reference for each submitted case.

For storage, the 2,400 input buffers alone would occupy 4.69 GiB if retained. The existing optional protocol retains their digests and regenerates them from the authenticated tensors. Case outputs, simulator work files, logs and free working space are additional. [Development transport policy](NASA_RESNET18_NEURAL16_DEVELOPMENT_REPLAY.md)

## Reproduce the two-witness probe

The measured Python source has SHA256
`b7cea54e1226705c619a87d7364bfeb59666e6311c4d051448038b9cdb03d32c`
and is available at Git commit `d24f6c374d326ddd4d92fbb9108d254c03635e7a`.
The distributed entrypoint additionally reserves an empty output directory
before starting the SDK. A synthetic test checks that a second launch
preserves outputs from either a completed or interrupted run.

The external benchmark receipt `milestones/resnet18_four_model_20261130/csim_two_witness_probe/benchmark.json` SHA256 is `973a0f28d8f41bd47cc95ea62c63ab6630c28931527d5b8dfca2687a3846a963`. The command below mounts only the approved training pair, the sealed NEF and simulator references. Run it from this source checkout.

```powershell
$base = 'D:\radiation-edge-ai-data'
$run = Join-Path $base 'scratch\nasa_resnet_neural16_dev_20261127_v1'
$dst = (New-Item -ItemType Directory -Path (Join-Path $base ('scratch\csim_pair_' + [guid]::NewGuid()))).FullName
$repo = (Resolve-Path .).Path
$bindings = @(
  "--mount", "type=bind,source=$repo\src,target=/source,readonly",
  "--mount", "type=bind,source=$repo\scripts\analysis\benchmark_resnet_neural16_csim_pair.py,target=/bench.py,readonly",
  "--mount", "type=bind,source=$run\nef_compile\model.nef,target=/model.nef,readonly",
  "--mount", "type=bind,source=$run\nef_sim\simulate.json,target=/sim.json,readonly",
  "--mount", "type=bind,source=$dst,target=/out"
)
foreach ($id in 'BPSR1V2D_01501', 'BPSR1V2D_06324') {
  $bindings += @('--mount', "type=bind,source=$run\nef_sim\$id\sdk_packed.bin,target=/inputs/$id.bin,readonly")
}
$image = 'sha256:2207d99c9f78deef90647a3da3047ec3f7942ec689385a586fee476f77e89041'
docker run --rm --network none --pull never --memory 10g --memory-swap 10g --cpus 4 -e PYTHONPATH=/source -e OMP_NUM_THREADS=1 @bindings --entrypoint /workspace/miniconda/bin/python $image -B /bench.py
```
