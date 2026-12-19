# AlphaFit

**Memory-adaptive inference for AlphaFold 3.**

AlphaFit is a drop-in modification of the official [AlphaFold 3](https://github.com/google-deepmind/alphafold3)
inference code. Before each prediction it measures the GPU memory that is available, compiles
AlphaFold 3 in stages, reads each stage's memory requirement from the XLA compiler, and restructures only
as much of the computation as needed to fit. The model, its weights, the input features, the random seeds
and the sampling procedure are unchanged.

| GPU | Original AlphaFold 3 | AlphaFit |
| --- | --- | --- |
| 8 GB | 1,152 tokens | 2,944 tokens |
| 16 GB | 2,048 tokens | 4,736 tokens |
| NVIDIA A30, 24 GB | 2,560 tokens | 5,376 tokens |
| NVIDIA A100, 40 GB | 3,072 tokens | 7,424 tokens |
| NVIDIA H200, 141 GB | 7,168 tokens | 14,848 tokens |

*Largest benchmark input (padded tokens) that ran on the GPU alone, without unified memory (8 and 16 GB:
an A30 with memory held back).
Inputs that fit run the unmodified AlphaFold 3 program, with byte-identical outputs. Above the original limits,
predictions agree closely with those of original AlphaFold 3: matched models had median TM-scores of 0.993–0.999,
higher than between AlphaFold 3's own seeds, for targets on which AlphaFold 3 reproduces its own chain arrangement
(see the [paper](#citing-alphafit)).*

> [!IMPORTANT]
> **AlphaFit does not include the AlphaFold 3 model parameters, and cannot be used without them.**
> You must request the parameters from Google DeepMind and accept their terms of use first (see
> [Step 1](#step-1-obtain-the-alphafold-3-model-parameters-from-google-deepmind)).
>
> AlphaFit is an independent academic project. It is not an official Google product and is not
> affiliated with or endorsed by Google DeepMind or Isomorphic Labs.

---

## Contents

- [Before you start: licence and permissions](#before-you-start-licence-and-permissions)
- [Requirements](#requirements)
- [Installation](#installation)
  - [Step 1: Obtain the AlphaFold 3 model parameters from Google DeepMind](#step-1-obtain-the-alphafold-3-model-parameters-from-google-deepmind)
  - [Step 2: Install AlphaFit](#step-2-install-alphafit)
  - [Step 3: Download the genetic databases](#step-3-download-the-genetic-databases)
  - [Step 4: Test the installation](#step-4-test-the-installation)
- [Running AlphaFit](#running-alphafit)
- [Run modes and options](#run-modes-and-options)
- [How it works](#how-it-works)
- [Citing AlphaFit](#citing-alphafit)
- [Licence](#licence)

---

## Before you start: licence and permissions

AlphaFit consists of two parts with different terms:

1. **The source code in this repository** is a modified version of the AlphaFold 3 source code and is
   licensed under [CC BY-NC-SA 4.0](LICENSE), the licence of the AlphaFold 3 code. You may use, share
   and adapt it for **non-commercial purposes only**, with attribution and under the same licence.
   The changes we made are listed in [NOTICE.md](NOTICE.md).
2. **The AlphaFold 3 model parameters (weights)** are **not** part of this repository and are **not**
   covered by its licence. They are available only from Google DeepMind, at its discretion, under the
   [AlphaFold 3 Model Parameters Terms of Use](WEIGHTS_TERMS_OF_USE.md) and the
   [Prohibited Use Policy](WEIGHTS_PROHIBITED_USE_POLICY.md). In short:
   - the parameters and their outputs may be used **only for non-commercial research by, or on behalf
     of, non-commercial organisations** (universities, non-profit research institutes, government
     bodies);
   - you **must not share or publish the parameters**, except within your own organisation;
   - you **must not use outputs to train** structure-prediction models similar to AlphaFold 3;
   - outputs may be published and shared under the
     [AlphaFold 3 Output Terms of Use](OUTPUT_TERMS_OF_USE.md).

Please read the full terms; this summary is not legal advice. Nothing in AlphaFit changes them, and
predictions made with AlphaFit are AlphaFold 3 outputs.

---

## Requirements

| Component | Requirement |
| --- | --- |
| Operating system | Linux (tested on Rocky Linux 8.10; AlphaFold 3 is documented for Ubuntu 22.04) |
| GPU | NVIDIA GPU with compute capability 8.0 or higher (Ampere or newer). Tested on A30, A100 40 GB and H200, and with memory limited to 8 and 16 GB. |
| CUDA | NVIDIA driver supporting CUDA 12.6 |
| Host memory | at least 64 GB RAM; 128 GB or more for inputs above about 8,000 tokens (AlphaFit moves some arrays to host memory) |
| Disk | about 630 GB for the genetic databases (SSD recommended), plus space for the model parameters and outputs |
| Software | Python 3.11 and Conda (or Docker / Apptainer), HMMER 3.4 for the genetic search |

The genetic search (MSA construction) runs on the CPU and does not need a GPU. It can run on a
different machine from the inference step.

---

## Installation

### Step 1: Obtain the AlphaFold 3 model parameters from Google DeepMind

1. Read the [AlphaFold 3 Model Parameters Terms of Use](WEIGHTS_TERMS_OF_USE.md).
2. Request access with Google DeepMind's form:
   **https://forms.gle/svvpY4u2jsHEwWYS6**
   Access is granted at Google DeepMind's sole discretion; they aim to respond within 2–3 business days.
3. When access is granted, download the parameter file (`af3.bin.zst`) and place it in a directory of
   your choice, referred to below as `<MODEL_DIR>`. You may only use parameters received directly
   from Google.

Do not upload the parameters to shared or public locations (including public cloud buckets or
container registries).

### Step 2: Install AlphaFit

AlphaFit installs exactly like AlphaFold 3. Choose one option.

#### Option A: Conda environment (the configuration we tested)

```bash
git clone https://github.com/hemmati-mo/AlphaFit.git
cd AlphaFit

conda create -y -n alphafit -c conda-forge --override-channels \
    python=3.11 gcc_linux-64=12 gxx_linux-64=12 "cmake>=3.28" ninja zlib git
conda activate alphafit

pip install -r dev-requirements.txt   # pinned versions (JAX 0.4.34, Triton, etc.)
pip install --no-deps .               # builds the C++ extension
build_data                            # builds the chemical component data
```

Then install HMMER 3.4 (needed only for the genetic search) as described in AlphaFold 3's
[installation guide](docs/installation.md), and make sure `jackhmmer`, `nhmmer`, `hmmalign`,
`hmmsearch` and `hmmbuild` are on your `PATH`.

#### Option B: Docker

```bash
git clone https://github.com/hemmati-mo/AlphaFit.git
cd AlphaFit
docker build -t alphafit -f docker/Dockerfile .
```

The Dockerfile is AlphaFold 3's, with the memory settings AlphaFit needs (no preallocation, platform
allocator, `LPAF_MODE=fast`). Follow AlphaFold 3's [installation guide](docs/installation.md) for
installing Docker and the NVIDIA container toolkit.

#### Option C: Apptainer / Singularity (HPC clusters)

Build the Docker image (Option B) and convert it, as described in AlphaFold 3's
[installation guide](docs/installation.md#running-using-singularity-instead-of-docker):

```bash
docker save alphafit -o alphafit.tar
apptainer build alphafit.sif docker-archive://alphafit.tar
```

### Step 3: Download the genetic databases

```bash
./fetch_databases.sh <DB_DIR>
```

The download is about 252 GB (630 GB unpacked). If AlphaFold 3 is already installed on your system,
you can point AlphaFit at the same `<DB_DIR>`; AlphaFit uses the same databases.

### Step 4: Test the installation

```bash
conda activate alphafit
python -c "import alphafold3, jax; print('alphafold3 OK; JAX', jax.__version__, jax.devices())"
```

The output should list your GPU (for example `[CudaDevice(id=0)]`). Then run the example in
[Running AlphaFit](#running-alphafit).

---

## Running AlphaFit

AlphaFit uses the same command line, input JSON format and output format as AlphaFold 3
(see [docs/input.md](docs/input.md) and [docs/output.md](docs/output.md)). AlphaFit's memory planning (`LPAF_MODE=fast`) is on by default.

Example input `fold_input.json` (a homodimer):

```json
{
  "name": "example_dimer",
  "sequences": [
    {"protein": {"id": ["A", "B"], "sequence": "MKTAYIAKQRQISFVKSHFSRQ..."}}
  ],
  "modelSeeds": [1, 2],
  "dialect": "alphafold3",
  "version": 1
}
```

Run the full pipeline (genetic search + inference):

```bash
export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"

python run_alphafold.py \
    --json_path=fold_input.json \
    --model_dir=<MODEL_DIR> \
    --db_dir=<DB_DIR> \
    --output_dir=<OUTPUT_DIR>
```

With Docker:

```bash
docker run -it --gpus all \
    --volume $PWD:/root/af_input \
    --volume <OUTPUT_DIR>:/root/af_output \
    --volume <MODEL_DIR>:/root/models \
    --volume <DB_DIR>:/root/public_databases \
    alphafit \
    python run_alphafold.py \
    --json_path=/root/af_input/fold_input.json \
    --model_dir=/root/models \
    --output_dir=/root/af_output
```

### Recommended: run the genetic search and inference separately

The genetic search needs CPUs and RAM but no GPU; inference needs the GPU. On a cluster, run them as
two jobs:

```bash
# 1. Genetic search (CPU node). Writes <OUTPUT_DIR>/<name>/<name>_data.json
python run_alphafold.py --json_path=fold_input.json --db_dir=<DB_DIR> \
    --output_dir=<OUTPUT_DIR> --norun_inference

# 2. Inference (GPU node), using the features from step 1
XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" \
python run_alphafold.py --json_path=<OUTPUT_DIR>/example_dimer/example_dimer_data.json \
    --model_dir=<MODEL_DIR> --output_dir=<OUTPUT_DIR> --norun_data_pipeline
```

### What to expect in the log

```
LPAF mode: fast
LPAF plan budget: 14.48 GiB usable (driver free 13.90 of ... GiB + live; ...)
LPAF auto: 4480 tokens; stock program skipped (prefer=stock, estimate >= 46.73 GiB of 14.48 GiB)
LPAF plan stage diffusion        level 0: needs  18.23 GiB ... too big
LPAF plan stage diffusion        level 1: needs  15.18 GiB ... too big
LPAF plan stage diffusion        level 2: needs  13.53 GiB ... fits
```

- If the input fits as it is, the log says `... -> stock` and the unmodified AlphaFold 3 program runs;
  if it clearly cannot fit, the unmodified program is skipped, as above.
- Otherwise AlphaFit shows, for each stage, the memory needed at each level and the level it chose.
- A line `LPAF plan WARNING: ... does not fit at any level` means AlphaFit falls back to streaming or
  host memory for that stage; the run continues. If the GPU still runs out of memory
  (`RESOURCE_EXHAUSTED`), the input is above the limit of your GPU.

Planning compiles each stage once per seed, which adds a few minutes to large inputs.

---

## Run modes and options

| Variable | Values | Meaning |
| --- | --- | --- |
| `LPAF_MODE` | `fast` (default) | Run the unmodified program if the planner predicts it fits (outputs byte-identical to AlphaFold 3); otherwise the memory-adaptive path, whose outputs closely match AlphaFold 3's but are not bit-identical. |
| `LPAF_MEM_MARGIN_GIB` | number | Safety margin left free on the GPU (default 0.25 GiB + 3% of the GPU memory available to AlphaFit). Increase it if another process on the same GPU grows during a run. |
| `LPAF_AUTO_MAX_LEVEL` | 0–5 | Highest blocking level the planner may use (default 5). |
| `LPAF_AUTO_PREFER` | `stock` (default), `patched` | `patched` skips the unmodified program even when it fits (used for benchmarking). |
| `LPAF_STOCK_STAGES` | comma list of `trunk`, `cond`, `diffusion`, `heads` | Run these stages with AlphaFold 3's original code (no memory saving); the other stages keep AlphaFit's. Default: none. See [Switching stages off](#switching-alphafit-off-for-individual-stages). |
| `LPAF_FORCE_LEVEL` | 0–5 | Lowest blocking level the planner may use (default 0). For testing only: higher levels use smaller blocks and are slower. |

### Switching AlphaFit off for individual stages

On the memory-adaptive path, inference runs as four stages: the **trunk** (MSA, templates and the
48 Pairformer blocks), **cond** (the diffusion conditioning, computed once), **diffusion** (the
200 denoising steps) and the confidence **heads**. A stage cannot be skipped, but each can run
AlphaFold 3's original code instead of AlphaFit's memory-saving code:

```bash
# Trunk and heads as in AlphaFold 3; conditioning and sampling with AlphaFit:
LPAF_STOCK_STAGES=trunk,heads python run_alphafold.py --json_path=... --output_dir=... --model_dir=...
```

- A stage switched off needs its original memory, so inputs above that stage's original limit can
  run out of GPU memory in that stage. In original AlphaFold 3 the trunk, the heads and
  conditioning + sampling need similar memory, so the full gain in input size needs all stages on.
- With `cond` off, the conditioning is computed inside the sampling stage, as in AlphaFold 3, and
  the trunk pair stays on the GPU during sampling.
- With all four stages listed, the output was bit-identical to AlphaFold 3 in our tests. Only the trunk's
  block-wise updates change predictions noticeably (median Cα RMSD 0.53 Å from AlphaFold 3 in our tests).
  `cond` and smaller sampling blocks move coordinates by less than 0.05 Å, but change per-atom confidences
  slightly and can change which sample ranks first when samples have similar ranking scores; `heads`
  changes only the confidence values slightly. Details are in the paper's Supplementary Information.
- Inputs that fit run the unmodified AlphaFold 3 program regardless of this setting. Add
  `LPAF_AUTO_PREFER=patched` to apply it to small inputs as well (testing).

All AlphaFold 3 flags (`--num_diffusion_samples`, `--num_recycles`, `--buckets`, `--gpu_device`,
`--jax_compilation_cache_dir`, ...) work as in AlphaFold 3. Other `LPAF_*` variables in
`src/alphafold3/model/lpaf.py` are for development and are set automatically in `fast` mode.

---

## How it works

Original AlphaFold 3 compiles the whole prediction into one XLA program, which holds several
`[N, N, 128]` pair tensors at once; its memory grows with the square of the number of tokens N.
In `fast` mode AlphaFit:

1. **Measures the budget**: free GPU memory reported by the driver, plus memory JAX already holds,
   minus a margin. If XLA's memory analysis of the unmodified program fits, that program runs.
2. **Splits inference into stages** (trunk, diffusion conditioning, diffusion sampling, confidence
   heads) compiled separately; the trunk pair waits in host memory during diffusion.
3. **Restructures memory-heavy operations without changing the quantities they compute**: in-place residual
   updates over row blocks, block-wise triangle multiplication, query-chunked attention, diffusion
   conditioning computed once before the 200 denoising steps, and the pair carried in bfloat16.
4. **Compiles each stage at the coarsest level that fits** (levels 0–5 halve block sizes and process
   diffusion samples in groups of 2, then 1), checking each candidate with XLA's memory analysis.
   If no level fits, the trunk runs layer by layer, each sub-step updating the pair in place.

Each output element is computed with the same formula as in AlphaFold 3; only the order of
floating-point operations changes. Details and measurements are in the [paper](#citing-alphafit).

---

## Citing AlphaFit

AlphaFit is described in a preprint:
[AlphaFit: Memory-efficient AlphaFold 3 for long proteins and complexes on small GPUs](https://www.biorxiv.org/content/10.64898/2026.12.16.774640v1),
bioRxiv 2026, doi [10.64898/2026.12.16.774640](https://doi.org/10.64898/2026.12.16.774640).

If you use AlphaFit, please cite it and the AlphaFold 3 paper (required by the AlphaFold 3 terms):

```bibtex
@article{hemmati2026alphafit,
  title   = {{AlphaFit}: Memory-efficient {AlphaFold} 3 for long proteins and complexes on small {GPUs}},
  author  = {Hemmati, Mohammad and Zarringhalam, Kourosh},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.16.774640},
  url     = {https://www.biorxiv.org/content/10.64898/2026.12.16.774640v1},
  note    = {Preprint}
}

@article{abramson2024alphafold3,
  title   = {Accurate structure prediction of biomolecular interactions with {AlphaFold} 3},
  author  = {Abramson, Josh and others},
  journal = {Nature},
  volume  = {630},
  pages   = {493--500},
  year    = {2024},
  doi     = {10.1038/s41586-024-07487-w}
}
```

---

## Licence

- **Source code**: [CC BY-NC-SA 4.0](LICENSE). This repository is a modified version of the
  AlphaFold 3 source code © Google DeepMind; modifications © 2026 Mohammad Hemmati and Kourosh
  Zarringhalam, listed in [NOTICE.md](NOTICE.md). The original AlphaFold 3 README is in
  [docs/alphafold3_README.md](docs/alphafold3_README.md).
- **AlphaFold 3 model parameters**: not included; available from Google DeepMind under the
  [AlphaFold 3 Model Parameters Terms of Use](WEIGHTS_TERMS_OF_USE.md) and
  [Prohibited Use Policy](WEIGHTS_PROHIBITED_USE_POLICY.md).
- **Outputs**: subject to the [AlphaFold 3 Output Terms of Use](OUTPUT_TERMS_OF_USE.md).
- **Third-party software and databases**: see the third-party section of the
  [AlphaFold 3 README](docs/alphafold3_README.md#third-party-software).

## Contact

Mohammad Hemmati and Kourosh Zarringhalam, University of Massachusetts Boston.

- Email: [mohammad.hemmati001@umb.edu](mailto:mohammad.hemmati001@umb.edu)
- Questions and bug reports: please open an issue on this repository.
