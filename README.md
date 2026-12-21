# SOM Pole Balancing (C)

This repository provides a C implementation of a **Self-Organizing Map (SOM)** used to control an inverted pendulum (pole balancing) with a lightweight reinforcement-learning loop.

The current codebase keeps the original logic while making the program compile and run cleanly with strict C11 warnings.

## Credits and Copyright

Original source:

- **Author:** Karsten Kutza
- **Date:** 6.6.96
- **Application:** Self-Organizing Map — Pole Balancing Problem
- **Reference:** T. Kohonen, *Self-Organized Formation of Topologically Correct Feature Maps*, Biological Cybernetics, 43, pp. 59–69, 1982

Historical modifications listed in the code:

- **Emmanuel Lochin**
  - added `UseNet()`
  - added signal handling
  - added configuration options

## What the program does

The network learns a mapping:

- **SOM input (2D):** previous and current pole angle (`wOld`, `wNew`)
- **Output (1D):** force `F` applied to the cart

Each training step performs:

1. winner selection in the Kohonen map,
2. force prediction,
3. pole simulation with Euler integration,
4. local update if the score improves.

## Code structure (`som.c`)

- **Signal handling**
  - `InstallSignalHandlers()`
  - clean stop through `g_stop` (`sig_atomic_t`)
- **Random**
  - `InitializeRandoms()` (fixed seed `4715`)
  - `RandomEqualREAL()`, `RandomNormalREAL()`
- **Physics simulation**
  - `InitializePole()`
  - `SimulatePole()`
  - `PoleStillBalanced()`, `ScoreOfPole()`
- **Network**
  - allocation and release: `GenerateNetwork()`, `DestroyNetwork()`
  - propagation: `PropagateToKohonen()`, `PropagateToOutput()`, `PropagateNet()`
  - learning: `TrainKohonen()`, `TrainOutput()`, `TrainUnits()`
- **Application flow**
  - `TrainNet()`
  - `UseNet()`
  - `WriteNet()` output dump to `SOM.txt`

## Build-time constants

Defined in `som.c`:

- SOM grid: `ROWS=25`, `COLS=25`
- Dimensions: `N=2` (input), `M=1` (output), `C=ROWS*COLS`
- Training: `TRAIN_STEPS=10000`, `BALANCED=100`
- Physics:
  - `L=1.0`, `MC=1.0`, `MP=1.0`, `G=9.81`
  - time step `T=0.1`
  - integration sub-steps `STEPS=10`

## Mathematical summary

### Pole dynamics

The state (`x`, `xDot`, `w`, `wDot`) is integrated using explicit Euler updates.

Angles are converted to radians for physics and converted back to degrees for reporting.

### Winner selection

For each Kohonen unit `i`, Euclidean distance:

`d_i = sqrt(sum_j (input_j - weight_ij)^2)`

The winner is the unit with minimum distance.

### Gaussian neighborhood

`lambda(i) = exp(-dist_grid(i,winner)^2 / (2*sigma^2))`

where `dist_grid` is the 2D lattice distance on `(ROWS, COLS)`.

### Updates

Kohonen weights:

`W_ij <- W_ij + alpha * lambda(i) * (input_j - W_ij)`

Output weights:

`V_kj <- V_kj + alpha_ * lambda(j) * (target_k - V_kj)`

Exploration step size:

`StepSize_i <- StepSize_i + alpha__ * lambda(i) * (-StepSize_i)`

Score:

`Score = -w^2`

Training occurs when `dScore = ScoreNew - ScoreOld` is above the smoothed local baseline `dScoreMean`.

## Build and run

Use the provided `Makefile`:

```bash
make
make run
make run ARGS="--seed 123 --steps 2000"
```

Manual strict build:

```bash
gcc -std=c11 -Wall -Wextra -Wpedantic -Werror som.c -lm -o som
```

Debug/sanitizer build:

```bash
make debug
```

Show CLI help:

```bash
./som --help
```

### Runtime CLI options

- `-h, --help`  
  Print usage and exit.
- `-s, --seed VALUE`  
  Set the random seed (default: `4715`).
- `-n, --steps VALUE`  
  Set the number of training iterations (default: `10000`).
- `--no-use-net`  
  Run training, write outputs, then exit without calling `UseNet()`.
- `--demo-only`  
  Skip training and run `UseNet()` immediately with the current network weights.

Note: `--no-use-net` and `--demo-only` are mutually exclusive.

## Program behavior

Running `./som` (or `./som --seed 42 --steps 3000`):

1. allocates and initializes the network,
2. trains the policy (`TrainNet`),
3. writes logs and map dump to `SOM.txt`,
4. runs `UseNet()` until failure or signal stop.

Stop with `Ctrl+C` for a clean interruption.

Examples:

```bash
./som --seed 42 --steps 2000
./som --steps 500 --no-use-net
./som --demo-only
```

## Output file

`SOM.txt` is generated in the current directory and contains:

- training traces (`time`, `angle`, `force`),
- a human-readable SOM weight table:
  - 2 input weights per unit,
  - 1 output weight per unit.

## Reproducibility

- Default seed is `4715`, configurable with `--seed`.
- Runs are generally reproducible on the same platform/toolchain with the same seed.
- Minor differences can appear across platforms due to `rand()` and floating-point/library behavior.

## Current robustness status

Already implemented:

- strict C11 build compatibility (`-Wall -Wextra -Wpedantic -Werror`),
- invalid `void` returns removed,
- centralized memory cleanup (`DestroyNetwork`),
- corrected output indexing (`r * COLS + c`),
- safe signal handlers (no `printf`/`exit` inside handlers),
- graceful interruption via atomic stop flag.

## Known limitations

- Only a compact CLI is implemented (`--help`, `--seed`, `--steps`, `--no-use-net`, `--demo-only`).
- Most model and physics parameters are still compile-time constants.
- RNG still relies on `rand()`.
- Output format is human-readable only (not a versioned machine format).
- `UseNet()` has no configurable max-step limit.

## Recommended next improvements

- Extend CLI options (`--rows`, `--cols`, `--balanced`, logging/output path controls).
- Add save/load with a versioned model format.
- Replace `rand()` with a dedicated PRNG (PCG32/xorshift64*).
- Add automated regression tests and model checks.

## Quick troubleshooting

Link errors such as `undefined reference`:

- ensure `-lm` is present at the end of the compiler command.

No `SOM.txt` generated:

- check write permissions in the working directory.

Early failures during learning:

- this is expected in early training phases.
