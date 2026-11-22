# Advanced-Computer-Systems-ECSE-4320-Project-B-AI-Assisted-Architectural-Design-Space-Exploration


Note to self: How to use gem5:
- in your linux terminal, try typing: build/ALL/gem5.opt configs/learning_gem5/part1/simple.py
- What does this mean?:
- --> This part <build/ALL/gem5.opt> is running gem5 simulator itself
- --> This part <configs/learning_gem5/part1/simple.py> is the config file for the simulator running, we can make our own
- --> I added a few arguments after the code i just wrote (configs/learning_gem5/projectB/components.py):
- -----> --rob 128
- -----> --issue 4
- -----> --l1 64KiB
- -----> --benchmark sfalkjdlksajflksjlka (this field doesn't really do anything right now)

There are a few directories for configs and output:
- Output and simulator general configs: ~/gem5/m5out/
- --> your simulator results are here too, in stats.txt
- more specific configs: ~/gem5/build/ALL/cpu
- --> for out of order execution for ROB, we use inside the cpu directory: /o3/

We are sweeping these parameters, with 3 values to sweep each (27 total):
- ROB size (reorder buffer)(64, 128, 256 Entries)()
- Issue width (2, 4, 8 instructions per cycle)
- L1 cache size (16KiB, 32KiB, 64KiB)

We are benchmarking these output metrics:
- Mainly just IPC (Maximize)(board.processor.cores.core.ipc)
- Secondaries:
- L1 miss rate (Minimize)(board.cache_hierarchy.l1d-cache-0.overallMisses::total, board.cache_hierarchy.l1d-cache-0.overallHits::total)
- Total cycles (Minimize)(board.processor.cores.core.numCycles)

Found an official guide on how to use gem5:
- source: https://github.com/gem5/website/blob/stable/_pages/documentation/learning_gem5/ 
- Some important points:
- Part 1_1 and 1_2: some entry level config info
- Part 1_3: out of order config for ROB size
- Part 1_4: interpreting results from output files of simulation
- Part 1_5: Allows you to change default gem5 library config

Proposed Specifications for simulated CPU:
- ISA: x86_64
- Out of Order (OOO or O3)
- pipelined? (their documentation makes no mention of this)
- 1 core @ 1GHz (no SMT)
- 1 channel DDR3 1600MHz: 3GiB
- L1 cache
- 16KiB L1-I cache (we aren't using this: 1-way direct mapping)(we will use this: 8-way set associative)
- 16KiB L1-D cache (8-way set associative)(should sweep from 16KiB, 32KiB, 64KiB)
- L2 cache
- 256KiB L2 cache (4-way set associative)
- Contains ROB (sweeps 64, 128, 256 entries)
- Uses SE (Syscall Emulation) Mode in gem5 rather than FS (Full-System) Mode due to not needing FS. Also I don't meet the requirements for FS.

Proposed workloads:
- Matrix Multiplication (compute-intensive workload)(Primary)
- --> Max matrix size: ~10,000 x 10,000 (peaks at about 2.25GiB of RAM)
- STREAM (memory-intensive workload)(Secondary)
- --> Uniprocessor mode (probably compiled from C)


we have to use base_cpu O3, the configuration file for all the knobs we need is: /home/timrota/gem5/src/cpu/o3/BaseO3CPU.py
for number of ROB entries: .numROBEntries
for issue width: .issueWidth
for L1 cache size?: couldn't find in o3 folder

we are using a classic 2-level cache hierarchy:
--> private_l1_private_l2_cache_hierarchy.py

BENCHMARK: we are currently using a pre-made matrix multiplication benchmark called "x86-matrix-multiply-run" by Bobby Bruce. It multiplies a 100x100 matrix with another 100x100 matrix, then it adds them all up. through some light testing, I found it to vary results enough to be useful for this project.

Note to self: The csv training data and left out config data is in your project folder in your home folder.

UPDATE: data collected for training: some observations:
- L1 cache size seems to dominate IPC (with higher L1 caches meaning higher IPC)
- L1 cache size also dominates L1 miss rates (with higher L1 caches resulting in less L1 cache misses)
- Issue Width has some effect on IPC, but a lower effect than L1 cache size (2-->4 had a notable increase in IPC, but 4-->8 didn't have any improvement. Suggests saturation)
- ROB size had almost no effect on output figures at all. In many cases, increasing the ROB past 64 had slightly worse effects on everything (extremelly small difference though)

As for the machine learning models we will use, I plan to use:
- Linear Regression
- Decision Tree Regression
- Random Forest Regression

  For weekend 11/28/26:
  - Train the machine learning models
  - Then compare prediction error and search efficiency against simple baselines such as random search, grid search, or interpolation
 
  For weekend 12/5/26 - 12/6/26:
  - Saturday 12/5/26: Validate AI recommended configurations with actual simulator runs. Then report prediction error, number of simulator runs saved, best-found performance, and sensitivity to training-set size.
  - Sunday 12/6/26: Finish the report and analysis and repository for submission.

This is all temporary and just note to self
