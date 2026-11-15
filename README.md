# Advanced-Computer-Systems-ECSE-4320-Project-B-AI-Assisted-Architectural-Design-Space-Exploration


Note to self: How to use gem5:
- in your linux terminal, try typing: build/ALL/gem5.opt configs/learning_gem5/part1/simple.py
- What does this mean?:
- --> This part <build/ALL/gem5.opt> is running gem5 simulator itself
- --> This part <configs/learning_gem5/part1/simple.py> is the config file for the simulator running, we can make our own

There are a few directories for configs and output:
- Output and simulator general configs: ~/gem5/m5out/
- --> your simulator results are here too, in stats.txt
- more specific configs: ~/gem5/build/ALL/cpu
- --> for out of order execution for ROB, we use inside the cpu directory: /o3/

We are sweeping these parameters, with 3 values to sweep each (27 total):
- ROB size (reorder buffer)
- Issue width
- L1 cache size

We are benchmarking these output metrics:
- Mainly just IPC

Found an official guide on how to use gem5:
- source: https://github.com/gem5/website/blob/stable/_pages/documentation/learning_gem5/ 
- Some important points:
- Part 1_1 and 1_2: some entry level config info
- Part 1_3: out of order config for ROB size
- Part 1_4: interpreting results from output files of simulation

Proposed Specifications for simulated CPU:
- ISA: x86_64
- Out of Order (OOO or O3)
- Maybe pipelined?
- 1 core @ 1GHz (no SMT)
- 1 channel DDR3 1600MHz: 3GiB
- L1 cache
- 16KiB L1-I cache (we aren't using this: 1-way direct mapping)(we will use this: 8-way set associative)
- 16KiB L1-D cache (8-way set associative)
- L2 cache
- 256KiB L2 cache (8-way set associative)
- Contains ROB

Proposed workloads:
- Matrix Multiplication (compute-intensive workload)
- --> Max matrix size: ~10,000 x 10,000 (peaks at about 2.25GiB of RAM)
- STREAM (memory-intensive workload)
- --> Uniprocessor mode (probably compiled from C)

This is all temporary and just note to self
