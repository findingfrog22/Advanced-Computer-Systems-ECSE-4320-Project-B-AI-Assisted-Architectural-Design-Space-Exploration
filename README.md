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

This is all temporary and just note to self
