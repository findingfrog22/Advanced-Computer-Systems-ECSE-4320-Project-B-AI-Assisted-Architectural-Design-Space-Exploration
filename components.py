from gem5.components.boards.simple_board import SimpleBoard
from gem5.components.processors.base_cpu_processor import BaseCPUProcessor
from gem5.components.processors.base_cpu_core import BaseCPUCore
#from gem5.src.cpu.o3.BaseO3CPU import BaseO3CPU
from m5.objects import BaseO3CPU
from m5.objects import O3CPU
from m5.objects import X86O3CPU
from gem5.components.cachehierarchies.classic.private_l1_private_l2_cache_hierarchy import PrivateL1PrivateL2CacheHierarchy
from gem5.components.memory.single_channel import SingleChannelDDR3_1600
from gem5.components.processors.cpu_types import CPUTypes
from gem5.isas import ISA
from gem5.resources.resource import obtain_resource
from gem5.resources.resource import BinaryResource
from gem5.simulate.simulator import Simulator
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--rob", type=int, default=64)
parser.add_argument("--issue", type=int, default=2)
parser.add_argument("--l1", type=str, default="16KiB")
parser.add_argument("--benchmark", type=str, default="")

args = parser.parse_args()

def exit_event_handler():
    print("finished")
    yield True

cache_hierarchy = PrivateL1PrivateL2CacheHierarchy(
    l1d_size=args.l1,
    l1i_size="16KiB",
    l2_size="256KiB",
)

memory = SingleChannelDDR3_1600("3GiB")

class O3Core(BaseCPUCore):
    def __init__(self, width, rob_size):
        super().__init__(X86O3CPU(), ISA.X86)
        self.core.issueWidth = width
        self.core.numROBEntries = rob_size

class O3Processor(BaseCPUProcessor):
    def __init__(self, width, rob_size, clk_freq):
        cores = [O3Core(width, rob_size)]
        super().__init__(cores, clk_freq)

#core = BaseCPUCore(X86O3CPU(), ISA.X86)
processor = O3Processor(width=args.issue, rob_size=args.rob, clk_freq="1GHz")
#core = BaseCPUCore(cpu_type=CPUTypes.O3, isa=ISA.X86)
#core.numROBEntries=args.rob
#core.issueWidth=args.issue

#processor = BaseO3CPU(cores=[core], clk_freq="1GHz")
#processor.numROBEntries=args.rob
#processor.issueWidth=args.issue

board = SimpleBoard(clk_freq="1GHz", processor=processor, memory=memory, cache_hierarchy=cache_hierarchy,)

board.set_workload(obtain_resource("x86-matrix-multiply-run"))
#board.set_workload(args.benchmark)
#board.set_se_binary_workload(binary=BinaryResource(local_path=args.benchmark), arguments = [],)

#simulator = Simulator(board=board, on_exit_event={ExitEvent.EXIT: exit_event_handler(),},)
simulator = Simulator(board=board)
simulator.run()
