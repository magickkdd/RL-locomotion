from .aliengo import Aliengo
from .go1 import Go1
from .go2 import Go2
from .a1 import A1Task
from .legged_config_ppo import LeggedCfgPPO

# Mappings from strings to environments
isaacgym_task_map = {
    "Aliengo": Aliengo,
    "Go1": Go1,
    "Go2": Go2,
    "A1": A1Task,
    "ConfigPPO": LeggedCfgPPO,
}
