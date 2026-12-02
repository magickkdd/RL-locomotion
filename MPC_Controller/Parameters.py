from MPC_Controller.utils import GaitType, FSM_OperatingMode, FSM_StateName

class Parameters:
    cmpc_x_drag = 3.0
    cmpc_bonus_swing = 0.0
    cmpc_alpha = 1e-5

    cmpc_print_solver_time = False
    cmpc_print_update_time = False
    cmpc_print_states = False
    cmpc_enable_log = False


    cmpc_py_solver = 1 # 0 cvxopt, 1 osqp
    cmpc_solver_type = 2 # 0 mit py solver, 1 mit cpp solver, 2 google cpp solver
    cmpc_gait = GaitType.TROT # 1 bound, 2 pronk, 3 pace, 4 stand, else trot

    policy_print_time = False

    bridge_MPC_to_RL = False

    flat_ground = False

    # * [-1, 1] -> [a, b] => [-1, 1] * (b-a)/2 + (b+a)/2
    # scale 曾比 const 大得多（4 / 20 对 5 / 50），策略输出 0.1 就把 MPC 权重推到
    # 0.4~2 的量级，机器人一动就摔、梯度被摔没。缩小 10 倍让 action≈0 附近可用；
    # MPC_param_const 保持不变，action=0 时仍精确等价原 MPC。
    MPC_param_scale = [0.4, 0.4, 0.4,   # 1-9
                       2.0, 2.0, 2.0,   # 30-70
                       0.1, 0.1, 0.1,   # 0-2
                       0.1, 0.1, 0.1]   # 0-2
    
    MPC_param_const = [5, 5, 5,
                       50,50,50,
                       1, 1, 1,
                       1, 1, 1]

    if bridge_MPC_to_RL:
        control_mode = FSM_StateName.LOCOMOTION
        operatingMode = FSM_OperatingMode.TEST
        FSM_check_safety = False
    else:
        control_mode = FSM_StateName.RECOVERY_STAND # 0 passive, 4 locomotion, 6 recovery stand
        operatingMode = FSM_OperatingMode.NORMAL # 0 no transition and safe check, 1 normal
        FSM_check_safety = True
    
    controller_dt = 0.01 # in sec

    locomotionUnsafe = False # global indicator for switching contorl mode
    # FSM_check_safety = False
    FSM_print_info = False
