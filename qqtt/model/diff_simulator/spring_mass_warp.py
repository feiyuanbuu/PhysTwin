import math
import torch
from qqtt.utils import logger, cfg
import warp as wp
from time import perf_counter
import time
import os

import numpy as np

wp.init()
wp.set_device("cuda:0")
if not cfg.use_graph:
    wp.config.mode = "debug"
    wp.config.verbose = True
    wp.config.verify_autograd_array_access = True


class State:
    def __init__(self, wp_init_vertices, num_control_points):
        self.wp_x = wp.zeros_like(wp_init_vertices, requires_grad=True)
        # 物体碰撞处理前的速度
        self.wp_v_before_collision = wp.zeros_like(wp_init_vertices, requires_grad=True)
        # 地面碰撞处理前的速度
        self.wp_v_before_ground = wp.zeros_like(wp_init_vertices, requires_grad=True)
        self.wp_v = wp.zeros_like(self.wp_x, requires_grad=True)
        self.wp_vertice_forces = wp.zeros_like(self.wp_x, requires_grad=True)
        # No need to compute the gradient for the control points
        # 没有需要去给控制点计算梯度
        self.wp_control_x = wp.zeros(
            (num_control_points), dtype=wp.vec3, requires_grad=False
        )
        self.wp_control_v = wp.zeros_like(self.wp_control_x, requires_grad=False)

    def clear_forces(self):
        self.wp_vertice_forces.zero_()

    # This takes more time but not necessary, will be overwritten directly
    # def clear_control(self):
    #     self.wp_control_x.zero_()
    #     self.wp_control_v.zero_()

    # def clear_states(self):
    #     self.wp_x.zero_()
    #     self.wp_v_before_ground.zero_()
    #     self.wp_v.zero_()

    @property
    def requires_grad(self):
        """Indicates whether the state arrays have gradient computation enabled."""
        return self.wp_x.requires_grad

# kernel_1: 复制三维向量数组
# 输入为data, 输出为origin
# 启动的总的线程数量就是data数组的长度
@wp.kernel(enable_backward=False)
def copy_vec3(data: wp.array(dtype=wp.vec3), origin: wp.array(dtype=wp.vec3)):
    tid = wp.tid() # 获取当前线程的ID
    origin[tid] = data[tid] # 按线程ID一一复制数据

# kernel_2:复制int数组
# 输入为data, 输出为origin
# 启动的总的线程数量就是data数组的长度
@wp.kernel(enable_backward=False)
def copy_int(data: wp.array(dtype=wp.int32), origin: wp.array(dtype=wp.int32)):
    tid = wp.tid() # 获取当前线程的ID
    origin[tid] = data[tid] # 按线程ID一一复制数据

# kernel_3: 复制浮点数数组
# 输入为data, 输出为origin
# 启动的总的线程数量就是data数组的长度
@wp.kernel(enable_backward=False)
def copy_float(data: wp.array(dtype=wp.float32), origin: wp.array(dtype=wp.float32)):
    tid = wp.tid()
    origin[tid] = data[tid]


# kernal_4 根据当前时间步step,线性插值，更新控制点的位置
@wp.kernel(enable_backward=False)
def set_control_points(
    num_substeps: int,
    original_control_point: wp.array(dtype=wp.vec3),
    target_control_point: wp.array(dtype=wp.vec3),
    step: int,
    control_x: wp.array(dtype=wp.vec3),
):
    # Set the control points in each substep
    tid = wp.tid()

    t = float(step + 1) / float(num_substeps)
    control_x[tid] = (
        original_control_point[tid]
        + (target_control_point[tid] - original_control_point[tid]) * t
    )

# kernal_5,计算弹簧弹力和阻力
@wp.kernel
def eval_springs(
    x: wp.array(dtype=wp.vec3), #顶点的位置
    v: wp.array(dtype=wp.vec3), #顶点的速度
    control_x: wp.array(dtype=wp.vec3), #控制点的位置
    control_v: wp.array(dtype=wp.vec3), #控制点的速度
    num_object_points: int, #顶点的数量
    springs: wp.array(dtype=wp.vec2i), #弹簧连接的顶点索引对
    rest_lengths: wp.array(dtype=float), #弹簧原长
    spring_Y: wp.array(dtype=float), #弹簧刚度
    dashpot_damping: float,  # 弹簧阻尼系数
    spring_Y_min: float, #弹簧刚度指数化后的最小值
    spring_Y_max: float, #弹簧刚度指数化后的最大值
    f: wp.array(dtype=wp.vec3), #顶点的受力矩阵
):
    tid = wp.tid() #获取当前线程id(每个线程对应一根弹簧)
    # Lemon修改
    # print(spring_Y.shape)

    if wp.exp(spring_Y[tid]) > spring_Y_min: # 如果当前线程id代表的弹簧的刚度大于弹簧刚度指数化后最小值

        idx1 = springs[tid][0]  #弹簧连接的顶点1的id
        idx2 = springs[tid][1]  #弹簧连接的顶点2的id

        if idx1 >= num_object_points:  # 如果弹簧连接的顶点1的id大于物体上顶点的数量
            x1 = control_x[idx1 - num_object_points] #则令x1等于控制点idx1 - num_object_points的位置向量
            v1 = control_v[idx1 - num_object_points] #则令v1等于控制点idx1 - num_object_points的速度向量
        else:
            x1 = x[idx1] #否则x1等于顶点idx1的速度向量
            v1 = v[idx1] #否则v1等于顶点idx2的速度向量
        # 对于弹簧连接的顶点2的id同理
        if idx2 >= num_object_points: # 如果弹簧连接的顶点2的id大于物体上顶点的数量
            x2 = control_x[idx2 - num_object_points] #则令x2等于控制点idx2 - num_object_points的位置向量
            v2 = control_v[idx2 - num_object_points] #则令v2等于控制点idx2 - num_object_points的速度向量
        else:
            x2 = x[idx2] #否则x2等于顶点idx2的速度向量
            v2 = v[idx2] #否则v2等于顶点idv2的速度向量

        rest = rest_lengths[tid] #当前弹簧的原长

        # 弹簧力计算(胡克定律)
        dis = x2 - x1  # 弹簧顶点间的向量
        dis_len = wp.length(dis) # 当前弹簧的长度dis_len

        d = dis / wp.max(dis_len, 1e-6) #单位方向向量

        # 弹簧弹性力向量计算(公式是对的，但是我没有理解)
        spring_force = (
            wp.clamp(wp.exp(spring_Y[tid]), low=spring_Y_min, high=spring_Y_max)
            * (dis_len / rest - 1.0)
            * d
        )
        
        #阻尼力计算
        v_rel = wp.dot(v2 - v1, d)  #沿弹簧轴向的相对速度大小
        dashpot_forces = dashpot_damping * v_rel * d  #计算弹簧阻尼力向量

        # 合力计算
        overall_force = spring_force + dashpot_forces #合力=弹性力+阻尼力

        if idx1 < num_object_points:
            wp.atomic_add(f, idx1, overall_force) # 顶点1受正向力
        if idx2 < num_object_points:
            wp.atomic_sub(f, idx2, overall_force) # 顶点2受反向力



# kernel_new_lemon

@wp.kernel
def eval_springs_csr(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    control_x: wp.array(dtype=wp.vec3),
    control_v: wp.array(dtype=wp.vec3),
    num_object_points: int,

    # CSR: 只覆盖 object points (0..num_object_points-1)
    row_ptr: wp.array(dtype=wp.int32),     # len = num_object_points + 1
    col_idx: wp.array(dtype=wp.int32),     # len = nnz = sum(deg)
    edge_id: wp.array(dtype=wp.int32),     # len = nnz, 每个 entry 对应 spring tid
    sign: wp.array(dtype=wp.float32),      # len = nnz, +1 表示当前点是 springs[tid][0]，-1 表示 springs[tid][1]

    rest_lengths: wp.array(dtype=float),   # len = n_springs
    spring_Y: wp.array(dtype=float),       # len = n_springs (log stiffness)
    dashpot_damping: float,
    spring_Y_min: float,
    spring_Y_max: float,

    f_out: wp.array(dtype=wp.vec3),        # len = num_object_points
):
    i = wp.tid()  # object vertex id: 0..num_object_points-1

    xi = x[i]
    vi = v[i]

    force_sum = wp.vec3(0.0, 0.0, 0.0)

    start = row_ptr[i]
    end = row_ptr[i + 1]

    for p in range(start, end):
        e = edge_id[p]               # spring tid
        expY = wp.exp(spring_Y[e])
        if expY <= spring_Y_min:
            continue

        j = col_idx[p]               # neighbor index in "global index space"
        s = sign[p]                  # +1 or -1 (float)

        # neighbor position/velocity (may be control point)
        if j >= num_object_points:
            xj = control_x[j - num_object_points]
            vj = control_v[j - num_object_points]
        else:
            xj = x[j]
            vj = v[j]

        # 按“弹簧原始方向 idx1->idx2”来计算 overall_force（这是作用在 idx1 上的力）
        # 若当前点是 idx1 (s=+1)：x1=xi, x2=xj，贡献 +overall_force
        # 若当前点是 idx2 (s=-1)：x1=xj, x2=xi，贡献 -overall_force
        if s > 0.0:
            x1 = xi; v1 = vi
            x2 = xj; v2 = vj
        else:
            x1 = xj; v1 = vj
            x2 = xi; v2 = vi

        rest = rest_lengths[e]

        dis = x2 - x1
        dis_len = wp.length(dis)
        d = dis / wp.max(dis_len, 1e-6)

        kspring = wp.clamp(expY, low=spring_Y_min, high=spring_Y_max)
        spring_force = kspring * (dis_len / rest - 1.0) * d

        v_rel = wp.dot(v2 - v1, d)
        dashpot_force = dashpot_damping * v_rel * d

        overall_force = spring_force + dashpot_force  # 这是“作用在 idx1(x1) 上的力”

        force_sum += s * overall_force  # s=+1 -> idx1 得到 +F；s=-1 -> idx2 得到 -F

    # 覆盖写：不需要 atomic，也不需要先 clear_forces（想省一次带宽的话可以把 clear_forces 跳过）
    f_out[i] = force_sum



@wp.kernel
def precompute_spring_k(
    spring_Y: wp.array(dtype=float),      # log stiffness
    spring_Y_min: float,
    spring_Y_max: float,
    spring_k: wp.array(dtype=float),      # 输出：clamp(exp(Y), [min,max])，若 <=min 则为 0
):
    e = wp.tid()
    expY = wp.exp(spring_Y[e])  # 只算一次
    if expY <= spring_Y_min:
        spring_k[e] = 0.0
    else:
        spring_k[e] = wp.clamp(expY, low=spring_Y_min, high=spring_Y_max)



@wp.kernel
def eval_springs_fast(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    control_x: wp.array(dtype=wp.vec3),
    control_v: wp.array(dtype=wp.vec3),
    num_object_points: int,

    springs: wp.array(dtype=wp.vec2i),
    inv_rest: wp.array(dtype=float),      # 1/rest_lengths[e]，常量
    spring_k: wp.array(dtype=float),      # 预计算得到的 stiffness（0 表示禁用）

    dashpot_damping: float,
    f: wp.array(dtype=wp.vec3),
):
    e = wp.tid()

    k = spring_k[e]
    if k == 0.0:
        return

    idx1 = springs[e][0]
    idx2 = springs[e][1]

    # x1/v1
    if idx1 >= num_object_points:
        x1 = control_x[idx1 - num_object_points]
        v1 = control_v[idx1 - num_object_points]
    else:
        x1 = x[idx1]
        v1 = v[idx1]

    # x2/v2
    if idx2 >= num_object_points:
        x2 = control_x[idx2 - num_object_points]
        v2 = control_v[idx2 - num_object_points]
    else:
        x2 = x[idx2]
        v2 = v[idx2]

    dis = x2 - x1
    dis_len = wp.length(dis)
    d = dis / wp.max(dis_len, 1e-6)

    # dis_len/rest - 1  => dis_len * inv_rest - 1
    strain = dis_len * inv_rest[e] - 1.0
    spring_force = k * strain * d

    v_rel = wp.dot(v2 - v1, d)
    dashpot_force = dashpot_damping * v_rel * d

    overall_force = spring_force + dashpot_force

    if idx1 < num_object_points:
        wp.atomic_add(f, idx1, overall_force)
    if idx2 < num_object_points:
        wp.atomic_sub(f, idx2, overall_force)




@wp.kernel
def compute_edge_forces(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    num_object_points: int,

    springs: wp.array(dtype=wp.vec2i),

    inv_rest: wp.array(dtype=float),     # 1/rest
    spring_k: wp.array(dtype=float),     # clamp(exp(Y))
    dashpot_damping: float,

    # control interpolation (替代 set_control_points kernel)
    num_substeps: int,
    step: int,
    original_control: wp.array(dtype=wp.vec3),
    target_control: wp.array(dtype=wp.vec3),

    edge_force: wp.array(dtype=wp.vec3),  # out: force on idx1
):
    e = wp.tid()

    k = spring_k[e]
    if k == 0.0:
        edge_force[e] = wp.vec3(0.0, 0.0, 0.0)
        return

    idx1 = springs[e][0]
    idx2 = springs[e][1]

    # x1/v1
    if idx1 >= num_object_points:
        cp = idx1 - num_object_points
        t = float(step + 1) / float(num_substeps)
        x1 = original_control[cp] + (target_control[cp] - original_control[cp]) * t
        v1 = wp.vec3(0.0, 0.0, 0.0)
    else:
        x1 = x[idx1]
        v1 = v[idx1]

    # x2/v2
    if idx2 >= num_object_points:
        cp = idx2 - num_object_points
        t = float(step + 1) / float(num_substeps)
        x2 = original_control[cp] + (target_control[cp] - original_control[cp]) * t
        v2 = wp.vec3(0.0, 0.0, 0.0)
    else:
        x2 = x[idx2]
        v2 = v[idx2]

    dis = x2 - x1
    dis_len = wp.length(dis)
    d = dis / wp.max(dis_len, 1e-6)

    strain = dis_len * inv_rest[e] - 1.0
    spring_force = k * strain * d

    v_rel = wp.dot(v2 - v1, d)
    dashpot_force = dashpot_damping * v_rel * d

    edge_force[e] = spring_force + dashpot_force  # force on idx1




@wp.kernel
def csr_accum_and_integrate_ground(
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    masses: wp.array(dtype=wp.float32),

    # CSR (vertex -> incident edges)
    row_ptr: wp.array(dtype=wp.int32),
    edge_id: wp.array(dtype=wp.int32),
    sign: wp.array(dtype=wp.float32),

    edge_force: wp.array(dtype=wp.vec3),   # force on idx1

    dt: float,
    drag_factor: float,                    # exp(-dt*drag_damping) in python
    reverse_factor: float,
    collide_elas: wp.array(dtype=float),
    collide_fric: wp.array(dtype=float),

    x_new: wp.array(dtype=wp.vec3),
    v_new: wp.array(dtype=wp.vec3),
):
    i = wp.tid()

    # ---- accumulate force (overwrite style; no clear_forces needed) ----
    fsum = wp.vec3(0.0, 0.0, 0.0)
    start = row_ptr[i]
    end = row_ptr[i + 1]
    for p in range(start, end):
        e = edge_id[p]
        s = sign[p]
        fsum += s * edge_force[e]   # +F for idx1, -F for idx2

    # ---- update velocity (replicate update_vel_from_force but no exp) ----
    x0 = x[i]
    v0 = v[i]
    m0 = masses[i]

    all_force = fsum + m0 * wp.vec3(0.0, 0.0, -9.8) * reverse_factor
    a = all_force / m0
    v_after = (v0 + a * dt) * drag_factor

    # ---- ground collision + integrate (replicate integrate_ground_collision) ----
    normal = wp.vec3(0.0, 0.0, 1.0) * reverse_factor
    x_z = x0[2]
    v_z = v_after[2]
    next_x_z = (x_z + v_z * dt) * reverse_factor

    if next_x_z < 0.0 and v_z * reverse_factor < -1e-4:
        v_normal = wp.dot(v_after, normal) * normal
        v_tao = v_after - v_normal
        v_normal_len = wp.length(v_normal)
        v_tao_len = wp.max(wp.length(v_tao), 1e-6)

        ce = wp.clamp(collide_elas[0], low=0.0, high=1.0)
        cf = wp.clamp(collide_fric[0], low=0.0, high=2.0)

        v_normal_new = -ce * v_normal
        alpha = wp.max(
            0.0,
            1.0 - cf * (1.0 + ce) * v_normal_len / v_tao_len,
        )
        v_tao_new = alpha * v_tao

        v1 = v_normal_new + v_tao_new
        toi = -x_z / v_z
    else:
        v1 = v_after
        toi = 0.0

    x_new[i] = x0 + v_after * toi + v1 * (dt - toi)
    v_new[i] = v1




@wp.kernel
def csr_accum_update_vel(
    v: wp.array(dtype=wp.vec3),
    edge_force: wp.array(dtype=wp.vec3),
    row_ptr: wp.array(dtype=wp.int32),
    edge_id: wp.array(dtype=wp.int32),
    sign: wp.array(dtype=wp.float32),
    masses: wp.array(dtype=wp.float32),
    dt: float,
    drag_factor: float,
    reverse_factor: float,
    v_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()

    fsum = wp.vec3(0.0, 0.0, 0.0)
    start = row_ptr[i]
    end = row_ptr[i + 1]
    # print("哈哈")
    # print(end-start)
    for p in range(start, end):
        e = edge_id[p]
        fsum += sign[p] * edge_force[e]

    m = masses[i]
    a = (fsum + m * wp.vec3(0.0, 0.0, -9.8) * reverse_factor) / m
    v1 = v[i] + a * dt
    v_out[i] = v1 * drag_factor





# kernel_6
# 施加力以后，更新顶点速度
@wp.kernel
def update_vel_from_force(
    v: wp.array(dtype=wp.vec3), # 顶点的速度向量数组
    f: wp.array(dtype=wp.vec3), # 顶点的外力向量数组
    masses: wp.array(dtype=wp.float32), #顶点的质量数组
    dt: float, # 时间步长
    drag_damping: float, # 速度阻尼系数
    reverse_factor: float, # 反向因子
    v_new: wp.array(dtype=wp.vec3), #输出的新的速度数组
):
    tid = wp.tid() # 获取当前线程ID
    
    # 读取当前顶点的当前速度、力量、质量数据
    v0 = v[tid] #读取当前顶点的当前速度向量
    f0 = f[tid] #读取当前顶点的当前力向量
    m0 = masses[tid] #读取当前顶点的当前质量向量

    drag_damping_factor = wp.exp(-dt * drag_damping) # 计算速度阻尼因子(指数衰减)
    all_force = f0 + m0 * wp.vec3(0.0, 0.0, -9.8) * reverse_factor # 计算总受力情况=外力f+重力
    a = all_force / m0 # 计算加速度
    v1 = v0 + a * dt # 更新后速度=更新前速度+加速度*时间
    v2 = v1 * drag_damping_factor # 应用速度阻尼

    v_new[tid] = v2 # 输出最后的应用速度阻尼以后的新的速度向量

@wp.func
def loop(
    i: int, # 当前处理的顶点索引
    # 碰撞索引表 collision_indices[i][k]：顶点 i 的第 k 个碰撞对手的索引
    collision_indices: wp.array2d(dtype=wp.int32), 
    collision_number: wp.array(dtype=wp.int32),  # 每个顶点的碰撞次数
    x: wp.array(dtype=wp.vec3), # 顶点的位置数组
    v: wp.array(dtype=wp.vec3), # 顶点的速度数组
    masses: wp.array(dtype=wp.float32), # 顶点质量数组
    masks: wp.array(dtype=wp.int32), # 物体标识数组
    collision_dist: float, # 碰撞距离阈值
    clamp_collide_object_elas: float, # 弹性系数（已约束到[0,1]）
    clamp_collide_object_fric: float, # 摩擦系数（已约束到[0,2]）
):
    x1 = x[i] # 当前顶点位置向量
    v1 = v[i] # 当前顶点速度向量
    m1 = masses[i] # 当前顶点质量
    mask1 = masks[i] # 当前顶点所属物体标识


    # print("碰撞数量")
    # print(collision_number)
    valid_count = float(0.0) # 有效碰撞数量
    J_sum = wp.vec3(0.0, 0.0, 0.0) # 总冲量，初始值为(0,0,0)
    for k in range(collision_number[i]):# 遍历当前顶点的所有碰撞对手
        # collision_indices[i][k]：第i个顶点第k次碰撞的对手顶点的索引
        index = collision_indices[i][k] # 获取碰撞对手顶点索引
        x2 = x[index] # 对手顶点位置
        v2 = v[index] # 对手顶点速度 
        m2 = masses[index] # 对手顶点质量
        mask2 = masks[index] # 对手顶点所属物体标识

        # 顶点i和顶点index两个顶点
        dis = x2 - x1 # 两个顶点之间的位置向量
        dis_len = wp.length(dis) # 两顶点之间的距离大小
        relative_v = v2 - v1 # 两个顶点之间的相对速度向量
        # If the distance is less than the collision distance and the two points are moving towards each other
        # 碰撞条件判断：两个顶点之间小于碰撞距离，且两个点是相互靠近的
        if (
            mask1 != mask2 # 排除同一个物体的点
            and dis_len < collision_dist # 两个顶点之间小于碰撞距离
            and wp.dot(dis, relative_v) < -1e-4 # 相对速度与位移方向相反
        ):
            valid_count += 1.0 #则标记为有效碰撞

            collision_normal = dis / wp.max(dis_len, 1e-6) # 碰撞向量(i.e. 两个顶点位置向量dis的单位向量)
            v_rel_n = wp.dot(relative_v, collision_normal) * collision_normal # 相对速度的法向分量
            # 根据法向冲量的公式计算法向冲量
            impulse_n = (-(1.0 + clamp_collide_object_elas) * v_rel_n) / (
                1.0 / m1 + 1.0 / m2
            )


            v_rel_n_length = wp.length(v_rel_n) # 相对速度的法向分量大小

            v_rel_t = relative_v - v_rel_n # 相对速度的切向分量
            v_rel_t_length = wp.max(wp.length(v_rel_t), 1e-6) # 相对速度的切向分量的大小
            # 摩擦强度由 μ(1+e)|v_n|/|v_t| 控制（μ为摩擦系数，e为弹性系数）
            a = wp.max(
                0.0,
                1.0
                - clamp_collide_object_fric
                * (1.0 + clamp_collide_object_elas)
                * v_rel_n_length
                / v_rel_t_length,
            )
            # 根据切向冲量计算公式计算切向冲量
            impulse_t = (a - 1.0) * v_rel_t / (1.0 / m1 + 1.0 / m2)

            # 总冲量=法向+切向
            J = impulse_n + impulse_t
            
            # 累加到总冲量，总冲量是对所有碰撞物体的累加
            J_sum += J
    # 返回有效碰撞，总冲量
    return valid_count, J_sum

# kernel_7 检测空间中可能出现的碰撞
@wp.kernel(enable_backward=False)
def update_potential_collision(
    x: wp.array(dtype=wp.vec3), # 顶点的位置向量
    masks: wp.array(dtype=wp.int32), # 标识数组？
    collision_dist: float, # 判断碰撞与否的距离阈值(距离低于这个值就判定碰撞)
    grid: wp.uint64, # 空间哈希网格
    collision_indices: wp.array2d(dtype=wp.int32), # 输出数组，记录每个顶点与其他顶点的碰撞索引
    collision_number: wp.array(dtype=wp.int32), # 输出数组，记录每个点的碰撞数量
):
    tid = wp.tid() # 获取当前线程ID

    # order threads by cell
    # 通过空间哈希网络对线程进行重新排序，将原始线程ID tid映射成新的线程ID i (该映射是按照网格单元格顺序的映射)
    i = wp.hash_grid_point_id(grid, tid)  

    x1 = x[i] # ID为i的顶点的位置
    mask1 = masks[i] # ID为i的顶点的标识

    # wp.hash_grid_query：在空间哈希网格中查询距离 x1 在 5.0 * collision_dist 范围内的所有邻近顶点。
    neighbors = wp.hash_grid_query(grid, x1, collision_dist * 5.0) 
    for index in neighbors: # 遍历所有邻近顶点
        if index != i:      # 排除自身
            x2 = x[index]   # 当前邻近顶点的位置
            mask2 = masks[index] # 邻近顶点的所属物体标识

            dis = x2 - x1 # 计算当前顶点i和邻近顶点idex之间的向量
            dis_len = wp.length(dis) # 计算当前顶点i和邻近顶点idex之间的距离
            # If the distance is less than the collision distance and the two points are moving towards each other
            # 如果距离小于碰撞距离阈值，且两个顶点正在相互接近
            if mask1 != mask2 and dis_len < collision_dist:
                collision_indices[i][collision_number[i]] = index # 将碰撞顶点的索引 index 存入 collision_indices[i]
                collision_number[i] += 1 # 则碰撞数量+1


# kernel_8 处理物体碰撞和响应
@wp.kernel
def object_collision(
    x: wp.array(dtype=wp.vec3), # 顶点位置向量
    v: wp.array(dtype=wp.vec3), # 顶点速度向量
    masses: wp.array(dtype=wp.float32), # 顶点质量数组
    masks: wp.array(dtype=wp.int32), # 顶点的物体标识数组
    collide_object_elas: wp.array(dtype=float), # 顶点碰撞弹性系数数组
    collide_object_fric: wp.array(dtype=float), # 顶点碰撞摩擦系数数组
    collision_dist: float, # 碰撞距离阈值
    collision_indices: wp.array2d(dtype=wp.int32), # 碰撞索引表
    collision_number: wp.array(dtype=wp.int32), # 每个顶点的碰撞次数
    v_new: wp.array(dtype=wp.vec3), # 碰撞后的新速度
):
    tid = wp.tid() # 当前线程处理的顶点ID

    v1 = v[tid] # 当前顶点速度
    m1 = masses[tid] # 当前顶点质量

    # 约束弹性系数到(0,1),约束摩擦系数到(0,2)
    clamp_collide_object_elas = wp.clamp(collide_object_elas[0], low=0.0, high=1.0)
    clamp_collide_object_fric = wp.clamp(collide_object_fric[0], low=0.0, high=2.0)

    # 调用loop函数计算总冲量
    valid_count, J_sum = loop(
        tid,
        collision_indices,
        collision_number,
        x,
        v,
        masses,
        masks,
        collision_dist,
        clamp_collide_object_elas,
        clamp_collide_object_fric,
    )

    if valid_count > 0: # 如果有效碰撞数量大于0
        J_average = J_sum / valid_count # 平均冲量=总冲量/有效碰撞数量
        v_new[tid] = v1 - J_average / m1 # 新的速度=旧的速度-平均冲量/质量
    else:
        v_new[tid] = v1 # 否则，有效碰撞数量=0,则速度保持不变，新的速度=旧的速度

# kernel_9 处理地面碰撞相应
@wp.kernel
def integrate_ground_collision(
    x: wp.array(dtype=wp.vec3), # 顶点的位置向量数组
    v: wp.array(dtype=wp.vec3), # 顶点的速度向量数组
    collide_elas: wp.array(dtype=float), # 地面的弹性系数
    collide_fric: wp.array(dtype=float), # 地面的摩擦系数
    dt: float, # 时间步长
    reverse_factor: float, # 地面方向系数(1或者-1)
    x_new: wp.array(dtype=wp.vec3), # 碰撞后位置
    v_new: wp.array(dtype=wp.vec3), # 碰撞后速度
):
    tid = wp.tid() # 当前线程处理的顶点ID为tid

    x0 = x[tid] # 当前顶点位置向量
    v0 = v[tid] # 当前顶点速度向量

    normal = wp.vec3(0.0, 0.0, 1.0) * reverse_factor # 地面的法线方向(单位向量)

    x_z = x0[2] # 当前顶点z坐标
    v_z = v0[2] # 当前顶点z方向速度
    next_x_z = (x_z + v_z * dt) * reverse_factor # 预测下一时刻的z坐标(考虑方向系数)

    # 与地面碰撞条件判断:
    # 预测下一时刻顶点穿透地面（next_x_z < 0）
    # 速度条件：顶点朝向地面运动（v_z * reverse_factor < 0）（地面方向和物体z轴速度方向相反）
    # -1e-4是避免浮点误差的阈值
    if next_x_z < 0.0 and v_z * reverse_factor < -1e-4:
        # Ground Collision
        v_normal = wp.dot(v0, normal) * normal # 法向速度分量(垂直于地面)
        v_tao = v0 - v_normal # 切向速度分量(平行于地面)
        v_normal_length = wp.length(v_normal) # 法向速度分量大小
        v_tao_length = wp.max(wp.length(v_tao), 1e-6) # 切向速度分量大小
        clamp_collide_elas = wp.clamp(collide_elas[0], low=0.0, high=1.0) # 约束弹性系数到(0,1)
        clamp_collide_fric = wp.clamp(collide_fric[0], low=0.0, high=2.0) # 约束摩擦系数到(0,2)

        # 法向速度更新(反弹)，e=0,法向速度相反且大小不变
        v_normal_new = -clamp_collide_elas * v_normal

        # 切向速度更新
        # 库伦摩擦模型：切向速度衰减系数a，在(0,1)范围内
        # 摩擦强度由 μ(1+e)|v_n|/|v_t| 控制（μ为摩擦系数，e为弹性系数）
        a = wp.max(
            0.0,
            1.0
            - clamp_collide_fric
            * (1.0 + clamp_collide_elas)
            * v_normal_length
            / v_tao_length,
        )
        # 切向速度更新，新的切线速度=切向速度衰减系数a*切向速度
        v_tao_new = a * v_tao
        
        # 与地面碰撞后速度后更新
        v1 = v_normal_new + v_tao_new
        # toi，从当前位置到刚好接触地面的时间
        toi = -x_z / v_z
    # 无碰撞情况下，速度不变，无碰撞时间偏移
    else:
        v1 = v0
        toi = 0.0
    # 分段更新位置向量
    x_new[tid] = x0 + v0 * toi + v1 * (dt - toi)
    # 更新速度参量
    v_new[tid] = v1

# kernel_9 处理地面碰撞相应
# 假设没有碰撞
@wp.kernel
def integrate_ground_collision_new(
    x: wp.array(dtype=wp.vec3), # 顶点的位置向量数组
    v: wp.array(dtype=wp.vec3), # 顶点的速度向量数组
    collide_elas: wp.array(dtype=float), # 地面的弹性系数
    collide_fric: wp.array(dtype=float), # 地面的摩擦系数
    dt: float, # 时间步长
    reverse_factor: float, # 地面方向系数(1或者-1)
    x_new: wp.array(dtype=wp.vec3), # 碰撞后位置
    v_new: wp.array(dtype=wp.vec3), # 碰撞后速度
):
    tid = wp.tid() # 当前线程处理的顶点ID为tid

    x0 = x[tid] # 当前顶点位置向量
    v0 = v[tid] # 当前顶点速度向量

    normal = wp.vec3(0.0, 0.0, 1.0) * reverse_factor # 地面的法线方向(单位向量)

    x_z = x0[2] # 当前顶点z坐标
    v_z = v0[2] # 当前顶点z方向速度
    next_x_z = (x_z + v_z * dt) * reverse_factor # 预测下一时刻的z坐标(考虑方向系数)

    # 与地面碰撞条件判断:
    # 预测下一时刻顶点穿透地面（next_x_z < 0）
    # 速度条件：顶点朝向地面运动（v_z * reverse_factor < 0）（地面方向和物体z轴速度方向相反）
    # -1e-4是避免浮点误差的阈值
    # if next_x_z < 0.0 and v_z * reverse_factor < -1e-4:
    #     # Ground Collision
    #     v_normal = wp.dot(v0, normal) * normal # 法向速度分量(垂直于地面)
    #     v_tao = v0 - v_normal # 切向速度分量(平行于地面)
    #     v_normal_length = wp.length(v_normal) # 法向速度分量大小
    #     v_tao_length = wp.max(wp.length(v_tao), 1e-6) # 切向速度分量大小
    #     clamp_collide_elas = wp.clamp(collide_elas[0], low=0.0, high=1.0) # 约束弹性系数到(0,1)
    #     clamp_collide_fric = wp.clamp(collide_fric[0], low=0.0, high=2.0) # 约束摩擦系数到(0,2)

    #     # 法向速度更新(反弹)，e=0,法向速度相反且大小不变
    #     v_normal_new = -clamp_collide_elas * v_normal

    #     # 切向速度更新
    #     # 库伦摩擦模型：切向速度衰减系数a，在(0,1)范围内
    #     # 摩擦强度由 μ(1+e)|v_n|/|v_t| 控制（μ为摩擦系数，e为弹性系数）
    #     a = wp.max(
    #         0.0,
    #         1.0
    #         - clamp_collide_fric
    #         * (1.0 + clamp_collide_elas)
    #         * v_normal_length
    #         / v_tao_length,
    #     )
    #     # 切向速度更新，新的切线速度=切向速度衰减系数a*切向速度
    #     v_tao_new = a * v_tao
        
    #     # 与地面碰撞后速度后更新
    #     v1 = v_normal_new + v_tao_new
    #     # toi，从当前位置到刚好接触地面的时间
    #     toi = -x_z / v_z
    # # 无碰撞情况下，速度不变，无碰撞时间偏移
    # else:
    v1 = v0
    toi = 0.0

    # 分段更新位置向量
    x_new[tid] = x0 + v0 * toi + v1 * (dt - toi)
    # 更新速度参量
    v_new[tid] = v1



# kernel_10 计算每个真实点GT和所有Pred之间的欧式距离
@wp.kernel(enable_backward=False) #enable_backward=False：禁用自动微分（仅用于前向计算）
def compute_distances(
    pred: wp.array(dtype=wp.vec3), # 预测点位置数组，N_pred个点
    gt: wp.array(dtype=wp.vec3),  # 真是点位置数组，N-gt个点
    # 真实点有效掩码，允许部分GT点标记为无效，如遮挡点、缺失数据，避免无效点污染距离计算
    gt_mask: wp.array(dtype=wp.int32), 
    distances: wp.array2d(dtype=float), # 输出距离矩阵（N_gt x N_pred）
):
    i, j = wp.tid() # 获取当前线程的2D索引（i=GT点ID，j=Pred点ID）
    # 每个线程处理一个 (GT点, Pred点) 对。
    # 线程网格维度为 (N_gt, N_pred)。
    if gt_mask[i] == 1: # 如果是有效的GT点
        dist = wp.length(gt[i] - pred[j]) # 计算欧式距离
        distances[i, j] = dist # 将欧式距离放到distances矩阵里面
    else:
        distances[i, j] = 1e6 # 如果是无效的GT点，填充成大数

# kernal_11 找到距离GT点最近的预测点的索引
@wp.kernel(enable_backward=False)
def compute_neigh_indices(
    distances: wp.array2d(dtype=float), # 输入距离矩阵(N_gt x N_pred)
    neigh_indices: wp.array(dtype=wp.int32), # 输出每个GT点的最近邻Pred点索引
):
    i = wp.tid() # 当前线程处理的GT点id
    min_dist = float(1e6) # 初始化最小距离(大数)
    min_index = int(-1) # 初始化最近邻索引(无效值)
    for j in range(distances.shape[1]): # 遍历每一个预测点
        if distances[i, j] < min_dist: # 如果GT点i和预测点j之间的距离小于最小距离
            min_dist = distances[i, j] # 更新最小距离，最小距离=GT点i和预测点j之间的距离
            min_index = j # 最近邻预测点索引=j
    neigh_indices[i] = min_index # 把最邻近索引放到数组neigh_indices[i]

# kernal_12 计算chamfer距离下预测点云和真实点云之间的损失值
@wp.kernel
def compute_chamfer_loss(
    pred: wp.array(dtype=wp.vec3), # 预测点云位置
    gt: wp.array(dtype=wp.vec3), # 真实点云位置
    gt_mask: wp.array(dtype=wp.int32), # 真实有效性掩码
    num_valid: int, # 有效真实点的总数
    neigh_indices: wp.array(dtype=wp.int32), # 每个GT点的最近邻预测点索引
    loss_weight: float, # 损失权重系数
    chamfer_loss: wp.array(dtype=float), # 输出损失值
):
    i = wp.tid() # 当前线程处理的GT点索引
    if gt_mask[i] == 1: # 当GT点i是有效点的时候
        min_pred = pred[neigh_indices[i]] #获取当前GT点的最近邻预测点
        min_dist = wp.length(min_pred - gt[i]) # 计算最近邻预测点和GT点之间的欧式距离
        # 计算最后的最小距离
        # 最后的最小距离=权重*最小距离的L2范数/有效点的数量
        final_min_dist = loss_weight * min_dist * min_dist / float(num_valid)
        # 把final_min_dist加到chamfer数组的0这个位置
        wp.atomic_add(chamfer_loss, 0, final_min_dist)

# kernel_13  计算追踪误差
@wp.kernel
def compute_track_loss(
    pred: wp.array(dtype=wp.vec3), # 预测点云的位置数组
    gt: wp.array(dtype=wp.vec3), # 真实点云的位置数组
    gt_mask: wp.array(dtype=wp.int32), # 标记那些GT点是有效的(1=有效，0=无效)
    num_valid: int, # 有效GT点的总数
    loss_weight: float, # 损失权重系数
    track_loss: wp.array(dtype=float), # 输出损失值的数组(通常大小为1)
):
    i = wp.tid() # 获取当前线程ID，对应处理的GT点索引
    if gt_mask[i] == 1: # 如果GT点i标记为有效
        # Calculate the smooth l1 loss modifed from fvcore.nn.smooth_l1_loss
        pred_x = pred[i][0] # 预测点的x坐标
        pred_y = pred[i][1] # 预测点的y坐标
        pred_z = pred[i][2] # 预测点的z坐标
        gt_x = gt[i][0] # 真实点的x坐标
        gt_y = gt[i][1] # 真实点的y坐标
        gt_z = gt[i][2] # 真实点的z坐标

        dist_x = wp.abs(pred_x - gt_x) # x坐标绝对误差
        dist_y = wp.abs(pred_y - gt_y) # y坐标绝对误差
        dist_z = wp.abs(pred_z - gt_z) # z坐标绝对误差
        
        # x坐标损失
        if dist_x < 1.0: # 如果x坐标绝对误差小于1
            temp_track_loss_x = 0.5 * (dist_x**2.0) # 则temp_track_loss_x等于0.5*dist_x的平方
        else:
            temp_track_loss_x = dist_x - 0.5  # 否则temp_track_loss_x等于dist_x-0.5

        if dist_y < 1.0: # 如果y坐标绝对误差小于1
            temp_track_loss_y = 0.5 * (dist_y**2.0)  # 则temp_track_loss_y等于0.5*dist_y的平方
        else:
            temp_track_loss_y = dist_y - 0.5 # 否则temp_track_loss_y等于0.5*dist_y的平方

        if dist_z < 1.0: # 如果z坐标绝对误差小于1
            temp_track_loss_z = 0.5 * (dist_z**2.0) # 则temp_track_loss_z等于0.5*dist_z的平方
        else:
            temp_track_loss_z = dist_z - 0.5 # 否则temp_track_loss_y等于0.5*dist_y的平方

        # tamp_track_loss是x,y,z三个方向的损失的和 
        temp_track_loss = temp_track_loss_x + temp_track_loss_y + temp_track_loss_z 
        
        # 归一化因子average_factor=有效GT点的总数*坐标维度(这里是3,因为有x,y,z三种坐标维度)
        average_factor = float(num_valid) * 3.0

        final_track_loss = loss_weight * temp_track_loss / average_factor
        # 把final_track_loss加到track_loss的第一个维度去
        wp.atomic_add(track_loss, 0, final_track_loss) # track_loss就是float型数组，一般大小为1,
        

# kernel_14
# 初始化数组的第一个元素
# 输入为input,将output数组的0位置写为input
@wp.kernel(enable_backward=False)
def set_int(input: int, output: wp.array(dtype=wp.int32)):
    output[0] = input

# kernel_15
# 计算两个速度向量数组的差值(有点像加速度，暂且叫加速度)
# 每个线程处理一个顶点
@wp.kernel(enable_backward=False)
def update_acc(
    v1: wp.array(dtype=wp.vec3), # 三维速度向量的数组1
    v2: wp.array(dtype=wp.vec3), # 三维速度向量的数组2
    prev_acc: wp.array(dtype=wp.vec3), # 速度向量的差值的储存数组
):
    tid = wp.tid() # 获取当前线程ID
    prev_acc[tid] = v2[tid] - v1[tid]   # 逐元素向量减法

# kernel_16
# 计算加速度损失
@wp.kernel
def compute_acc_loss(
    v1: wp.array(dtype=wp.vec3), # 前一时刻速度场(矢量数组)
    v2: wp.array(dtype=wp.vec3), # 当前时刻速度场(矢量数组)
    prev_acc: wp.array(dtype=wp.vec3), # 上一帧加速度值(矢量数组)
    num_object_points: int, # 物体包含的顶点/例子数量
    acc_count: wp.array(dtype=wp.int32), # 计算标志(1=激活计算)
    acc_weight: float, # 损失权重系数
    acc_loss: wp.array(dtype=wp.float32), # 输出损失值(单元素数组)
):
    if acc_count[0] == 1: # 条件检查(是否启用损失计算)
        # Calculate the smooth l1 loss modifed from fvcore.nn.smooth_l1_loss
        # 计算当前加速度
        tid = wp.tid() # 获取当前线程处理的粒子ID
        cur_acc = v2[tid] - v1[tid] # 矢量减法：当前加速度=v2-v1
        cur_x = cur_acc[0] # 当前加速度提取x分量
        cur_y = cur_acc[1] # 当前加速度提取y分量
        cur_z = cur_acc[2] # 当前加速度提取z分量

        prev_x = prev_acc[tid][0] # 上一帧加速度x分量
        prev_y = prev_acc[tid][1] # 上一帧加速度y分量
        prev_z = prev_acc[tid][2] # 上一帧加速度z分量

        dist_x = wp.abs(cur_x - prev_x) # 加速度x分量，上一帧到下一帧的变化量的绝对值
        dist_y = wp.abs(cur_y - prev_y) # 加速度y分量，上一帧到下一帧的变化量的绝对值
        dist_z = wp.abs(cur_z - prev_z) # 加速度z分量，上一帧到下一帧的变化量的绝对值
        
        # 加速度x分量的变化值平滑L1损失
        if dist_x < 1.0:
            temp_acc_loss_x = 0.5 * (dist_x**2.0)
        else:
            temp_acc_loss_x = dist_x - 0.5
        
        # 加速度y分量的变化值平滑L1损失
        if dist_y < 1.0:
            temp_acc_loss_y = 0.5 * (dist_y**2.0)
        else:
            temp_acc_loss_y = dist_y - 0.5

        # 加速度z分量的变化值平滑L1损失
        if dist_z < 1.0:
            temp_acc_loss_z = 0.5 * (dist_z**2.0)
        else:
            temp_acc_loss_z = dist_z - 0.5

        # acc_loss等于三个方向加速度的loss和
        temp_acc_loss = temp_acc_loss_x + temp_acc_loss_y + temp_acc_loss_z

        # 计算归一化因子（点数×3个分量）
        average_factor = float(num_object_points) * 3.0

        # 加权并归一化最终损失
        final_acc_loss = acc_weight * temp_acc_loss / average_factor

        # final_acc_loss累加到acc_loss[0]
        wp.atomic_add(acc_loss, 0, final_acc_loss)

# kernel_17
# 计算最后的总损失
# 总损失=chamfer距离损失+轨迹跟踪损失+加速度平滑损失
# 实际上是单线程操作
@wp.kernel
def compute_final_loss(
    chamfer_loss: wp.array(dtype=wp.float32), # 输入：chamfer距离损失，表面看是数组，但是只有一个元素
    track_loss: wp.array(dtype=wp.float32), # 输入：轨迹跟踪损失，表面看是数组，但是只有一个元素
    acc_loss: wp.array(dtype=wp.float32), # 输入：加速度平滑损失，表面看是数组，但是只有一个元素
    loss: wp.array(dtype=wp.float32), # 输出：总损失，表面看是数组，但是只有一个元素
):
    # 总损失=全部加起来
    loss[0] = chamfer_loss[0] + track_loss[0] + acc_loss[0]

# kernel_18
# 计算simple_loss,三维位置预测误差计算
# 与track_loss比起来，不带权重；且将最后的final_simple_loss加到总损失中loss

@wp.kernel
def compute_simple_loss(
    pred: wp.array(dtype=wp.vec3),
    gt: wp.array(dtype=wp.vec3),
    num_object_points: int,
    loss: wp.array(dtype=wp.float32),
):
    # Calculate the smooth l1 loss modifed from fvcore.nn.smooth_l1_loss
    tid = wp.tid()
    pred_x = pred[tid][0]
    pred_y = pred[tid][1]
    pred_z = pred[tid][2]

    gt_x = gt[tid][0]
    gt_y = gt[tid][1]
    gt_z = gt[tid][2]

    dist_x = wp.abs(pred_x - gt_x)
    dist_y = wp.abs(pred_y - gt_y)
    dist_z = wp.abs(pred_z - gt_z)

    if dist_x < 1.0:
        temp_simple_loss_x = 0.5 * (dist_x**2.0)
    else:
        temp_simple_loss_x = dist_x - 0.5

    if dist_y < 1.0:
        temp_simple_loss_y = 0.5 * (dist_y**2.0)
    else:
        temp_simple_loss_y = dist_y - 0.5

    if dist_z < 1.0:
        temp_simple_loss_z = 0.5 * (dist_z**2.0)
    else:
        temp_simple_loss_z = dist_z - 0.5

    temp_simple_loss = temp_simple_loss_x + temp_simple_loss_y + temp_simple_loss_z

    average_factor = float(num_object_points) * 3.0

    final_simple_loss = temp_simple_loss / average_factor

    wp.atomic_add(loss, 0, final_simple_loss)


@wp.kernel
def object_collision_and_integrate_ground(
    x: wp.array(dtype=wp.vec3),
    v_in: wp.array(dtype=wp.vec3),              # v_before_collision（来自 csr_accum_update_vel）
    inv_masses: wp.array(dtype=wp.float32),     # 1/m
    masks: wp.array(dtype=wp.int32),

    # object collision params (pre-clamped scalars)
    collide_object_elas: wp.array(dtype=float),   # len=1
    collide_object_fric: wp.array(dtype=float),   # len=1
    collision_dist2: float,                     # collision_dist^2
    collision_indices: wp.array2d(dtype=wp.int32),
    collision_number: wp.array(dtype=wp.int32),

    # ground collision params (pre-clamped scalars)
    dt: float,
    reverse_factor: float,
    collide_elas: wp.array(dtype=float),          # len=1
    collide_fric: wp.array(dtype=float),          # len=1


    # outputs
    x_out: wp.array(dtype=wp.vec3),
    v_out: wp.array(dtype=wp.vec3),
):
    i = wp.tid()

    x1 = x[i]
    v1 = v_in[i]
    inv_m1 = inv_masses[i]
    mask1 = masks[i]

    zero = float(0.0)
    one = float(1.0)

    elas_obj = wp.clamp(collide_object_elas[0], low=zero, high=one)
    fric_obj = wp.clamp(collide_object_fric[0], low=zero, high=float(2.0))
    elas_ground   = wp.clamp(collide_elas[0],   low=zero, high=one)
    fric_ground   = wp.clamp(collide_fric[0],  low=zero, high=float(2.0))



    # -------------------------
    # 1) object collision: compute average impulse J_avg, then v_after = v1 - J_avg / m1
    #    (原版：v_new = v1 - (J_sum/valid_count)/m1)
    # -------------------------
    valid = float(0.0)
    J_sum = wp.vec3(float(0.0), float(0.0), float(0.0))

    # one = float(1.0)
    eps_d2 = float(1.0e-12)
    eps_t  = float(1.0e-6)
    toward = float(-1.0e-4)

    ncnt = int(collision_number[i])
    for k in range(ncnt):
        j = collision_indices[i, k]

        if mask1 == masks[j]:
            continue

        dis = x[j] - x1
        dis2 = wp.dot(dis, dis)
        if dis2 >= collision_dist2:
            continue

        rel_v = v_in[j] - v1
        if wp.dot(dis, rel_v) >= toward:
            continue

        valid += one

        inv_len = one / wp.sqrt(wp.max(dis2, eps_d2))
        n = dis * inv_len

        vn_scalar = wp.dot(rel_v, n)
        v_rel_n = vn_scalar * n
        v_rel_n_length = wp.abs(vn_scalar)

        inv_m2 = inv_masses[j]
        denom = inv_m1 + inv_m2

        impulse_n = (-(one + elas_obj) * v_rel_n) / denom

        v_rel_t = rel_v - v_rel_n
        v_rel_t_len = wp.max(wp.length(v_rel_t), eps_t)

        a = wp.max(
            float(0.0),
            one - fric_obj * (one + elas_obj) * v_rel_n_length / v_rel_t_len,
        )
        impulse_t = (a - one) * v_rel_t / denom

        J_sum += (impulse_n + impulse_t)


    if valid > 0.0:
        J_avg = J_sum / valid
        v_after = v1 - J_avg * inv_m1
    else:
        v_after = v1

    # -------------------------
    # 2) ground collision + integrate (与 integrate_ground_collision 逻辑一致)
    # -------------------------
    normal = wp.vec3(0.0, 0.0, 1.0) * reverse_factor

    x_z = x1[2]
    v_z = v_after[2]
    next_x_z = (x_z + v_z * dt) * reverse_factor

    if next_x_z < 0.0 and v_z * reverse_factor < -1e-4:
        v_normal = wp.dot(v_after, normal) * normal
        v_tao = v_after - v_normal

        v_normal_len = wp.length(v_normal)
        v_tao_len = wp.max(wp.length(v_tao), 1e-6)

        v_normal_new = -elas_ground * v_normal
        alpha = wp.max(
            0.0,
            1.0 - fric_ground * (1.0 + elas_ground) * v_normal_len / v_tao_len,
        )
        v_tao_new = alpha * v_tao

        v_g = v_normal_new + v_tao_new
        toi = -x_z / v_z
    else:
        v_g = v_after
        toi = 0.0

    x_out[i] = x1 + v_after * toi + v_g * (dt - toi)
    v_out[i] = v_g





class SpringMassSystemWarp:
    def __init__(
        self,
        init_vertices, # 初始化顶点，形状为[n_vertices, 3]
        init_springs, # 初始化弹簧连接关系，每一行是两个顶点的索引
        init_rest_lengths, #初始化原长
        init_masses, # 初始化质量
        dt, # 步长
        num_substeps, # 总步数
        spring_Y, # 弹簧刚度
        collide_elas, # 弹性系数
        collide_fric, # 摩擦系数
        dashpot_damping, # 弹簧阻尼系数
        drag_damping, # 速度阻尼系数
        collide_object_elas=0.7, # 碰撞弹性系数
        collide_object_fric=0.3, # 碰撞摩擦系数
        init_masks=None, # 初始化碰撞掩码，制定哪些顶点参与碰撞
        collision_dist=0.02, # 碰撞距离阈值
        init_velocities=None, # 初始化顶点速度
        num_object_points=None, # 物体包含的点的数量
        num_surface_points=None, # 物体包含的表面的点的数量
        num_original_points=None, # 原始点的数量
        controller_points=None, # 控制点数组
        reverse_z=False, # 反转系数
        spring_Y_min=1e3, # 弹簧刚度e指数化后的最小值
        spring_Y_max=1e5, # 弹簧刚度e指数化后的最大值
        gt_object_points=None, # 真实物体的顶点
        gt_object_visibilities=None, # 真实物体的可视化点
        gt_object_motions_valid=None, # 真实物体的运动有效点
        self_collision=False, # 自我碰撞=false，是否启用自碰撞
        disable_backward=False, # 阻止向后传播=False
    ):
        logger.info(f"[SIMULATION]: Initialize the Spring-Mass System")
        self.device = cfg.device # 从全局获取设备

        # Record the parameters 记录参数
        # 初始化顶点位置：将将初始顶点从PyTorch张量转换为Warp的vec3类型，并截取前num_object_points个点（忽略控制点）。
        self.wp_init_vertices = wp.from_torch(
            init_vertices[:num_object_points].contiguous(),
            dtype=wp.vec3,
            requires_grad=False,
        )
        
        # 初始化速度
        # 若未提供初始速度，则初始化为零；否则转换格式并截取有效顶点。
        if init_velocities is None:
            self.wp_init_velocities = wp.zeros_like(
                self.wp_init_vertices, requires_grad=False
            )
        else:
            self.wp_init_velocities = wp.from_torch(
                init_velocities[:num_object_points].contiguous(),
                dtype=wp.vec3,
                requires_grad=False,
            )
        # 顶点数量n_vertices等于init_vertices数组的长度
        self.n_vertices = init_vertices.shape[0]
        # 弹簧数量n_springs等于init_springs数组的长度
        self.n_springs = init_springs.shape[0]
        

        self.dt = dt # 步长
        self.num_substeps = num_substeps # 子步数
        self.dashpot_damping = dashpot_damping # 弹簧阻尼系数
        self.drag_damping = drag_damping # 速度阻尼系数
        #lemon更新
        self.drag_factor = float(math.exp(-self.dt*self.dashpot_damping))
        self.reverse_factor = 1.0 if not reverse_z else -1.0 # 反转系数
        self.spring_Y_min = spring_Y_min # 弹簧刚度指数化最小值
        self.spring_Y_max = spring_Y_max # 弹簧刚度指数化最大值

        if controller_points is None: # 如果控制点是空
            assert num_object_points == self.n_vertices # 则顶点数量n_vertices就等于物体点的数量
        else:
            # 否则顶点数量n_vertices就等于物体点的数量+控制点的数量
            assert (controller_points.shape[1] + num_object_points) == self.n_vertices
        # 物体数量
        self.num_object_points = num_object_points

        # 控制点数量
        self.num_control_points = (
            controller_points.shape[1] if not controller_points is None else 0
        )
        # 控制点数组
        self.controller_points = controller_points

        # Deal with the any collision detection
        # 探测是否有任何碰撞
        # 碰撞标志物=0
        self.object_collision_flag = 0
        if init_masks is not None: # 如果init_masks不是None
            if torch.unique(init_masks).shape[0] > 1: # 如果init_masks第一个维度大于1
                self.object_collision_flag = 1 # 物体碰撞标志=1

        if self_collision: # 如果自我碰撞
            assert init_masks is None # 则将init_masks改为None；init_masks代表参与碰撞的点
            self.object_collision_flag = 1 # 物体碰撞标志=1
            # Make all points as the collision points # 让所有点都变成碰撞点
            init_masks = torch.arange(
                self.n_vertices, dtype=torch.int32, device=self.device
            )

        if self.object_collision_flag: # 如果物体碰撞
            self.wp_masks = wp.from_torch( # warp碰撞掩码变为提供的初始化掩码
                init_masks[:num_object_points].int(),
                dtype=wp.int32,
                requires_grad=False,
            )
            # 碰撞网格空间为哈希网络
            self.collision_grid = wp.HashGrid(128, 128, 128)
            # 碰撞距离阈值设置
            self.collision_dist = collision_dist
            # 碰撞索引，初始化为0矩阵，形状为顶点个数*500(预设每个顶点最多有500次碰撞)
            self.wp_collision_indices = wp.zeros(
                (self.wp_init_vertices.shape[0], 500),
                dtype=wp.int32,
                requires_grad=False,
            )
            # 碰撞次数，初始化为全等于0的一维数组，大小为顶点个数
            self.wp_collision_number = wp.zeros(
                (self.wp_init_vertices.shape[0]), dtype=wp.int32, requires_grad=False
            )

        # Initialize the GT for calculating losses
        # 初始化真实数据
        self.gt_object_points = gt_object_points
        # 如果数据是真实的
        if cfg.data_type == "real":
            # gt_object_visibilities是顶点可见性标签，=1表示可见，=0表示不可见
            # 用途：在损失计算中忽略被挡住的顶点(如被其他物体挡住的点)
            self.gt_object_visibilities = gt_object_visibilities.int() # 初始化顶点可见性标签
            # gt_object_motions_valid是运动有效性标签，=1表示有效运动，=0表示无效运动
            # 用途：在损失计算中忽略被挡住的顶点(如被其他物体挡住的点)
            self.gt_object_motions_valid = gt_object_motions_valid.int()
        # 储存物体表面点的数量(可能与总顶点数量不同)
        # 可能某些损失只需要物体表面的点
        self.num_surface_points = num_surface_points
        # 记录原始点的数量num_original_points
        # 如果没有指定的num_original_points，那么对象的num_original_points就是对象的物体点的数量
        self.num_original_points = num_original_points
        if num_original_points is None:
            self.num_original_points = self.num_object_points

        # # Do some initialization to initialize the warp cuda graph

        # 初始化弹簧顶点对
        self.wp_springs = wp.from_torch(
            init_springs, dtype=wp.vec2i, requires_grad=False
        )

        # # start CSR
        # # ---- build CSR for springs (one-time) ----
        # row_ptr, col_idx, edge_id, sign = build_spring_csr_from_springs(
        #     init_springs, num_object_points=self.num_object_points
        # )

        # # convert to torch on the same device, then to warp
        # row_ptr_t = torch.from_numpy(row_ptr).to(self.device, non_blocking=True)
        # col_idx_t = torch.from_numpy(col_idx).to(self.device, non_blocking=True)
        # edge_id_t = torch.from_numpy(edge_id).to(self.device, non_blocking=True)
        # sign_t = torch.from_numpy(sign).to(self.device, non_blocking=True)

        # self.wp_spring_row_ptr = wp.from_torch(row_ptr_t, dtype=wp.int32, requires_grad=False)
        # self.wp_spring_col_idx = wp.from_torch(col_idx_t, dtype=wp.int32, requires_grad=False)
        # self.wp_spring_edge_id = wp.from_torch(edge_id_t, dtype=wp.int32, requires_grad=False)
        # self.wp_spring_sign = wp.from_torch(sign_t, dtype=wp.float32, requires_grad=False)
        # # ---- end CSR ----

        # 你已有 springs（torch 或 np），这里假设你能拿到 numpy 版本 springs_np
        row_ptr_t, edge_id_t, sign_t = build_csr_edge_sign_torch(init_springs, self.num_object_points)

        self.wp_row_ptr = wp.from_numpy(row_ptr_t, dtype=wp.int32, requires_grad=False)
        self.wp_edge_id = wp.from_numpy(edge_id_t, dtype=wp.int32, requires_grad=False)
        self.wp_sign    = wp.from_numpy(sign_t,    dtype=wp.float32, requires_grad=False)

        # edge_force buffer：每条 spring 一个力（作用在 idx1 上的力）
        self.wp_edge_force = wp.zeros((self.n_springs,), dtype=wp.vec3, requires_grad=True)



        # 初始化弹簧原长数组
        self.wp_rest_lengths = wp.from_torch(
            init_rest_lengths, dtype=wp.float32, requires_grad=False
        )


        rest_t = wp.to_torch(self.wp_rest_lengths)          # 或你已有的 rest torch tensor
        inv_rest_t = (1.0 / rest_t).contiguous()
        self.wp_inv_rest = wp.from_torch(inv_rest_t, dtype=wp.float32, requires_grad=False)


        self.wp_spring_k = wp.zeros((self.n_springs,), dtype=wp.float32, requires_grad=True)




        # 初始化质量数组
        # 仅在数组中截取物体点，排除控制点
        self.wp_masses = wp.from_torch(
            init_masses[:num_object_points], dtype=wp.float32, requires_grad=False
        ) 


        inv_masses_t = (1.0 / init_masses[:num_object_points]).to(torch.float32).contiguous()

        self.wp_inv_masses = wp.from_torch(inv_masses_t, dtype=wp.float32, requires_grad=False)

        
        
        if cfg.data_type == "real": # 如果数据类型是真实值
            # pre_acc储存上一帧的加速度(速度差分)
            # acc_count表示是速度差分是不是有效，是一个数组，但是只有第一个值
            self.prev_acc = wp.zeros_like(self.wp_init_vertices, requires_grad=False)
            self.acc_count = wp.zeros(1, dtype=wp.int32, requires_grad=False)

        # 有问题
        # 初始化当前物体点
        # 把gt_object_points的第二个元素复制给wp_current_object_points 
        self.wp_current_object_points = wp.from_torch(
            self.gt_object_points[1].clone(), dtype=wp.vec3, requires_grad=False
        )
        if cfg.data_type == "real":
            self.wp_current_object_visibilities = wp.from_torch(
                self.gt_object_visibilities[1].clone(),
                dtype=wp.int32,
                requires_grad=False,
            )
            self.wp_current_object_motions_valid = wp.from_torch(
                self.gt_object_motions_valid[0].clone(),
                dtype=wp.int32,
                requires_grad=False,
            )
            self.num_valid_visibilities = int(self.gt_object_visibilities[1].sum())
            self.num_valid_motions = int(self.gt_object_motions_valid[0].sum())
            
            # wp起初控制点为self.control_points第一个元素复制过来
            self.wp_original_control_point = wp.from_torch(
                self.controller_points[0].clone(), dtype=wp.vec3, requires_grad=False
            )
            # wp目标控制点为self.control_points第二个元素复制过来
            self.wp_target_control_point = wp.from_torch(
                self.controller_points[1].clone(), dtype=wp.vec3, requires_grad=False
            )
            # 初始化chamfer_loss，track_loss，acc_loss
            self.chamfer_loss = wp.zeros(1, dtype=wp.float32, requires_grad=True)
            self.track_loss = wp.zeros(1, dtype=wp.float32, requires_grad=True)
            self.acc_loss = wp.zeros(1, dtype=wp.float32, requires_grad=True)
        # 初始化loss
        self.loss = wp.zeros(1, dtype=wp.float32, requires_grad=True)

        
        # Initialize the warp parameters
        # 初始化warp参数
        # 初始化所有时间步的状态数组states

        self.wp_states = []
        for i in range(self.num_substeps + 1): # 对于每一个时间步来说
            state = State(self.wp_init_velocities, self.num_control_points) # state是State类的一个对象
            self.wp_states.append(state) # 把state放到states里面去
        if cfg.data_type == "real": # 如果数据类型是真实的
            # 距离矩阵distance_matrix，形状为num_original_points(在为给定初始值的情况下就是num_object_points)*num_surface_points
            self.distance_matrix = wp.zeros(
                (self.num_original_points, self.num_surface_points), requires_grad=False
            )
            # 对每个真实点的最接近的预测点的索引，大小是真实点的数量，其实也就是num_original_points
            self.neigh_indices = wp.zeros(
                (self.num_original_points), dtype=wp.int32, requires_grad=False
            )

        # Parameter to be optimized
        # spring_Y转为tensor向量，再取log，再乘以一个大小为弹簧数量的单位tensor
        self.wp_spring_Y = wp.from_torch(
            torch.log(torch.tensor(spring_Y, dtype=torch.float32, device=self.device))
            * torch.ones(self.n_springs, dtype=torch.float32, device=self.device),
            requires_grad=True,
        )
        # 初始化warp地面碰撞弹性系数
        self.wp_collide_elas = wp.from_torch(
            torch.tensor([collide_elas], dtype=torch.float32, device=self.device),
            requires_grad=cfg.collision_learn,
        )
        # 初始化warp地面碰撞摩擦系数
        self.wp_collide_fric = wp.from_torch(
            torch.tensor([collide_fric], dtype=torch.float32, device=self.device),
            requires_grad=cfg.collision_learn,
        )
        # 初始化warp物体碰撞弹性系数
        self.wp_collide_object_elas = wp.from_torch(
            torch.tensor(
                [collide_object_elas], dtype=torch.float32, device=self.device
            ),
            requires_grad=cfg.collision_learn,
        )
        # 初始化warp物体碰撞摩擦系数
        self.wp_collide_object_fric = wp.from_torch(
            torch.tensor(
                [collide_object_fric], dtype=torch.float32, device=self.device
            ),
            requires_grad=cfg.collision_learn,
        )

        # Create the CUDA graph to acclerate
        # 启用CUDA图来加速
        if cfg.use_graph: # 使用CUDA图来加速
            if cfg.data_type == "real": # 如果数据类型是真实的
                if not disable_backward: # 
                    with wp.ScopedCapture() as capture:
                        self.tape = wp.Tape()
                        with self.tape:
                            self.step() # 走一个step
                            self.calculate_loss() # 计算一个损失
                        self.tape.backward(self.loss)
                else:
                    with wp.ScopedCapture() as capture:
                        self.step()
                        self.calculate_loss()
                self.graph = capture.graph
            elif cfg.data_type == "synthetic": # 如果数据类型是合成
                if not disable_backward:
                    # For synthetic data, we compute simple loss
                    # 合成数据，只计算简单loss
                    with wp.ScopedCapture() as capture:
                        self.tape = wp.Tape()
                        with self.tape:
                            self.step()
                            self.calculate_simple_loss()
                        self.tape.backward(self.loss)
                else:
                    with wp.ScopedCapture() as capture:
                        self.step()
                        self.calculate_simple_loss()
                self.graph = capture.graph
            else:
                raise NotImplementedError

            with wp.ScopedCapture() as forward_capture:
                self.step()
            self.forward_graph = forward_capture.graph
        else: # 不启用CUDA图计算，直接使用Warp的自动微分功能，每次调用时动态计算
            self.tape = wp.Tape()
    

    # 设置控制点和目标点的状态
    def set_controller_target(self, frame_idx, pure_inference=False):
        if self.controller_points is not None: # 如果控制点非空
            # Set the controller points
            # 设置控制点的状态
            # frame_idx是当前帧的索引
            
            # 把上一帧的self.controller_points复制到wp_original_control_point去
            wp.launch(
                copy_vec3,
                dim=self.num_control_points,
                inputs=[self.controller_points[frame_idx - 1]],
                outputs=[self.wp_original_control_point],
            )
            
            # 把当前帧的self.controller_points复制到wp_taget_control_point去

            wp.launch(
                copy_vec3,
                dim=self.num_control_points,
                inputs=[self.controller_points[frame_idx]],
                outputs=[self.wp_target_control_point],
            )

        # 如果不是纯推理
        if not pure_inference:
            # Set the target points
            # 设置目标点
            # 把当前帧的真实物体点复制给wp_current_object_points
            wp.launch(
                copy_vec3,
                dim=self.num_original_points,
                inputs=[self.gt_object_points[frame_idx]],
                outputs=[self.wp_current_object_points],
            )
            # 如果数据类型是真实
            if cfg.data_type == "real":
                # 把当前帧的self.gt_object_visibilities[frame_idx]复制给self.wp_current_object_visibilities
                wp.launch(
                    copy_int,
                    dim=self.num_original_points,
                    inputs=[self.gt_object_visibilities[frame_idx]],
                    outputs=[self.wp_current_object_visibilities],
                )
                # 把当前帧的self.gt_object_visibilities[frame_idx]复制给self.wp_current_object_visibilities
                wp.launch(
                    copy_int,
                    dim=self.num_original_points,
                    inputs=[self.gt_object_motions_valid[frame_idx - 1]],
                    outputs=[self.wp_current_object_motions_valid],
                )
                # 计算当前帧的有效点的数量
                self.num_valid_visibilities = int(
                    self.gt_object_visibilities[frame_idx].sum()
                )
                # 计算上一帧有效运动值
                self.num_valid_motions = int(
                    self.gt_object_motions_valid[frame_idx - 1].sum()
                )
    # 设置交互状态控制点
    def set_controller_interactive(
        self, last_controller_interactive, controller_interactive
    ):
        # Set the controller points
        # 把last_controller_interactive复制到self.wp_original_control_point
        wp.launch(
            copy_vec3,
            dim=self.num_control_points,
            inputs=[last_controller_interactive],
            outputs=[self.wp_original_control_point],
        )
        # 把controller_interactive复制到self.wp_target_control_point
        wp.launch(
            copy_vec3,
            dim=self.num_control_points,
            inputs=[controller_interactive],
            outputs=[self.wp_target_control_point],
        )
    
    # 设置warp的初始化状态
    def set_init_state(self, wp_x, wp_v, pure_inference=False):
        # Detach and clone and set requires_grad=True
        assert (
            self.num_object_points == wp_x.shape[0]
            and self.num_object_points == self.wp_states[0].wp_x.shape[0]
        )

        if not pure_inference: # 不是纯推理的情况
            # 设置warp_states零时刻状态所有点的位置self.wp_states[0].wp_x等于wp_x，禁用梯度计算
            wp.launch(
                copy_vec3,
                dim=self.num_object_points,
                inputs=[wp.clone(wp_x, requires_grad=False)],
                outputs=[self.wp_states[0].wp_x],
            )
            # 设置warp_states零时刻状态所有点的速度self.wp_states[0].wp_v等于wp_v，禁用梯度计算
            wp.launch(
                copy_vec3,
                dim=self.num_object_points,
                inputs=[wp.clone(wp_v, requires_grad=False)],
                outputs=[self.wp_states[0].wp_v],
            )
        else: # 是纯推理的情况
            # # 设置warp_states零时刻状态所有点的位置self.wp_states[0].wp_x等于wp_x，可以使用梯度计算
            wp.launch(
                copy_vec3,
                dim=self.num_object_points,
                inputs=[wp_x],
                outputs=[self.wp_states[0].wp_x],
            )
            # 设置warp_states零时刻状态所有点的速度self.wp_states[0].wp_v等于wp_v，可以使用梯度计算
            wp.launch(
                copy_vec3,
                dim=self.num_object_points,
                inputs=[wp_v],
                outputs=[self.wp_states[0].wp_v],
            )

    def set_acc_count(self, acc_count):
        if acc_count:
            input = 1
        else:
            input = 0
        wp.launch(
            set_int,
            dim=1,
            inputs=[input],
            outputs=[self.acc_count],
        )

    def update_acc(self):
        # 更新速度梯度
        # 速度梯度每一个大步更新一次
        # 但是states是每一个substep都有
        # 用wp.states第一个状态和最后一个状态的速度，来计算一大步的加速度
        # 输出的加速度储存在过去的加速度self.prev_acc中
        wp.launch(
            update_acc,
            dim=self.num_object_points,
            inputs=[
                wp.clone(self.wp_states[0].wp_v, requires_grad=False),
                wp.clone(self.wp_states[-1].wp_v, requires_grad=False),
            ],
            outputs=[self.prev_acc],
        )

    # 更新碰撞图
    def update_collision_graph(self):
        assert self.object_collision_flag
        self.collision_grid.build(self.wp_states[0].wp_x, self.collision_dist * 5.0)
        self.wp_collision_number.zero_()
        # 输出碰撞索引和碰撞数量
        wp.launch(
            update_potential_collision,
            dim=self.num_object_points,
            inputs=[
                self.wp_states[0].wp_x,
                self.wp_masks,
                self.collision_dist,
                self.collision_grid.id,
            ],
            outputs=[self.wp_collision_indices, self.wp_collision_number],
        )
    
    # 每一步dt的函数
    def step(self):

        # wp.synchronize()  
        # start_step_time = time.perf_counter() 

        
        # print(self.wp_spring_Y.shape)
        # # print(f"step {self.wp_spring_Y.shape}")
        # print(self.num_substeps)  # 667
        # print(self.n_springs)        # 38874
        # print(self.n_vertices)        # 7551
        # print(self.num_control_points)        # 30
        # print(self.num_object_points)         # 7521
        # print("正在执行一小步骤")


        # print("")

        #  (38874,)
        # 667
        # 38874
        # 7551
        # 30
        # 7521

        wp.launch(
            kernel=precompute_spring_k,
            dim=self.n_springs,
            inputs=[self.wp_spring_Y, self.spring_Y_min, self.spring_Y_max],
            outputs=[self.wp_spring_k],
        )



        for i in range(self.num_substeps):
            # 清空力矩阵
            self.wp_states[i].clear_forces()

            if not self.controller_points is None: # 如果控制点非空
                # Set the control point
                # 设置控制点
                # 输出self.wp_states[i].wp_control_x
                # wp.synchronize()  
                # start_control_points_time = time.perf_counter() 
                
                wp.launch(
                    set_control_points,
                    dim=self.num_control_points,
                    inputs=[
                        self.num_substeps,
                        self.wp_original_control_point,
                        self.wp_target_control_point,
                        i,
                    ],
                    outputs=[self.wp_states[i].wp_control_x],
                )
                # wp.synchronize()  
                # end_control_points_time = time.perf_counter()
                # set_control_points_time = (end_control_points_time - start_control_points_time) * 1000  # 转换为毫秒


                # file_path = "/home/lemon/Documents/code/PhysTwin/test_time/double_lift_cloth_3/set_control_points_fix_eval_spring_crs.txt"
                # os.makedirs(os.path.dirname(file_path), exist_ok=True)  # 自动创建父目录

                # # # 写入文件（逐行）
                # with open(file_path, "a") as f:
                #     f.write(f"set_control_points_time: {set_control_points_time:.3f} ms\n")
                    # print(f"数据已写入{file_path}")

                # # print(f"set_control_points time: {set_control_points_time:.3f} ms")


            # Calculate the spring forces
            # 计算第i步的弹簧的弹力和阻力，并且放到第i个子步的矩阵中self.wp_states[i].wp_vertice_forces
            
            # wp.synchronize()  
            # start_eval_springs_time = time.perf_counter() 
            # wp.launch(
            #     kernel=eval_springs,
            #     dim=self.n_springs,
            #     inputs=[
            #         self.wp_states[i].wp_x,
            #         self.wp_states[i].wp_v,
            #         self.wp_states[i].wp_control_x,
            #         self.wp_states[i].wp_control_v,
            #         self.num_object_points,
            #         self.wp_springs,
            #         self.wp_rest_lengths,
            #         self.wp_spring_Y,
            #         self.dashpot_damping,
            #         self.spring_Y_min,
            #         self.spring_Y_max,
            #     ],
            #     outputs=[self.wp_states[i].wp_vertice_forces],
            # )



            # # Calculate the spring forces (CSR, no atomics)
            # wp.launch(
            #     kernel=eval_springs_csr,
            #     dim=self.num_object_points,
            #     inputs=[
            #         self.wp_states[i].wp_x,
            #         self.wp_states[i].wp_v,
            #         self.wp_states[i].wp_control_x,
            #         self.wp_states[i].wp_control_v,
            #         self.num_object_points,

            #         self.wp_spring_row_ptr,
            #         self.wp_spring_col_idx,
            #         self.wp_spring_edge_id,
            #         self.wp_spring_sign,

            #         self.wp_rest_lengths,
            #         self.wp_spring_Y,
            #         self.dashpot_damping,
            #         self.spring_Y_min,
            #         self.spring_Y_max,
            #     ],
            #     outputs=[self.wp_states[i].wp_vertice_forces],
            # )

            wp.launch(
                kernel=eval_springs_fast,
                dim=self.n_springs,
                inputs=[
                    self.wp_states[i].wp_x,
                    self.wp_states[i].wp_v,
                    self.wp_states[i].wp_control_x,
                    self.wp_states[i].wp_control_v,
                    self.num_object_points,
                    self.wp_springs,
                    self.wp_inv_rest,
                    self.wp_spring_k,
                    self.dashpot_damping,
                ],
                outputs=[self.wp_states[i].wp_vertice_forces],
            )


            # # print(self.wp_spring_Y.shape)

            # wp.synchronize()  
            # end_eval_springs_time = time.perf_counter()
            # eval_springs_time = (end_eval_springs_time - start_eval_springs_time) * 1000  # 转换为毫秒
            # file_path = "/home/lemon/Documents/code/PhysTwin/test_time/double_lift_cloth_3/eval_springs_crs__fix_eval_spring_crs.txt"
            # # os.makedirs(os.path.dirname(file_path), exist_ok=True)  # 自动创建父目录

            # # 写入文件（逐行）
            # with open(file_path, "a") as f:
            #     f.write(f"eval_springs_time: {eval_springs_time:.3f} ms\n")
            #     # print(f"数据已写入{file_path}")



            # wp.synchronize()  
            # end_eval_springs_time = time.perf_counter()
            # eval_springs_time = (end_eval_springs_time - start_eval_springs_time) * 1000  # 转换为毫秒
            # file_path = "/home/lemon/Documents/code/PhysTwin/test_time/double_lift_cloth_3/eval_springs.txt"
            # # os.makedirs(os.path.dirname(file_path), exist_ok=True)  # 自动创建父目录

            # # 写入文件（逐行）
            # with open(file_path, "a") as f:
            #     f.write(f"eval_springs_time: {eval_springs_time:.3f} ms\n")
            #     print(f"数据已写入{file_path}")


            

            # 如果自我碰撞标志为真
            # 则输出速度为物体碰撞以前的速度
            if self.object_collision_flag:
                output_v = self.wp_states[i].wp_v_before_collision
            else:
                # 否则输出速度为物体碰撞以后的速度
                output_v = self.wp_states[i].wp_v_before_ground


            # Update the output_v using the vertive_forces
            # # 用力矩阵更新输出速度output_v
            # wp.synchronize()  
            # start_update_vel_from_force_time = time.perf_counter() 
            wp.launch(
                kernel=update_vel_from_force,
                dim=self.num_object_points,
                inputs=[
                    self.wp_states[i].wp_v,
                    self.wp_states[i].wp_vertice_forces,
                    self.wp_masses,
                    self.dt,
                    self.drag_damping,
                    self.reverse_factor,
                ],
                outputs=[output_v],
            )
            # wp.synchronize()  
            # end_update_vel_from_force_time = time.perf_counter()
            # update_vel_from_force_time = (end_update_vel_from_force_time - start_update_vel_from_force_time) * 1000  # 转换为毫秒
            # file_path = "/home/lemon/Documents/code/PhysTwin/test_time/double_lift_cloth_3/update_vel_from_force_fix_eval_spring_crs.txt"
            # os.makedirs(os.path.dirname(file_path), exist_ok=True)  # 自动创建父目录

            # # 写入文件（逐行）
            # with open(file_path, "a") as f:
            #     f.write(f"update_vel_from_force_time: {update_vel_from_force_time:.3f} ms\n")
            #     # print(f"数据已写入{file_path}")




            if self.object_collision_flag: # 如果物体碰撞标志是真
                # Update the wp_v_before_ground based on the collision handling
                # 假设物体点间的碰撞
                # 所以物体碰撞后的输出值，就是物体和地面碰撞以前的速度值
                # wp.synchronize()  
                # start_object_collision_time = time.perf_counter() 

                wp.launch(
                    kernel=object_collision,
                    dim=self.num_object_points,
                    inputs=[
                        self.wp_states[i].wp_x,
                        self.wp_states[i].wp_v_before_collision,
                        self.wp_masses,
                        self.wp_masks,
                        self.wp_collide_object_elas,
                        self.wp_collide_object_fric,
                        self.collision_dist,
                        self.wp_collision_indices,
                        self.wp_collision_number,
                    ],
                    outputs=[self.wp_states[i].wp_v_before_ground],
                )
                # print("object_collision")
                # test会调用object_collision


                # wp.synchronize()  
                # end_object_collision_time = time.perf_counter()
                # object_collision_time = (end_object_collision_time - start_object_collision_time) * 1000  # 转换为毫秒
                # file_path = "/home/lemon/Documents/code/PhysTwin//test_time/double_lift_cloth_3/object_collision_fix_eval_spring_crs.txt"
                # os.makedirs(os.path.dirname(file_path), exist_ok=True)  # 自动创建父目录

                # # 写入文件（逐行）
                # with open(file_path, "a") as f:
                #     f.write(f"object_collision_time: {object_collision_time:.3f} ms\n")
                #     # print(f"数据已写入{file_path}")

            # Update the x and v
            # 考虑和地面碰撞以后，再次更新x和v
            # 输入是和地面碰撞前的速度self.wp_states[i].wp_v_before_ground
            # 输出是下一个子步的位置和速度
            # wp.synchronize()  
            # start_integrate_ground_collision_time = time.perf_counter() 

            # wp.launch(
            #     kernel=integrate_ground_collision_new,
            #     dim=self.num_object_points,
            #     inputs=[
            #         self.wp_states[i].wp_x,
            #         self.wp_states[i].wp_v_before_ground,
            #         self.wp_collide_elas,
            #         self.wp_collide_fric,
            #         self.dt,
            #         self.reverse_factor,
            #     ],
            #     outputs=[self.wp_states[i + 1].wp_x, self.wp_states[i + 1].wp_v],
            # )
            
            wp.launch(
                kernel=integrate_ground_collision,
                dim=self.num_object_points,
                inputs=[
                    self.wp_states[i].wp_x,
                    self.wp_states[i].wp_v_before_ground,
                    self.wp_collide_elas,
                    self.wp_collide_fric,
                    self.dt,
                    self.reverse_factor,
                ],
                outputs=[self.wp_states[i + 1].wp_x, self.wp_states[i + 1].wp_v],
            )




        #     wp.synchronize()  
        #     end_integrate_ground_collision_time = time.perf_counter()
        #     integrate_ground_collision_time = (end_integrate_ground_collision_time - start_integrate_ground_collision_time) * 1000  # 转换为毫秒
        #     file_path = "/home/lemon/Documents/code/PhysTwin/test_time/double_lift_cloth_3/integrate_ground_collision.txt"
        #     # os.makedirs(os.path.dirname(file_path), exist_ok=True)  # 自动创建父目录

        #     # 写入文件（逐行）
        #     with open(file_path, "a") as f:
        #         f.write(f"double_lift_cloth_3_integrate_ground_collision_time: {integrate_ground_collision_time:.3f} ms\n")
        #         # print(f"数据已写入{file_path}")


        # wp.synchronize()  
        # end_step_time = time.perf_counter()
        # step_time = (end_step_time - start_step_time) * 1000  # 转换为毫秒
        # file_path = "/home/lemon/Documents/code/PhysTwin/test_time/double_lift_cloth_3/step_new.txt"
        # os.makedirs(os.path.dirname(file_path), exist_ok=True)  # 自动创建父目录

        # # 写入文件（逐行）
        # with open(file_path, "a") as f:
        #     f.write(f"step_time: {step_time:.3f} ms\n")
        #     # print(f"数据已写入{file_path}")


    def step_infre(self):
        # spring_k 每 step 一次（可选：如果你还没做，就在这里 wp.launch(precompute_spring_k, ...)）
        
        # wp.launch(precompute_spring_k, dim=self.n_springs, inputs=[...], outputs=[self.wp_spring_k])

        # wp.synchronize()  
        # start_step_time = time.perf_counter() 
        # print(self.wp_collision_number)
        wp.launch(
                kernel=precompute_spring_k,
                dim=self.n_springs,
                inputs=[self.wp_spring_Y, self.spring_Y_min, self.spring_Y_max],
                outputs=[self.wp_spring_k],
            )
 



        if self.object_collision_flag: # 如果物体碰撞
            dist2    = float(self.collision_dist * self.collision_dist)



        for i in range(self.num_substeps):
            # A) edge forces (no atomics) —— 每条边算一次 edge_force[e]（作用在 springs[e][0] 上）
            wp.launch(
                kernel=compute_edge_forces,
                dim=self.n_springs,
                inputs=[
                    self.wp_states[i].wp_x,
                    self.wp_states[i].wp_v,
                    self.num_object_points,
                    self.wp_springs,
                    self.wp_inv_rest,
                    self.wp_spring_k,
                    self.dashpot_damping,
                    self.num_substeps,
                    i,
                    self.wp_original_control_point,
                    self.wp_target_control_point,
                ],
                outputs=[self.wp_edge_force],
            )

            if not self.object_collision_flag:
                # B) accumulate+integrate (fused) —— 2-kernel 路径
                # print("没有物体碰撞")
                wp.launch(
                    kernel=csr_accum_and_integrate_ground,
                    dim=self.num_object_points,
                    inputs=[
                        self.wp_states[i].wp_x,
                        self.wp_states[i].wp_v,
                        self.wp_masses,
                        self.wp_row_ptr,
                        self.wp_edge_id,
                        self.wp_sign,
                        self.wp_edge_force,
                        self.dt,
                        self.drag_factor,
                        self.reverse_factor,
                        self.wp_collide_elas,
                        self.wp_collide_fric,
                    ],
                    outputs=[self.wp_states[i + 1].wp_x, self.wp_states[i + 1].wp_v],
                )

            else:
                # -------- object collision 路径：拆成 3 个阶段（总共 4 kernels/substep） --------
                # print("物体碰撞")
                # B1) CSR 汇总 + 更新速度（不做 ground integrate）
                # 输出到 v_before_collision，供 object_collision 使用
                wp.launch(
                    kernel=csr_accum_update_vel,   # 你需要提供这个 kernel：accumulate + update_vel（不含 ground）
                    dim=self.num_object_points,
                    inputs=[
                        self.wp_states[i].wp_v,
                        self.wp_edge_force,
                        self.wp_row_ptr,
                        self.wp_edge_id,
                        self.wp_sign,
                        self.wp_masses,
                        self.dt,
                        self.drag_factor,
                        self.reverse_factor,
                    ],
                    outputs=[self.wp_states[i].wp_v_before_collision],
                )

                # B2) object collision：v_before_collision -> v_before_ground
                # wp.launch(
                #     kernel=object_collision,
                #     dim=self.num_object_points,
                #     inputs=[
                #         self.wp_states[i].wp_x,
                #         self.wp_states[i].wp_v_before_collision,
                #         self.wp_masses,
                #         self.wp_masks,
                #         self.wp_collide_object_elas,
                #         self.wp_collide_object_fric,
                #         self.collision_dist,
                #         self.wp_collision_indices,
                #         self.wp_collision_number,
                #     ],
                #     outputs=[self.wp_states[i].wp_v_before_ground],
                # )

                # # B3) ground collision + integrate：x[i], v_before_ground -> x[i+1], v[i+1]
                # wp.launch(
                #     kernel=integrate_ground_collision,
                #     dim=self.num_object_points,
                #     inputs=[
                #         self.wp_states[i].wp_x,
                #         self.wp_states[i].wp_v_before_ground,
                #         self.wp_collide_elas,
                #         self.wp_collide_fric,
                #         self.dt,
                #         self.reverse_factor,
                #     ],
                #     outputs=[self.wp_states[i + 1].wp_x, self.wp_states[i + 1].wp_v],
                # )



                wp.launch(
                    kernel=object_collision_and_integrate_ground,
                    dim=self.num_object_points,
                    inputs=[
                        self.wp_states[i].wp_x,
                        self.wp_states[i].wp_v_before_collision,
                        self.wp_inv_masses,
                        self.wp_masks,
                        self.wp_collide_object_elas,
                        self.wp_collide_object_fric,
                        dist2,
                        self.wp_collision_indices,
                        self.wp_collision_number,
                        self.dt,
                        self.reverse_factor,
                        self.wp_collide_elas,
                        self.wp_collide_fric,
                    ],
                    outputs=[self.wp_states[i + 1].wp_x, self.wp_states[i + 1].wp_v],
                )


                # # 使用融合后的单一内核
                # wp.launch(
                #     kernel=combined_integrate_collisions,
                #     dim=self.num_object_points,
                #     inputs=[
                #         self.wp_states[i].wp_x,                # x_in
                #         self.wp_states[i].wp_v,                # v_in
                #         self.wp_edge_force,                    # edge_force
                #         self.wp_row_ptr,                       # row_ptr
                #         self.wp_edge_id,                       # edge_id
                #         self.wp_sign,                          # sign
                #         self.wp_masses,                        # masses
                #         self.wp_masks,                         # masks
                #         self.wp_collide_object_elas,           # collide_object_elas
                #         self.wp_collide_object_fric,          # collide_object_fric
                #         self.wp_collide_elas,                  # collide_elas
                #         self.wp_collide_fric,                  # collide_fric
                #         self.collision_dist,                   # collision_dist
                #         self.wp_collision_indices,            # collision_indices
                #         self.wp_collision_number,             # collision_number
                #         self.dt,                               # dt
                #         self.drag_factor,                      # drag_factor
                #         self.reverse_factor,                   # reverse_factor
                #     ],
                #     outputs=[
                #         self.wp_states[i + 1].wp_x,           # x_out
                #         self.wp_states[i + 1].wp_v,           # v_out
                #     ],
                # )



        # wp.synchronize()  
        # end_step_time = time.perf_counter()

        # print(end_step_time-start_step_time)
        # step_time = (end_step_time - start_step_time) * 1000  # 转换为毫秒
        # file_path = "/home/lemon/Documents/code/PhysTwin/test_time/double_lift_cloth_3/step_new_integrate_long.txt"
        # os.makedirs(os.path.dirname(file_path), exist_ok=True)  # 自动创建父目录

        # # 写入文件（逐行）
        # with open(file_path, "a") as f:
        #     f.write(f"step_time: {step_time:.3f} ms\n")
        #     # print(f"数据已写入{file_path}")


    # 计算损失
    def calculate_loss(self):
        # Compute the chamfer loss
        # Precompute the distances matrix for the chamfer loss

        # 预计算距离矩阵
        # 使用的是一大步结束以后的位置self.wp_states[-1].wp_x,
        wp.launch(
            compute_distances,
            dim=(self.num_original_points, self.num_surface_points),
            inputs=[
                self.wp_states[-1].wp_x,
                self.wp_current_object_points,
                self.wp_current_object_visibilities,
            ],
            outputs=[self.distance_matrix],
        )

        # 计算邻近点索引
        wp.launch(
            compute_neigh_indices,
            dim=self.num_original_points,
            inputs=[self.distance_matrix],
            outputs=[self.neigh_indices],
        )
        
        # 计算chamfer_loss
        wp.launch(
            compute_chamfer_loss,
            dim=self.num_original_points,
            inputs=[
                self.wp_states[-1].wp_x,
                self.wp_current_object_points,
                self.wp_current_object_visibilities,
                self.num_valid_visibilities,
                self.neigh_indices,
                cfg.chamfer_weight,
            ],
            outputs=[self.chamfer_loss],
        )

        # Compute the tracking loss
        # 计算跟踪距离
        wp.launch(
            compute_track_loss,
            dim=self.num_original_points,
            inputs=[
                self.wp_states[-1].wp_x,
                self.wp_current_object_points,
                self.wp_current_object_motions_valid,
                self.num_valid_motions,
                cfg.track_weight,
            ],
            outputs=[self.track_loss],
        )

        # 计算加速度损失
        wp.launch(
            compute_acc_loss,
            dim=self.num_object_points,
            inputs=[
                self.wp_states[0].wp_v,
                self.wp_states[-1].wp_v,
                self.prev_acc,
                self.num_object_points,
                self.acc_count,
                cfg.acc_weight,
            ],
            outputs=[self.acc_loss],
        )
        
        # 计算总loss
        wp.launch(
            compute_final_loss,
            dim=1,
            inputs=[self.chamfer_loss, self.track_loss, self.acc_loss],
            outputs=[self.loss],
        )
    # 计算simple_loss
    def calculate_simple_loss(self):
        wp.launch(
            compute_simple_loss,
            dim=self.num_object_points,
            inputs=[
                self.wp_states[-1].wp_x,
                self.wp_current_object_points,
                self.num_object_points,
            ],
            outputs=[self.loss],
        )

    #  清除loss相关数据
    def clear_loss(self):
        if cfg.data_type == "real":
            self.distance_matrix.zero_()
            self.neigh_indices.zero_()
            self.chamfer_loss.zero_()
            self.track_loss.zero_()
            self.acc_loss.zero_()
        self.loss.zero_()

    # Functions used to load the parmeters
    # 复制参数

    #  复制spring_Y给self.wp_spring_Y
    def set_spring_Y(self, spring_Y):
        # assert spring_Y.shape[0] == self.n_springs
        wp.launch(
            copy_float,
            dim=self.n_springs,
            inputs=[spring_Y],
            outputs=[self.wp_spring_Y],
        )

    # 设置地面碰撞参数
    def set_collide(self, collide_elas, collide_fric):
        #  复制collide_elas给self.wp_collide_elas
        wp.launch(
            copy_float,
            dim=1,
            inputs=[collide_elas],
            outputs=[self.wp_collide_elas],
        )
        #  复制collide_fric给self.wp_collide_fric
        wp.launch(
            copy_float,
            dim=1,
            inputs=[collide_fric],
            outputs=[self.wp_collide_fric],
        )
    # 设置物体碰撞参数
    def set_collide_object(self, collide_object_elas, collide_object_fric):
        #  复制collide_object_elas给self.wp_collide_object_elas
        wp.launch(
            copy_float,
            dim=1,
            inputs=[collide_object_elas],
            outputs=[self.wp_collide_object_elas],
        )
        #  复制collide_object_fric给self.wp_collide_object_fric
        wp.launch(
            copy_float,
            dim=1,
            inputs=[collide_object_fric],
            outputs=[self.wp_collide_object_fric],
        )





def build_csr_edge_sign_torch(springs: torch.Tensor, num_object_points: int):
    """
    springs: torch.Tensor [E,2]，dtype int32/int64，device CPU or CUDA 均可
    return:
      row_ptr: [N+1] int32
      edge_id_sorted: [nnz] int32
      sign_sorted: [nnz] float32 (+1 for springs[e][0], -1 for springs[e][1])
    """
    assert springs.dim() == 2 and springs.size(1) == 2
    device = springs.device
    E = springs.size(0)
    N = num_object_points

    springs_i32 = springs.to(torch.int32)  # 确保 int32
    a = springs_i32[:, 0]
    b = springs_i32[:, 1]

    e_ids = torch.arange(E, device=device, dtype=torch.int32)

    mask_a = a < N
    mask_b = b < N

    # 每个 object 端点贡献一个条目
    v_idx = torch.cat([a[mask_a], b[mask_b]], dim=0)                    # [nnz]
    edge_id = torch.cat([e_ids[mask_a], e_ids[mask_b]], dim=0)          # [nnz]
    sign = torch.cat([
        torch.ones(mask_a.sum(), device=device, dtype=torch.float32),
        -torch.ones(mask_b.sum(), device=device, dtype=torch.float32),
    ], dim=0)                                                           # [nnz]

    # 按 vertex 分组：排序后同一个 vertex 的条目连续
    perm = torch.argsort(v_idx)
    v_sorted = v_idx[perm]
    edge_id_sorted = edge_id[perm].contiguous()
    sign_sorted = sign[perm].contiguous()

    # row_ptr：deg 的前缀和
    deg = torch.bincount(v_sorted, minlength=N).to(torch.int32)         # [N]
    row_ptr = torch.empty((N + 1,), device=device, dtype=torch.int32)
    row_ptr[0] = 0
    row_ptr[1:] = torch.cumsum(deg, dim=0)                              # [N]

    return row_ptr.contiguous(), edge_id_sorted, sign_sorted
