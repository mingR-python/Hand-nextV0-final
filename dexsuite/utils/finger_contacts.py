"""Native per-finger external contact forces; values are not sensor-calibrated."""
# 中文释义：读取每根手指的原生外部接触力；数值未经传感器标定。
import numpy as np  # 数值计算库

DIGITS=('thumb','index','middle','ring','pinky')  # 五根手指的名称顺序（拇指、食指、中指、无名指、小指）

def _numpy(x):
    # 将 torch 张量（含梯度）或普通数组统一转成 numpy 数组
    return np.asarray(x.detach().cpu().numpy() if hasattr(x,'detach') else x)  # 张量先分离梯度并搬到 CPU，否则直接转数组

class FingerContactReader:  # 手指接触力读取器
    def __init__(self, hand):
        self.hand=hand  # 保存手部实体引用
        self.hand_ids={int(link.idx) for link in hand.links}  # 收集手自身所有连杆的索引集合
        self.digit_by_link={int(link.idx):i for link in hand.links for i,d in enumerate(DIGITS) if f'right_{d}_' in link.name}  # 按连杆名中的手指前缀建立“连杆索引→手指序号”映射

    def read(self):
        data=self.hand.get_contacts()  # 获取手部所有接触对数据
        a=_numpy(data['link_a']).reshape(-1); b=_numpy(data['link_b']).reshape(-1)  # 取出接触对两侧连杆索引并展平
        fa=_numpy(data['force_a']).reshape(-1,3); fb=_numpy(data['force_b']).reshape(-1,3)  # 取出两侧接触力并展平为 (N,3)
        valid=_numpy(data.get('valid_mask',np.ones(len(a),bool))).reshape(-1).astype(bool)  # 取出有效掩码，缺省则全为有效
        forces=np.zeros((5,3),np.float32); contact=np.zeros(5,bool)  # 初始化五根手指的合力与接触标志
        for left,right,force_a,force_b in zip(a[valid],b[valid],fa[valid],fb[valid]):  # 逐条遍历有效接触对
            for own,other,force in ((int(left),int(right),force_a),(int(right),int(left),force_b)):  # 对称处理接触对两侧（互为“自身/对方”）
                digit=self.digit_by_link.get(own)  # 查“自身连杆”对应的手指序号
                if digit is not None and other not in self.hand_ids:  # 若自身是手指且对方是外部物体
                    forces[digit]+=force; contact[digit]=True  # 累加该手指接触力并标记已接触
        if not np.isfinite(forces).all(): raise RuntimeError('Nonfinite finger contact force')  # 检测到非有限力则报错
        norm=np.linalg.norm(forces,axis=-1).astype(np.float32)  # 计算每根手指合力的模长
        if not np.isfinite(norm).all(): raise RuntimeError('Nonfinite finger force norm')  # 检测到非有限模长则报错
        return {'finger_force_world':forces, 'finger_force_norm':norm,  # 返回世界系接触力与模长
                'finger_force_display':np.clip(norm,0,30), 'finger_force_saturated':norm>30,  # 显示用裁剪值（0~30）与饱和标志
                'finger_contact':contact}  # 接触布尔标志

FEATURES={  # 声明各观测特征的 dtype 与 shape 元数据
 'obs.state.other.finger_force_world':{'dtype':'float32','shape':(5,3)},  # 世界系手指接触力
 'obs.state.other.finger_force_norm':{'dtype':'float32','shape':(5,)},  # 手指接触力模长
 'obs.state.other.finger_force_display':{'dtype':'float32','shape':(5,)},  # 显示用接触力
 'obs.state.other.finger_force_saturated':{'dtype':'bool','shape':(5,)},  # 接触力饱和标志
 'obs.state.other.finger_contact':{'dtype':'bool','shape':(5,)},  # 手指接触标志
 'obs.state.other.controller_phase':{'dtype':'int64','shape':(1,)},  # 控制器阶段
 'obs.state.other.controller_stage':{'dtype':'int64','shape':(1,)},  # 控制器步骤
}
