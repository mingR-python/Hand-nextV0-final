"""Monkeypatch a stock-robomimic bug that breaks per-component action keys.

``get_dataset_for_ep`` assumes every slash-separated key nests under
``obs``/``next_obs``, but only those two actually do -- ``action/eef_pos``-style
keys are stored flat, so any config using action components (which ACT needs
for per-component normalization) hits a bare ``AssertionError``. Invisible with
DexSuite's flat ``action_keys: ["actions"]`` alias, which is why only ACT hits it.

Auto-imported by registry.py's ``_import_local_modules()``, so it's applied
before any dataset loads.
"""
# 模块文档字符串：猴子补丁修复 robomimic 原生 bug，该 bug 会破坏按分量拆分动作键的读取。
# ``get_dataset_for_ep`` 假设每个以斜杠分隔的键都嵌套在 ``obs``/``next_obs`` 之下，
# 但实际上只有这两个是嵌套的——``action/eef_pos`` 这类键是平铺存储的，
# 因此任何使用动作分量（ACT 需要按分量归一化）的配置都会触发一个裸 ``AssertionError``。
# 用 DexSuite 平铺的 ``action_keys: ["actions"]`` 别名时该 bug 不可见，所以只有 ACT 会踩到它。
# 本文件由 registry.py 的 ``_import_local_modules()`` 自动导入，因此在任何数据集加载前即生效。

from __future__ import annotations  # 启用延迟注解求值

import robomimic.utils.dataset as dataset_module  # 导入 robomimic 的 dataset 模块，用于替换其方法


def _get_dataset_for_ep(self, ep, key):  # 定义替代后的按 episode 和键读取数据的方法
    key1, key2 = key.split("/", 1) if "/" in key else (None, None)  # 若键含斜杠则拆成两级键，否则都为 None
    is_nested_obs = key1 in ("obs", "next_obs")  # 判断是否为嵌套在 obs/next_obs 下的观测键

    key_should_be_in_memory = self.hdf5_cache_mode in ["all", "low_dim"]  # 判断该键是否应放入内存缓存
    if key_should_be_in_memory and is_nested_obs and key2 not in self.obs_keys_in_memory:  # 若该嵌套观测子键不在内存缓存集合中
        key_should_be_in_memory = False  # 则不从内存缓存读取

    if key_should_be_in_memory:  # 若应从内存缓存读取
        if is_nested_obs:  # 若是嵌套观测键
            return self.hdf5_cache[ep][key1][key2]  # 按 episode、一级键、二级键三层索引读取
        return self.hdf5_cache[ep][key]  # 否则直接按 episode、键两层索引读取（动作键平铺存储）
    return self.hdf5_file["data/{}/{}".format(ep, key)]  # 不在内存时从 HDF5 文件按 data/{ep}/{key} 路径读取


dataset_module.SequenceDataset.get_dataset_for_ep = _get_dataset_for_ep  # 用修复后的方法替换原方法（猴子补丁）
