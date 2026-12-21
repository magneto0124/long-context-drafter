# HiDraft 长上下文投机解码实验

本地重建于 2026-12-18。Ascend A3、TP2、BF16、单请求、贪心解码，默认每轮 1 个锚点和 7 个候选。

## 在 Ascend 容器运行

使用已有匹配 CANN 的 torch 和 torch-npu 环境，建议 Python 3.12。在本目录执行以下命令。默认数据目录为同级 vllm-tools/datasets，权重在 /home/models/Qwen3.8-27B 和 /home/models/Qwen3.8-27B-DFlash2。

```bash
# 新建环境时继承容器预装的 torch 和 torch-npu。已有环境可跳过创建。
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count())"
# requirements.txt 已指定清华源
python -m pip install -r requirements.txt
python -m pip check
python -c "import tp2, hidraft, pyarrow.parquet, jinja2; print('HiDraft imports OK')"
python prepare_mrcr.py --data ../vllm-tools/datasets/mrcr/2needle --count 50
export ASCEND_RT_VISIBLE_DEVICES=0,1
bash run_mrcr.sh baseline --count 1
bash run_mrcr.sh anchor --count 1
python compare_six.py baseline anchor
```

确认首条能正常生成、回滚及统计后运行全量。GSM8K 只统计接收情况。

```bash
set -e
for mode in baseline hidraft anchor short allpages p90; do
    bash run_mrcr.sh "$mode"
done
python compare_six.py
bash run_mrcr.sh gsm8k --gsm ../vllm-tools/datasets/gsm8k.jsonl
```

可用 --target 和 --draft 指定路径，准备数据时用相同的 --target。启动脚本在存在 .venv 时激活它。每条保存到 mrcr50/模式 或 gsm8k_tp2，重启跳过已完成样本。更改代码或权重后请用新输出目录，不能直接复用旧服务器断点。compare_six.py 只比较共同完成的样本，输出逐条 CSV、JSON 和配对 bootstrap 区间。部分结果带 _partial 后缀。接收长度为 1 加总接受候选数除以验证轮数，统计验证匹配前缀，EOS 截断可能导致输出数与匹配数不同。

## 实验对应关系

|模式|输入|历史选择|
|---|---|---|
|baseline|长|原生 DFlash2|
|hidraft|长|验证后截至最新接受 token 的 Q，保留近期|
|anchor|长|候选前截至锚点的 Q，保留近期|
|short|短|两处证据及最终问题保留，整轮回填，原生 DFlash2|
|allpages|长|anchor 时机，无强制近期位置|
|p90|长|anchor 时机，保留近期，累计远端总注意力的 90% 或用满预算|

hidraft.py 从备份恢复并整合两种 Q 时机。Target 零基第 35 层最近 8 个 Q，页长 64，历史上限 2047，近期 512 到 575。原始 Drafter KV 仍在设备上，按时间顺序取出后连续重编 RoPE。policies.py 的两个消融分支在 CPU 排序，不适合做时延比较。

tp2.py 将两模型的全注意力和 MLP 按 TP2 切分，线性注意力、词嵌入及输出头复制。每个进程先在 CPU 加载模型，需预留足够主存。分块预填充长度 2048。重建版使用 Transformers 5.25.0 的原生混合缓存回滚，替代旧版拒绝后重放。官方生成循环见 [Z Lab DFlash](https://github.com/z-lab/dflash/tree/1a3834c3bcadca24a3b996ef102ec8dd957514a0)，仅随附推理模块、包入口和 MIT 许可证。

## 本地检查

`python -B -m unittest -v` 只需标准库。测试覆盖页边界、P90、无滑窗、裁剪和配对汇总。尚未用真实 NPU 和权重验证重建版。
