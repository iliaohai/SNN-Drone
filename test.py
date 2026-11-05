import os
from ultralytics import YOLO
import torch.nn as nn
import torch
from spikingjelly.clock_driven.neuron import MultiStepParametricLIFNode, MultiStepLIFNode
from ultralytics.nn.modules.yolo_spikformer import MultiSpike4,MultiSpike2,MultiSpike1
fr_dict = {}
iter = 125 #the iters of an epoch

i = 0

model = YOLO('runs/detect/SNN-Drone/SNN-Drone-l-DIOR.pt')

def forward_hook_fn(module, input, output):  # 计算每一层的发放率
    global i
    if module.name == 'model.model.2.Conv.lif1':
        i = i+1
        print("i:",i)
        # print(output.shape)
    x_shape = torch.tensor(list(output.shape))

    if module.name  not in fr_dict.keys():
        
        fr_dict[module.name] = output.detach().mean() / iter
    else:
        
        fr_dict[module.name] = fr_dict[module.name] + output.detach().mean() / iter
for n, m in model.named_modules():
    if isinstance(m, MultiSpike4) or isinstance(m, torch.nn.Identity):
        print(n)
        m.name = n
        m.register_forward_hook(forward_hook_fn)

model.val(data="data.yaml",
          device=[0],
          batch=32,
          imgsz=640,
          split="test",
          save_json=True)


# 计算平均脉冲发放率
average_fire_rate = torch.mean(torch.stack(list(fr_dict.values())))
print("Average fire rate:", average_fire_rate.item())

