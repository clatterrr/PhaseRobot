

# 数据说明

InputData1, OutputData1: 第一组输入输出数据

InputData2, OutputData2: 第二组输入输出数据

AuthoringInBetweeningController.cs : 关键输入输出文件详细注释

run.py: 简化版的python运行文件. 使用LaFAN1_150_DeepPhases.onnx 推理, 输入InputData1.txt, 输出TestOutput1.txt, 其中的数据应该和OutputData1 差不多. 实际上大概有1%的误差, 暂时没查到哪里出错了

# AI对话

https://chatgpt.com/c/694cf9a9-867c-8320-b939-5067bb03d8f1

# 需要准备的数据

包括当前帧, 前7帧, 后7帧, 一共13个帧的位置朝向和速度

当前帧, 每个骨骼的位置朝向速度

目标帧, 每个骨骼的位置朝向速度

# 输出数据

预测帧的位置

预测帧, 每个骨骼的位置朝向速度

目标空间接触预测

接触预测

相位更新

# 需要准备的数据详细

骨骼数量:22 | 接触骨骼:5 | 关键点:13

【第一部分】时间序列根轨迹数据

每个关键点: 位置XZ(2) + 方向XZ(2) + 速度XZ(2) + 时间偏移(1) = 7个值 × 13个关键点 = 91

```jsx
Vector3 position = RootSeries.GetPosition(index).GetRelativePositionTo(InputPose.Root);
Vector3 direction = RootSeries.GetDirection(index).GetRelativeDirectionTo(InputPose.Root);
Vector3 velocity = RootSeries.Velocities[index].GetRelativeDirectionTo(InputPose.Root);
float t = Path.TimeInterval - GetDeltaTimeOffset() - TimeSeries.GetKey(i).Timestamp;
```

【第二部分】当前角色骨骼数据

每个骨骼: 位置(3) + 前向(3) + 上向(3) + 速度(3) = 12个值 × 22个骨骼 = 264

【第三部分】目标姿态骨骼数据

每个骨骼: 位置(3) + 前向(3) + 上向(3) + 速度(3) = 12个值 × 22个骨骼 = 264

总计 = 91 + 264 + 264

# 输出数据详细

【第一部分】当前时刻根预测

根空间: 位置XZ(2) + 方向XZ(2) + 速度XZ(2) = 6个值 | 目标空间: 位置XZ(2) + 方向XZ(2) + 速度XZ(2) = 6个值 | 总计: 12个值

【第二部分.1】根空间未来轨迹

6个未来关键点 × [位置XZ(2) + 方向XZ(2) + 速度XZ(2)] = 36个值

【第二部分.2】目标空间未来轨迹

6个未来关键点 × [位置XZ(2) + 方向XZ(2) + 速度XZ(2)] = 36个值

【第三部分.1】根空间骨骼预测

22个骨骼 × [位置(3) + 前向(3) + 上向(3) + 速度(3)] = 264个值

【第三部分.2】目标空间骨骼预测

22个骨骼 × [位置(3) + 前向(3) + 上向(3) + 速度(3)] = 264个值

【第四部分】接触状态预测

接触骨骼数量: 5 | 范围: 0-1

【第五部分】相位更新

模式: 深度相位 (DeepPhases) | 关键点: 7 × Channels: 5 × 4

总输出维度: -757 | 各部分: -12+-72+-528+-5+-140

根空间是什么 ? 目标空间是什么 ? 既然是预测两个给定位置的中间位置动作, 那么肯定有很多动作, 为什么只预测了一个动作 ? 因为每个动作的每个骨骼都有一个确定值 ? 相位是什么 ? 接触状态是什么 ? 13个关键点是什么

# 整个流程

第一步输入数据

第二步推理

第三步读取数据

Neural ONNX Animation.cs

```
	public virtual void  Update() {
		System.DateTime t = Utility.GetTimestamp();
		Utility.SetFPS(Mathf.RoundToInt(Framerate));
		if(NeuralNetwork.Model != null) {
			Feed();
			//Run the inference.
            NeuralNetwork.RunSession();
			Read();
		}
		InferenceTime = (float)Utility.GetElapsedTime(t);
	}
```