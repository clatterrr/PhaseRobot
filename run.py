#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ONNX模型推理脚本
从文本文件读取输入数据，运行ONNX模型推理，并将输出保存到文本文件

使用方法:
    python run_onnx_inference.py
"""

import numpy as np
import onnxruntime as ort
from datetime import datetime
import os
import sys

# ==================== 配置参数（请在此处修改） ====================
# ONNX模型文件路径
MODEL_PATH = "E:/D5/PhaseBetweener-main/PhaseBetweener-main/Unity/Assets/Demo/Authoring/Model/LaFAN1_150_DeepPhases.onnx"

# 输入文本文件路径（每行一个数字）
INPUT_FILE = "InputData1.txt"

# 输出文本文件路径（如果为None，将自动生成）
OUTPUT_FILE = "TestOutput1.txt"  # 例如: "output.txt" 或 None（自动生成）
# ================================================================


def read_array_from_file(filepath):
    """
    从文本文件读取数组
    文件格式：每行一个数字，以#开头的行为注释
    
    Args:
        filepath: 输入文件路径
        
    Returns:
        numpy数组，包含从文件读取的数值
    """
    values = []
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"输入文件不存在: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            
            # 跳过空行和注释行
            if not line or line.startswith('#'):
                continue
            
            try:
                value = float(line)
                values.append(value)
            except ValueError as e:
                print(f"警告: 第{line_num}行无法解析为数字: {line}")
                continue
    
    if len(values) == 0:
        raise ValueError(f"文件中没有有效的数值数据")
    
    return np.array(values, dtype=np.float32)


def save_array_to_file(array, filepath):
    """
    将数组保存到文本文件
    每行一个数值，格式为8位小数
    
    Args:
        array: numpy数组
        filepath: 输出文件路径
    """
    with open(filepath, 'w', encoding='utf-8') as f:
        # 写入文件头信息
        f.write(f"# 输出数组\n")
        f.write(f"# 时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# 数组长度: {len(array)}\n")
        f.write(f"# 格式: 每行一个数值\n")
        f.write(f"\n")
        
        # 写入数据，每行一个数值
        for value in array:
            f.write(f"{value:.8f}\n")
    
    print(f"输出数组已保存到: {filepath}")


def run_inference(model_path, input_array):
    """
    运行ONNX模型推理
    
    Args:
        model_path: ONNX模型文件路径
        input_array: 输入numpy数组
        
    Returns:
        输出numpy数组
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    # 创建ONNX Runtime会话
    print(f"加载ONNX模型: {model_path}")
    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    # 获取输入输出信息
    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    output_name = session.get_outputs()[0].name
    output_shape = session.get_outputs()[0].shape
    
    print(f"输入名称: {input_name}, 输入形状: {input_shape}")
    print(f"输出名称: {output_name}, 输出形状: {output_shape}")
    
    # 检查输入数组长度
    expected_input_size = np.prod([s for s in input_shape if s > 0])
    if len(input_array) != expected_input_size:
        print(f"警告: 输入数组长度 {len(input_array)} 与模型期望的输入大小 {expected_input_size} 不匹配")
        print(f"      模型输入形状: {input_shape}")
    
    # 将输入数组重塑为模型期望的形状
    # 如果形状中有-1或动态维度，使用实际输入长度
    reshaped_shape = []
    for dim in input_shape:
        if dim == -1 or dim is None:
            # 动态维度，使用实际大小
            remaining_size = len(input_array) // np.prod([s for s in reshaped_shape if s > 0])
            reshaped_shape.append(remaining_size)
            break
        else:
            reshaped_shape.append(dim)
    
    # 如果还有剩余维度，添加到形状中
    if len(reshaped_shape) < len(input_shape):
        remaining = len(input_array) // np.prod(reshaped_shape)
        reshaped_shape.append(remaining)
    
    input_reshaped = input_array.reshape(reshaped_shape)
    print(f"输入数组形状调整为: {input_reshaped.shape}")
    
    # 运行推理
    print("运行模型推理...")
    outputs = session.run([output_name], {input_name: input_reshaped})
    output_array = outputs[0]
    
    # 将输出展平为一维数组
    output_flat = output_array.flatten()
    print(f"输出数组长度: {len(output_flat)}")
    
    return output_flat


def main():
    # 使用硬编码的配置参数
    model_path = MODEL_PATH
    input_file = INPUT_FILE
    output_file = OUTPUT_FILE
    
    # 如果没有指定输出文件，自动生成
    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_dir = os.path.dirname(input_file) if os.path.dirname(input_file) else '.'
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = os.path.join(output_dir, f"{base_name}_output_{timestamp}.txt")
    
    try:
        # 读取输入数组
        print(f"读取输入文件: {input_file}")
        input_array = read_array_from_file(input_file)
        print(f"输入数组长度: {len(input_array)}")
        print(f"输入数组前5个值: {input_array[:5]}")
        
        # 运行推理
        output_array = run_inference(model_path, input_array)
        
        # 保存输出
        print(f"保存输出文件: {output_file}")
        save_array_to_file(output_array, output_file)
        
        print("\n推理完成！")
        print(f"输入: {len(input_array)} 个值")
        print(f"输出: {len(output_array)} 个值")
        print(f"输出文件: {output_file}")
        
    except Exception as e:
        print(f"错误: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()

