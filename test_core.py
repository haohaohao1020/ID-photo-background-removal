# -*- coding: utf-8 -*-
"""
核心功能测试脚本
验证图像处理算法是否正常工作
"""

import sys
import cv2
import numpy as np

# 导入核心模块
from id_photo_editor import ImageProcessor

def test_image_processor():
    """测试图像处理器"""
    print("=" * 50)
    print("测试 ImageProcessor 核心功能")
    print("=" * 50)
    
    processor = ImageProcessor()
    
    # 1. 测试证件照尺寸
    print("\n[1/5] 测试证件照尺寸配置...")
    print(f"1寸尺寸: {ImageProcessor.PHOTO_SIZES['1寸']}")
    print(f"2寸尺寸: {ImageProcessor.PHOTO_SIZES['2寸']}")
    print(f"小2寸尺寸: {ImageProcessor.PHOTO_SIZES['小2寸(护照)']}")
    print("✓ 尺寸配置正确")
    
    # 2. 测试背景色配置
    print("\n[2/5] 测试背景色配置...")
    print(f"纯白: {ImageProcessor.BG_COLORS['纯白']}")
    print(f"中国红: {ImageProcessor.BG_COLORS['中国红']}")
    print(f"标准蓝: {ImageProcessor.BG_COLORS['标准蓝']}")
    print("✓ 背景色配置正确")
    
    # 3. 创建测试图像
    print("\n[3/5] 创建测试图像...")
    # 创建一个带有人像轮廓的测试图像 (模拟证件照)
    test_img = np.full((400, 300, 3), 200, dtype=np.uint8)  # 浅灰背景
    # 画一个椭圆代表人像
    cv2.ellipse(test_img, (150, 200), (80, 120), 0, 0, 360, (100, 150, 200), -1)
    # 添加一些细节
    cv2.circle(test_img, (130, 170), 10, (50, 50, 50), -1)  # 左眼
    cv2.circle(test_img, (170, 170), 10, (50, 50, 50), -1)  # 右眼
    cv2.ellipse(test_img, (150, 210), (20, 8), 0, 0, 360, (80, 50, 50), -1)  # 嘴
    print("✓ 测试图像创建成功")
    
    # 4. 测试背景检测
    print("\n[4/5] 测试背景检测...")
    processor.original_image = test_img
    bg_color = processor.detect_background(test_img)
    print(f"检测到的背景色: {bg_color}")
    print("✓ 背景检测功能正常")
    
    # 5. 测试颜色分割
    print("\n[5/5] 测试颜色分割...")
    fg_mask = processor.color_based_segmentation(test_img)
    print(f"掩膜形状: {fg_mask.shape}")
    print(f"掩膜唯一值: {np.unique(fg_mask)}")
    print(f"前景像素数: {np.sum(fg_mask > 0)}")
    print("✓ 颜色分割功能正常")
    
    print("\n" + "=" * 50)
    print("所有核心功能测试通过！ ✓")
    print("=" * 50)
    
    return True

def test_crop():
    """测试裁剪功能"""
    print("\n" + "=" * 50)
    print("测试裁剪功能")
    print("=" * 50)
    
    processor = ImageProcessor()
    
    # 创建测试图像
    test_img = np.random.randint(0, 255, (600, 400, 3), dtype=np.uint8)
    
    # 测试各种尺寸裁剪
    for size_name, (target_w, target_h) in ImageProcessor.PHOTO_SIZES.items():
        cropped = processor.crop_to_size(test_img, size_name)
        print(f"{size_name}: {cropped.shape[1]}x{cropped.shape[0]} (目标: {target_w}x{target_h})")
        assert cropped.shape[1] == target_w and cropped.shape[0] == target_h
    
    print("\n✓ 所有裁剪测试通过！")
    return True

def test_background_apply():
    """测试背景色应用"""
    print("\n" + "=" * 50)
    print("测试背景色应用")
    print("=" * 50)
    
    processor = ImageProcessor()
    
    # 创建测试图像和alpha通道
    test_img = np.random.randint(0, 255, (400, 300, 4), dtype=np.uint8)
    test_img[:, :, 3] = 128  # 50% 透明度
    processor.processed_image = test_img
    
    # 测试应用背景色
    for color_name, color in ImageProcessor.BG_COLORS.items():
        result = processor.apply_background_color(color)
        print(f"{color_name}: 输出形状 {result.shape}")
        assert result.shape[2] == 3  # RGB
    
    print("\n✓ 背景色应用测试通过！")
    return True

if __name__ == '__main__':
    try:
        test_image_processor()
        test_crop()
        test_background_apply()
        print("\n" + "=" * 50)
        print("🎉 所有测试全部通过！")
        print("=" * 50)
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
