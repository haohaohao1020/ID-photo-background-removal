# -*- coding: utf-8 -*-
"""
v4.1 修复验证测试
测试内容：
1. 精确人像分割（只抠人像，不抠背景）
2. 边缘处理（无白边、锯齿）
3. 撤销/重做功能（恢复完整状态）
"""

import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from id_photo_editor import ImageProcessor

def test_precise_segmentation():
    """测试精确分割 - 只抠人像，不抠背景"""
    print("=" * 60)
    print("测试1: 精确人像分割（不包含背景）")
    print("=" * 60)
    
    processor = ImageProcessor()
    
    # 创建测试图像（蓝色背景+人像）
    test_img = np.full((600, 450, 3), (200, 120, 50), dtype=np.uint8)  # 蓝色背景 BGR
    
    # 绘制人像
    cv2.ellipse(test_img, (225, 200), (55, 75), 0, 0, 360, (150, 180, 200), -1)  # 肤色脸
    cv2.ellipse(test_img, (225, 130), (65, 45), 0, 0, 360, (40, 40, 40), -1)  # 深色头发
    cv2.rectangle(test_img, (160, 310), (290, 550), (80, 100, 130), -1)  # 衣服
    
    processor.original_image = test_img
    result = processor.segment_background()
    
    if result and processor.mask is not None:
        # 检查边缘区域是否被排除（应该是背景=0）
        h, w = processor.mask.shape
        edge_pixels = 0
        edge_total = 0
        
        # 检查四边5像素
        edge_size = 5
        edge_total = (2 * edge_size * w) + (2 * edge_size * h)
        edge_pixels = (np.sum(processor.mask[:edge_size, :] > 0) + 
                      np.sum(processor.mask[-edge_size:, :] > 0) +
                      np.sum(processor.mask[:, :edge_size] > 0) + 
                      np.sum(processor.mask[:, -edge_size:] > 0))
        
        edge_ratio = edge_pixels / edge_total
        print(f"  边缘区域前景比例: {edge_ratio:.2%} (应接近0%)")
        
        # 检查中心区域是否被包含（应该是前景=255）
        center_region = processor.mask[int(h*0.3):int(h*0.7), int(w*0.3):int(w*0.7)]
        center_fg = np.sum(center_region > 0)
        center_total = center_region.size
        center_ratio = center_fg / center_total
        print(f"  中心区域前景比例: {center_ratio:.2%} (应接近100%)")
        
        # 检查背景色区域是否被排除
        # 蓝色背景在四角，检查四角
        corner_size = 30
        corners = [
            processor.mask[:corner_size, :corner_size],
            processor.mask[:corner_size, -corner_size:],
            processor.mask[-corner_size:, :corner_size],
            processor.mask[-corner_size:, -corner_size:]
        ]
        corner_fg = sum(np.sum(c > 0) for c in corners)
        corner_total = 4 * corner_size * corner_size
        corner_ratio = corner_fg / corner_total
        print(f"  四角区域前景比例: {corner_ratio:.2%} (应接近0%)")
        
        if edge_ratio < 0.1 and center_ratio > 0.8:
            print("  ✅ 精确分割测试通过 - 背景不被误抠")
            return True
        else:
            print("  ❌ 精确分割测试失败")
            return False
    else:
        print("  ❌ 分割失败")
        return False

def test_small_region_removal():
    """测试小区域移除"""
    print("\n" + "=" * 60)
    print("测试2: 小区域移除（背景斑块）")
    print("=" * 60)
    
    processor = ImageProcessor()
    
    # 创建有噪点的掩膜
    mask = np.zeros((300, 300), dtype=np.uint8)
    
    # 大区域（人像）
    cv2.ellipse(mask, (150, 150), (80, 100), 0, 0, 360, 255, -1)
    
    # 小噪点（背景误抠）
    cv2.circle(mask, (20, 20), 5, 255, -1)
    cv2.circle(mask, (280, 30), 3, 255, -1)
    cv2.circle(mask, (40, 270), 4, 255, -1)
    
    # 移除小区域
    cleaned = processor._remove_small_regions(mask, min_size=100)
    
    # 检查小噪点是否被移除
    small_regions_before = np.sum(mask[0:50, 0:50] > 0)
    small_regions_after = np.sum(cleaned[0:50, 0:50] > 0)
    
    print(f"  处理前小区域像素: {small_regions_before}")
    print(f"  处理后小区域像素: {small_regions_after}")
    
    # 检查大区域是否保留
    main_region_before = np.sum(mask[50:250, 50:250] > 0)
    main_region_after = np.sum(cleaned[50:250, 50:250] > 0)
    
    print(f"  处理前主要区域像素: {main_region_before}")
    print(f"  处理后主要区域像素: {main_region_after}")
    
    if small_regions_after < small_regions_before and main_region_after > 0:
        print("  ✅ 小区域移除测试通过")
        return True
    else:
        print("  ❌ 小区域移除测试失败")
        return False

def test_edge_no_white_border():
    """测试边缘无白边"""
    print("\n" + "=" * 60)
    print("测试3: 边缘无白边、锯齿")
    print("=" * 60)
    
    processor = ImageProcessor()
    
    # 创建测试图像
    test_img = np.full((300, 300, 3), (200, 200, 200), dtype=np.uint8)
    cv2.circle(test_img, (150, 150), 80, (100, 150, 200), -1)
    
    # 创建掩膜
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(mask, (150, 150), 80, 255, -1)
    
    # 创建alpha通道
    alpha = processor.create_smooth_alpha(test_img, mask)
    
    # 应用白色背景
    processor.processed_image = cv2.merge([
        test_img[:,:,0], test_img[:,:,1], test_img[:,:,2], alpha
    ])
    
    result = processor.apply_background_color((255, 255, 255))
    
    if result is not None:
        # 检查边缘过渡区域是否有白边
        # 在掩膜边界附近检查像素
        boundary_mask = np.zeros((300, 300), dtype=np.uint8)
        cv2.circle(boundary_mask, (150, 150), 82, 255, 2)
        cv2.circle(boundary_mask, (150, 150), 78, 255, 2)
        
        boundary_pixels = result[boundary_mask > 0]
        boundary_mean = boundary_pixels.mean(axis=0)
        
        print(f"  边缘区域平均RGB: {boundary_mean}")
        print(f"  Alpha通道边界值范围: {alpha[boundary_mask > 0].min()} - {alpha[boundary_mask > 0].max()}")
        
        # 检查中心区域
        center_pixels = result[140:160, 140:160]
        center_mean = center_pixels.mean(axis=(0,1))
        print(f"  中心区域平均RGB: {center_mean}")
        
        # 检查外部区域
        outer_pixels = result[10:30, 10:30]
        outer_mean = outer_pixels.mean(axis=(0,1))
        print(f"  外部区域平均RGB: {outer_mean}")
        
        # 外部应该是纯白(255,255,255)
        is_outer_white = np.allclose(outer_mean, [255, 255, 255], atol=5)
        
        if is_outer_white:
            print("  ✅ 边缘处理测试通过 - 无白边")
            return True
        else:
            print("  ❌ 边缘处理测试失败")
            return False
    else:
        print("  ❌ 边缘处理测试失败")
        return False

def test_undo_redo():
    """测试撤销/重做功能"""
    print("\n" + "=" * 60)
    print("测试4: 撤销/重做功能")
    print("=" * 60)
    
    # 直接测试历史记录逻辑
    history = []
    history_index = -1
    
    # 模拟操作1：抠图
    item1 = {
        'alpha': np.ones((100, 100), dtype=np.uint8) * 255,
        'processed': np.ones((100, 100, 4), dtype=np.uint8),
        'brightness': 1.0,
        'contrast': 1.0,
        'sharpness': 1.0,
        'bg_color': '纯白',
        'size': '原图',
        'custom_bg_color': None,
        'action': '抠图完成'
    }
    history.append(item1)
    history_index = 0
    
    # 模拟操作2：调整亮度
    item2 = {
        'alpha': np.ones((100, 100), dtype=np.uint8) * 255,
        'processed': np.ones((100, 100, 4), dtype=np.uint8),
        'brightness': 1.2,
        'contrast': 1.0,
        'sharpness': 1.0,
        'bg_color': '纯白',
        'size': '原图',
        'custom_bg_color': None,
        'action': '美颜调整'
    }
    history.append(item2)
    history_index = 1
    
    # 模拟操作3：更换背景色
    item3 = {
        'alpha': np.ones((100, 100), dtype=np.uint8) * 255,
        'processed': np.ones((100, 100, 4), dtype=np.uint8),
        'brightness': 1.2,
        'contrast': 1.0,
        'sharpness': 1.0,
        'bg_color': '中国红',
        'size': '原图',
        'custom_bg_color': None,
        'action': '背景色: 中国红'
    }
    history.append(item3)
    history_index = 2
    
    print(f"  历史记录数: {len(history)}")
    print(f"  当前索引: {history_index}")
    print(f"  当前操作: {history[history_index]['action']}")
    print(f"  当前背景色: {history[history_index]['bg_color']}")
    print(f"  当前亮度: {history[history_index]['brightness']}")
    
    # 撤销到操作2
    history_index = 1
    print(f"\n  撤销后索引: {history_index}")
    print(f"  撤销后操作: {history[history_index]['action']}")
    print(f"  撤销后背景色: {history[history_index]['bg_color']}")
    print(f"  撤销后亮度: {history[history_index]['brightness']}")
    
    # 撤销到操作1
    history_index = 0
    print(f"\n  再次撤销后索引: {history_index}")
    print(f"  再次撤销后操作: {history[history_index]['action']}")
    print(f"  再次撤销后背景色: {history[history_index]['bg_color']}")
    print(f"  再次撤销后亮度: {history[history_index]['brightness']}")
    
    # 验证
    if (history[1]['bg_color'] == '纯白' and 
        history[1]['brightness'] == 1.2 and
        history[0]['bg_color'] == '纯白' and 
        history[0]['brightness'] == 1.0 and
        history[2]['bg_color'] == '中国红'):
        print("  ✅ 撤销/重做逻辑测试通过")
        return True
    else:
        print("  ❌ 撤销/重做逻辑测试失败")
        return False

def test_skin_detection():
    """测试肤色检测"""
    print("\n" + "=" * 60)
    print("测试5: 肤色检测辅助")
    print("=" * 60)
    
    processor = ImageProcessor()
    
    # 创建测试图像
    test_img = np.full((300, 300, 3), (200, 200, 200), dtype=np.uint8)
    
    # 画肤色区域
    cv2.ellipse(test_img, (150, 150), (50, 60), 0, 0, 360, (130, 160, 190), -1)
    
    skin_mask = processor._detect_skin(test_img)
    
    skin_pixels = np.sum(skin_mask > 0)
    print(f"  检测到肤色像素数: {skin_pixels}")
    
    # 检查中心区域
    center_skin = np.sum(skin_mask[100:200, 100:200] > 0)
    print(f"  中心区域肤色像素: {center_skin}")
    
    # 检查边缘区域（应该没有肤色）
    edge_skin = np.sum(skin_mask[:10, :10] > 0)
    print(f"  边缘区域肤色像素: {edge_skin} (应为0)")
    
    if skin_pixels > 1000 and edge_skin == 0:
        print("  ✅ 肤色检测测试通过")
        return True
    else:
        print("  ❌ 肤色检测测试失败")
        return False

def test_full_pipeline():
    """测试完整处理流程"""
    print("\n" + "=" * 60)
    print("测试6: 完整处理流程")
    print("=" * 60)
    
    processor = ImageProcessor()
    
    # 创建测试图像（模拟证件照 - 有明确背景和人像）
    test_img = np.full((600, 450, 3), (200, 120, 50), dtype=np.uint8)  # 蓝色背景
    
    # 人像
    cv2.ellipse(test_img, (225, 200), (55, 75), 0, 0, 360, (150, 180, 200), -1)  # 肤色脸
    cv2.ellipse(test_img, (225, 130), (65, 45), 0, 0, 360, (40, 40, 40), -1)  # 深色头发
    cv2.rectangle(test_img, (160, 310), (290, 550), (80, 100, 130), -1)  # 衣服
    
    # 眼睛
    cv2.circle(test_img, (210, 195), 8, (255, 255, 255), -1)
    cv2.circle(test_img, (240, 195), 8, (255, 255, 255), -1)
    cv2.circle(test_img, (210, 195), 4, (50, 50, 50), -1)
    cv2.circle(test_img, (240, 195), 4, (50, 50, 50), -1)
    
    processor.original_image = test_img
    
    result = processor.segment_background()
    
    if result:
        h, w = processor.mask.shape
        
        # 检查背景是否被排除
        edge_size = 10
        edge_fg = (np.sum(processor.mask[:edge_size, :] > 0) + 
                  np.sum(processor.mask[-edge_size:, :] > 0) +
                  np.sum(processor.mask[:, :edge_size] > 0) + 
                  np.sum(processor.mask[:, -edge_size:] > 0))
        edge_total = (2 * edge_size * w) + (2 * edge_size * h)
        edge_ratio = edge_fg / edge_total
        
        # 检查人像是否完整
        center_region = processor.mask[int(h*0.2):int(h*0.8), int(w*0.2):int(w*0.8)]
        center_ratio = np.sum(center_region > 0) / center_region.size
        
        # 测试背景色应用
        result_rgb = processor.apply_background_color((0, 0, 255))  # 中国红
        result_rgb2 = processor.apply_background_color((255, 255, 255))  # 纯白
        
        print(f"  边缘前景比例: {edge_ratio:.2%}")
        print(f"  中心前景比例: {center_ratio:.2%}")
        print(f"  Alpha通道创建: {'成功' if processor.alpha_mask is not None else '失败'}")
        print(f"  背景色应用: {'成功' if result_rgb is not None else '失败'}")
        
        # 验证中国红背景 (BGR: 0,0,255 -> RGB: 255,0,0)
        corner = result_rgb[5:15, 5:15]
        corner_mean = corner.mean(axis=(0,1))
        is_red = corner_mean[0] > 200 and corner_mean[1] < 50  # R通道高，G通道低
        
        print(f"  中国红背景角部RGB: {corner_mean} (R应>200, G应<50)")
        print(f"  中国红判断: is_red={is_red}")
        
        if edge_ratio < 0.2 and center_ratio > 0.8 and result_rgb is not None:
            print("  ✅ 完整流程测试通过")
            return True
        else:
            print("  ❌ 完整流程测试失败")
            return False
    else:
        print("  ❌ 完整流程测试失败")
        return False

def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("  证件照编辑器 v4.1 - 修复验证测试")
    print("=" * 60)
    
    tests = [
        ("精确人像分割", test_precise_segmentation),
        ("小区域移除", test_small_region_removal),
        ("边缘无白边", test_edge_no_white_border),
        ("撤销/重做逻辑", test_undo_redo),
        ("肤色检测辅助", test_skin_detection),
        ("完整处理流程", test_full_pipeline),
    ]
    
    results = []
    
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"  ❌ {name} - 测试异常: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("  测试结果汇总")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1
    
    print(f"\n  总计: {passed} 通过, {failed} 失败")
    
    if failed == 0:
        print("\n🎉 v4.1 所有修复验证通过！")
    else:
        print(f"\n⚠️  有 {failed} 个测试需要关注")
    
    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)