# -*- coding: utf-8 -*-
"""
证件照智能抠图与换底色工具 v5.0
技术栈: OpenCV + PIL/Pillow + Tkinter + NumPy
纯算法实现，无需联网，无需模型权重

核心算法 v5.0 - Canny/Sobel轮廓检测:
1. 使用Sobel算子计算梯度幅值图，找出人像边界
2. 使用多阈值Canny边缘检测，精确提取人像轮廓
3. 从图像边缘漫水填充，排除背景区域
4. 人像内部填充+细节保护（头发、眼睛、眼镜、衣服）
5. 背景色掩膜二次过滤，确保不抠到背景
6. 距离变换+高斯模糊创建自然过渡alpha通道
7. GrabCut回退方案，确保鲁棒性

功能特性:
1. 高精度Canny/Sobel轮廓检测人像分割
2. 人像完整性保护: 头发、眼睛、眼镜、衣服全面保护
3. 自然边缘过渡: 距离变换+高斯模糊无白边
4. 标准证件照底色: 纯白、中国红、标准蓝
5. 证件照规格裁剪: 1寸、2寸、小2寸(护照)
6. 美颜优化: 亮度、对比度、锐化
7. 批量处理: 多张图片一键处理
8. 实时预览: 左右分屏对比、缩放查看
9. 完整撤销/重做: 恢复所有参数
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageEnhance
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser
import threading
import queue
import time

# ============================================================
# 核心图像处理算法类 - v5.0 Canny/Sobel轮廓检测版
# ============================================================
class ImageProcessor:
    """图像处理核心引擎 v5.0 - Canny/Sobel轮廓检测人像分割"""
    
    PHOTO_SIZES = {
        '1寸': (295, 413),
        '2寸': (413, 579),
        '小2寸(护照)': (390, 567)
    }
    
    BG_COLORS = {
        '纯白': (255, 255, 255),
        '中国红': (0, 0, 255),
        '标准蓝': (175, 71, 14)
    }
    
    def __init__(self):
        self.original_image = None
        self.processed_image = None
        self.mask = None
        self.alpha_mask = None
        self.bg_color = (255, 255, 255)
        self.brightness = 1.0
        self.contrast = 1.0
        self.sharpness = 1.0
    
    def load_image(self, filepath):
        try:
            img = cv2.imdecode(np.fromfile(filepath, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return False
            self.original_image = img.copy()
            return True
        except Exception as e:
            print(f"加载图片失败: {e}")
            return False
    
    def detect_background_color(self, image):
        """从图像边缘采样检测背景色"""
        h, w = image.shape[:2]
        samples = []
        margin = 5
        step = max(1, min(h, w) // 30)
        
        for x in range(margin, w - margin, step):
            samples.append(image[margin, x])
            samples.append(image[h - margin, x])
        for y in range(margin, h - margin, step):
            samples.append(image[y, margin])
            samples.append(image[y, w - margin])
        
        samples.append(image[margin, margin])
        samples.append(image[margin, w - margin])
        samples.append(image[h - margin, margin])
        samples.append(image[h - margin, w - margin])
        
        samples = np.array(samples, dtype=np.float32)
        return np.median(samples, axis=0)
    
    def _sobel_edge_map(self, gray):
        """使用Sobel算子计算梯度幅值图"""
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
        magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
        return magnitude.astype(np.uint8)
    
    def _build_bg_mask(self, image, bg_color_bgr):
        """构建背景色掩膜 - 标记所有与背景色相近的像素"""
        h, w = image.shape[:2]
        
        bg_color = bg_color_bgr.astype(np.float32)
        img_float = image.astype(np.float32)
        
        diff = np.sqrt(np.sum((img_float - bg_color) ** 2, axis=2))
        
        # 计算自适应阈值
        edge_region_diff = []
        margin = 10
        step = max(1, min(h, w) // 20)
        for x in range(margin, w - margin, step):
            d = np.sqrt(np.sum((image[margin, x].astype(np.float32) - bg_color) ** 2))
            edge_region_diff.append(d)
            d = np.sqrt(np.sum((image[h - margin, x].astype(np.float32) - bg_color) ** 2))
            edge_region_diff.append(d)
        for y in range(margin, h - margin, step):
            d = np.sqrt(np.sum((image[y, margin].astype(np.float32) - bg_color) ** 2))
            edge_region_diff.append(d)
            d = np.sqrt(np.sum((image[y, w - margin].astype(np.float32) - bg_color) ** 2))
            edge_region_diff.append(d)
        
        if edge_region_diff:
            threshold = max(30, np.percentile(edge_region_diff, 90) * 3)
        else:
            threshold = 50
        
        bg_mask = (diff < threshold).astype(np.uint8) * 255
        
        return bg_mask
    
    def _find_portrait_contour(self, image, bg_mask):
        """使用Canny/Sobel找到人像外轮廓"""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Sobel梯度图 - 找到所有强边缘
        sobel_map = self._sobel_edge_map(gray)
        
        # 2. Canny边缘检测 - 多阈值
        canny_low = cv2.Canny(gray, 15, 50)
        canny_mid = cv2.Canny(gray, 30, 100)
        canny_high = cv2.Canny(gray, 50, 150)
        
        # 合并Canny结果
        canny_combined = cv2.bitwise_or(canny_low, canny_mid)
        canny_combined = cv2.bitwise_or(canny_combined, canny_high)
        
        # 3. Sobel阈值化 - 找到梯度强的区域
        _, sobel_binary = cv2.threshold(sobel_map, 30, 255, cv2.THRESH_BINARY)
        
        # 4. 合并Sobel和Canny结果
        edge_combined = cv2.bitwise_or(sobel_binary, canny_combined)
        
        # 5. 膨胀边缘，连接断开的轮廓线
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edge_dilated = cv2.dilate(edge_combined, kernel, iterations=2)
        
        # 6. 在背景掩膜的反转区域内找轮廓
        # 背景的反转 = 可能的人像区域
        fg_candidate = cv2.bitwise_not(bg_mask)
        
        # 7. 从边缘中心开始漫水填充，找出封闭的人像区域
        # 先创建一个掩膜，从图像边缘开始填充背景
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        
        # 从四角和边缘中点开始漫水填充，标记所有从边缘可达的背景区域
        fill_points = []
        margin = 2
        for x in range(margin, w - margin, max(1, w // 15)):
            fill_points.append((x, margin))
            fill_points.append((x, h - margin))
        for y in range(margin, h - margin, max(1, h // 15)):
            fill_points.append((margin, y))
            fill_points.append((w - margin, y))
        fill_points.append((margin, margin))
        fill_points.append((w - margin, margin))
        fill_points.append((margin, h - margin))
        fill_points.append((w - margin, h - margin))
        
        # 创建一个用于漫水填充的图像
        # 将强边缘设为屏障（255），其他区域设为0
        fill_image = edge_dilated.copy()
        
        for pt in fill_points:
            if 0 <= pt[0] < w and 0 <= pt[1] < h:
                if fill_image[pt[1], pt[0]] < 128:
                    cv2.floodFill(fill_image, flood_mask, pt, 255,
                                 loDiff=5, upDiff=5, 
                                 flags=cv2.FLOODFILL_FIXED_RANGE)
        
        # fill_image中从边缘可达并填充的区域 = 背景
        # 未被填充的区域 = 人像
        portrait_mask = np.zeros((h, w), dtype=np.uint8)
        portrait_mask[fill_image[:h, :w] < 128] = 255
        
        return portrait_mask
    
    def _fill_portrait_interior(self, portrait_mask, bg_mask):
        """填充人像内部空洞 - 确保人像完整"""
        h, w = portrait_mask.shape
        
        # 1. 使用背景掩膜辅助 - 背景区域绝对不是人像
        portrait_clean = cv2.bitwise_and(portrait_mask, cv2.bitwise_not(bg_mask))
        
        # 2. 从中心区域开始漫水填充
        # 人像一定在图像中心
        flood_image = portrait_clean.copy()
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        
        center_points = [
            (w // 2, h // 2),
            (w // 2, int(h * 0.3)),
            (w // 2, int(h * 0.6)),
            (int(w * 0.35), h // 2),
            (int(w * 0.65), h // 2),
            (int(w * 0.3), int(h * 0.7)),
            (int(w * 0.7), int(h * 0.7)),
            (int(w * 0.4), int(h * 0.2)),
            (int(w * 0.6), int(h * 0.2)),
        ]
        
        for pt in center_points:
            if 0 < pt[0] < w and 0 < pt[1] < h:
                cv2.floodFill(flood_image, flood_mask, pt, 255,
                             loDiff=0, upDiff=0)
        
        # 3. 形态学闭运算填充小孔
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        flood_image = cv2.morphologyEx(flood_image, cv2.MORPH_CLOSE, kernel)
        
        # 4. 再次从中心扩展
        flood_mask2 = np.zeros((h + 2, w + 2), dtype=np.uint8)
        for pt in center_points:
            if 0 < pt[0] < w and 0 < pt[1] < h:
                cv2.floodFill(flood_image, flood_mask2, pt, 255,
                             loDiff=10, upDiff=10)
        
        # 5. 大核闭运算连接断裂区域
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        flood_image = cv2.morphologyEx(flood_image, cv2.MORPH_CLOSE, kernel_large)
        
        # 6. 移除小区域
        flood_image = self._remove_small_regions(flood_image, min_size=800)
        
        return flood_image
    
    def _protect_portrait_details(self, image, mask):
        """保护人像细节 - 头发、眼睛、眼镜、衣服"""
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        
        # 1. 保护肤色区域
        lower_skin = np.array([0, 128, 75], dtype=np.uint8)
        upper_skin = np.array([255, 175, 130], dtype=np.uint8)
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # 限制肤色检测在中心区域
        center_mask = np.zeros_like(skin_mask)
        center_mask[int(h*0.1):int(h*0.85), int(w*0.12):int(w*0.88)] = 255
        skin_mask = cv2.bitwise_and(skin_mask, center_mask)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
        
        mask = np.maximum(mask, skin_mask)
        
        # 2. 保护深色区域（头发、眼镜框等）
        # 在图像上半部分检测深色区域
        top_mask = np.zeros_like(mask)
        top_mask[int(h*0.05):int(h*0.55), int(w*0.1):int(w*0.9)] = 255
        
        # 深色区域
        dark_mask = cv2.inRange(gray, 0, 90)
        dark_in_top = cv2.bitwise_and(dark_mask, top_mask)
        
        # 中等深度区域（棕色头发等）
        medium_mask = cv2.inRange(gray, 70, 140)
        medium_in_top = cv2.bitwise_and(medium_mask, top_mask)
        
        # 合并
        hair_mask = cv2.bitwise_or(dark_in_top, medium_in_top)
        
        # 排除肤色
        non_skin = cv2.bitwise_not(skin_mask)
        hair_mask = cv2.bitwise_and(hair_mask, non_skin)
        
        # 限制在中心区域
        center_hair = np.zeros_like(mask)
        center_hair[int(h*0.03):int(h*0.5), int(w*0.12):int(w*0.88)] = 255
        hair_mask = cv2.bitwise_and(hair_mask, center_hair)
        
        kernel_hair = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_CLOSE, kernel_hair)
        hair_mask = cv2.dilate(hair_mask, kernel, iterations=2)
        
        mask = np.maximum(mask, hair_mask)
        
        # 3. Haar级联检测保护眼睛和面部
        try:
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_eye.xml')
            
            faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))
            
            for (x, y, fw, fh) in faces:
                # 扩展人脸区域保护
                ex1 = max(0, x - int(fw * 0.3))
                ey1 = max(0, y - int(fh * 0.6))
                ex2 = min(w, x + fw + int(fw * 0.3))
                ey2 = min(h, y + fh + int(fh * 0.5))
                mask[ey1:ey2, ex1:ex2] = 255
                
                # 精确保护眼睛
                roi_gray = gray[y:y+fh, x:x+fw]
                eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3, minSize=(12, 12))
                for (ex, ey, ew, eh) in eyes:
                    eye_x1 = max(0, x + ex - int(ew * 0.5))
                    eye_y1 = max(0, y + ey - int(eh * 0.5))
                    eye_x2 = min(w, x + ex + ew + int(ew * 0.5))
                    eye_y2 = min(h, y + ey + eh + int(eh * 0.5))
                    mask[eye_y1:eye_y2, eye_x1:eye_x2] = 255
                
                # 保护嘴巴
                mask[max(0,y+int(fh*0.55)):min(h,y+int(fh*0.9)), 
                     max(0,x+int(fw*0.25)):min(w,x+int(fw*0.75))] = 255
        except Exception as e:
            print(f"人脸检测跳过: {e}")
        
        # 4. 保护衣服区域 - 使用边缘检测
        clothes_y1 = int(h * 0.4)
        clothes_y2 = int(h * 0.92)
        clothes_x1 = int(w * 0.12)
        clothes_x2 = int(w * 0.88)
        
        roi_gray = gray[clothes_y1:clothes_y2, clothes_x1:clothes_x2]
        clothes_edges = cv2.Canny(roi_gray, 15, 60)
        clothes_edges = cv2.dilate(clothes_edges, np.ones((3,3), np.uint8), iterations=2)
        
        clothes_mask = np.zeros_like(mask)
        clothes_mask[clothes_y1:clothes_y2, clothes_x1:clothes_x2] = clothes_edges
        mask = np.maximum(mask, clothes_mask)
        
        # 从衣服区域内部漫水填充
        for pt_x in [int(w * 0.3), int(w * 0.5), int(w * 0.7)]:
            for pt_y in [int(h * 0.55), int(h * 0.7), int(h * 0.85)]:
                if 0 < pt_x < w and 0 < pt_y < h and mask[pt_y, pt_x] == 255:
                    flood_tmp = mask.copy()
                    flood_mask_tmp = np.zeros((h + 2, w + 2), dtype=np.uint8)
                    cv2.floodFill(flood_tmp, flood_mask_tmp, (pt_x, pt_y), 255,
                                 loDiff=6, upDiff=6)
                    mask = np.maximum(mask, flood_tmp)
        
        return mask
    
    def _remove_small_regions(self, mask, min_size=500):
        """移除小的连通区域"""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        
        if num_labels <= 1:
            return mask
        
        largest_label = 1
        max_area = stats[1, cv2.CC_STAT_AREA]
        for i in range(2, num_labels):
            if stats[i, cv2.CC_STAT_AREA] > max_area:
                max_area = stats[i, cv2.CC_STAT_AREA]
                largest_label = i
        
        result = np.zeros_like(mask)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= min_size or i == largest_label:
                result[labels == i] = 255
        
        return result
    
    def _erode_border(self, mask, pixels=2):
        """从掩膜边缘向内腐蚀，确保不包含背景像素"""
        edge_margin = pixels
        result = mask.copy()
        result[:edge_margin, :] = 0
        result[-edge_margin:, :] = 0
        result[:, :edge_margin] = 0
        result[:, -edge_margin:] = 0
        return result
    
    def create_smooth_alpha(self, image, mask):
        """创建平滑alpha通道 - 消除白边、锯齿"""
        h, w = image.shape[:2]
        
        kernel_tiny = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        # 清理掩膜
        mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_tiny)
        mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel_small)
        
        # 向内腐蚀1像素，消除白边
        mask_clean = cv2.erode(mask_clean, kernel_tiny, iterations=1)
        
        # 距离变换
        dist_transform = cv2.distanceTransform(mask_clean, cv2.DIST_L2, 
                                                cv2.DIST_MASK_PRECISE)
        
        # 自适应过渡宽度
        base_edge_width = max(3, min(8, int(min(h, w) * 0.012)))
        
        # 创建alpha通道 - 线性过渡
        alpha = np.where(dist_transform >= base_edge_width,
                        1.0,
                        dist_transform / base_edge_width).astype(np.float32)
        
        # 多尺度高斯模糊
        blur1 = cv2.GaussianBlur(alpha, (3, 3), 0.8)
        blur2 = cv2.GaussianBlur(alpha, (5, 5), 1.2)
        alpha = cv2.addWeighted(blur1, 0.7, blur2, 0.3, 0)
        
        # 确保内部完全不透明
        _, sure_fg = cv2.threshold(dist_transform, base_edge_width * 2, 255, 
                                   cv2.THRESH_BINARY)
        alpha = np.where(sure_fg > 0, 1.0, alpha)
        
        # 确保外部完全透明
        alpha[mask_clean == 0] = 0.0
        
        # 转换为8位
        alpha = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0.5)
        
        return alpha
    
    def segment_background(self, progress_callback=None):
        """执行背景分割主流程 v5.0 - Canny/Sobel轮廓检测"""
        if self.original_image is None:
            return False
        
        if progress_callback:
            progress_callback(5, "开始轮廓检测处理...")
        
        image = self.original_image.copy()
        h, w = image.shape[:2]
        
        # Step 1: 检测背景色
        bg_color = self.detect_background_color(image)
        if progress_callback:
            progress_callback(10, f"检测背景色: BGR({bg_color[0]:.0f},{bg_color[1]:.0f},{bg_color[2]:.0f})")
        
        # Step 2: 构建背景色掩膜
        bg_mask = self._build_bg_mask(image, bg_color)
        if progress_callback:
            progress_callback(20, "背景色区域标记完成")
        
        # Step 3: 使用Canny/Sobel找到人像轮廓
        portrait_mask = self._find_portrait_contour(image, bg_mask)
        if progress_callback:
            progress_callback(40, "人像轮廓检测完成")
        
        # Step 4: 填充人像内部
        portrait_filled = self._fill_portrait_interior(portrait_mask, bg_mask)
        if progress_callback:
            progress_callback(55, "人像区域填充完成")
        
        # Step 5: 保护人像细节（头发、眼睛、眼镜、衣服）
        portrait_protected = self._protect_portrait_details(image, portrait_filled)
        if progress_callback:
            progress_callback(70, "人像细节保护完成")
        
        # Step 6: 最终清理 - 确保边缘不被包含
        edge_margin = max(3, int(min(h, w) * 0.025))
        portrait_protected[:edge_margin, :] = 0
        portrait_protected[-edge_margin:, :] = 0
        portrait_protected[:, :edge_margin] = 0
        portrait_protected[:, -edge_margin:] = 0
        
        # 用背景掩膜再过滤一次
        portrait_protected = cv2.bitwise_and(portrait_protected, cv2.bitwise_not(bg_mask))
        
        # 移除小区域
        portrait_protected = self._remove_small_regions(portrait_protected, min_size=500)
        
        # 确保中心区域有人像
        center_check = portrait_protected[int(h*0.2):int(h*0.8), int(w*0.25):int(w*0.75)]
        if np.sum(center_check > 0) < center_check.size * 0.1:
            # 如果中心区域几乎为空，说明轮廓检测失败，使用GrabCut回退
            if progress_callback:
                progress_callback(75, "轮廓检测不足，回退到GrabCut...")
            portrait_protected = self._grabcut_fallback(image, bg_mask)
        
        if progress_callback:
            progress_callback(80, "创建平滑alpha通道...")
        
        # Step 7: 创建alpha通道
        self.alpha_mask = self.create_smooth_alpha(image, portrait_protected)
        
        # Step 8: 生成结果
        b, g, r = cv2.split(image)
        self.processed_image = cv2.merge([b, g, r, self.alpha_mask])
        self.mask = portrait_protected
        
        if progress_callback:
            progress_callback(100, "轮廓检测处理完成!")
        
        return True
    
    def _grabcut_fallback(self, image, bg_mask):
        """GrabCut回退方案 - 当轮廓检测效果不好时使用"""
        h, w = image.shape[:2]
        
        mask = np.zeros(image.shape[:2], np.uint8)
        rect = (int(w * 0.15), int(h * 0.08), int(w * 0.70), int(h * 0.85))
        
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        try:
            cv2.grabCut(image, mask, rect, bgdModel, fgdModel, 6, cv2.GC_INIT_WITH_RECT)
            
            fg_mask = np.where((mask == 1) | (mask == 3), 255, 0).astype(np.uint8)
            
            # 用背景掩膜过滤
            fg_mask = cv2.bitwise_and(fg_mask, cv2.bitwise_not(bg_mask))
            
            # 边缘清除
            edge_margin = max(3, int(min(h, w) * 0.025))
            fg_mask[:edge_margin, :] = 0
            fg_mask[-edge_margin:, :] = 0
            fg_mask[:, :edge_margin] = 0
            fg_mask[:, -edge_margin:] = 0
            
            fg_mask = self._remove_small_regions(fg_mask, min_size=500)
            
            # 保护人像细节
            fg_mask = self._protect_portrait_details(image, fg_mask)
            
            return fg_mask
        except:
            return fg_mask
    
    def apply_background_color(self, color_bgr):
        """应用背景色 - 自然融合无断层"""
        if self.processed_image is None:
            return None
        
        b, g, r, a = cv2.split(self.processed_image)
        
        # 创建背景图像
        bg = np.zeros_like(self.processed_image[:, :, :3])
        bg[:] = color_bgr
        
        # 使用alpha通道混合
        alpha = a.astype(np.float32) / 255.0
        alpha_3ch = cv2.merge([alpha, alpha, alpha])
        
        # 前景和背景混合
        fg = cv2.merge([b, g, r]).astype(np.float32)
        bg_float = bg.astype(np.float32)
        
        result = fg * alpha_3ch + bg_float * (1 - alpha_3ch)
        result = result.astype(np.uint8)
        
        # 边缘处进行特殊处理，避免白边
        # 检测边缘过渡区域
        edge_mask = np.where((alpha > 0.01) & (alpha < 0.99), 1.0, 0.0).astype(np.float32)
        edge_mask_3ch = cv2.merge([edge_mask, edge_mask, edge_mask])
        
        # 对边缘区域进行颜色校正
        # 使用原始图像的颜色，避免颜色偏差
        if np.any(edge_mask > 0):
            # 在边缘区域，稍微调整颜色使其更接近原始人像
            fg_edge = fg * edge_mask_3ch
            bg_edge = bg_float * edge_mask_3ch
            
            # 使用原始颜色进行微调
            result_edge = fg_edge * alpha_3ch + bg_edge * (1 - alpha_3ch)
            result_edge = result_edge.astype(np.uint8)
            
            # 只在边缘区域应用校正
            edge_binary = (edge_mask > 0).astype(np.uint8)
            edge_binary_3ch = cv2.merge([edge_binary, edge_binary, edge_binary])
            result = np.where(edge_binary_3ch > 0, result_edge, result)
            result = result.astype(np.uint8)
        
        # 转换为RGB
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
        
        # 应用美颜参数
        pil_img = Image.fromarray(result_rgb)
        enhancer = ImageEnhance.Brightness(pil_img)
        pil_img = enhancer.enhance(self.brightness)
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(self.contrast)
        enhancer = ImageEnhance.Sharpness(pil_img)
        pil_img = enhancer.enhance(self.sharpness)
        
        return np.array(pil_img)
    
    def crop_to_size(self, image_rgb, size_name):
        """裁剪到指定证件照尺寸"""
        if size_name not in self.PHOTO_SIZES:
            return image_rgb
        
        target_w, target_h = self.PHOTO_SIZES[size_name]
        h, w = image_rgb.shape[:2]
        
        # 计算目标比例
        target_ratio = target_w / target_h
        src_ratio = w / h
        
        if src_ratio > target_ratio:
            # 原图更宽，裁剪宽度
            new_w = int(h * target_ratio)
            x_start = (w - new_w) // 2
            cropped = image_rgb[:, x_start:x_start + new_w]
        else:
            # 原图更高，裁剪高度
            new_h = int(w / target_ratio)
            y_start = (h - new_h) // 2
            if y_start < 0:
                y_start = 0
            cropped = image_rgb[y_start:y_start + new_h, :]
        
        # 缩放到目标尺寸
        result = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)
        
        return result
    
    def save_image(self, filepath, image_rgb, as_png=False):
        """保存图片"""
        try:
            if as_png and self.alpha_mask is not None:
                # 保存带透明通道的PNG
                alpha = cv2.resize(self.alpha_mask, (image_rgb.shape[1], image_rgb.shape[0]))
                r, g, b = cv2.split(image_rgb)
                rgba = cv2.merge([r, g, b, alpha])
                pil_img = Image.fromarray(rgba)
                pil_img.save(filepath, 'PNG')
            else:
                # 保存JPG
                pil_img = Image.fromarray(image_rgb)
                pil_img.save(filepath, quality=95)
            return True
        except Exception as e:
            print(f"保存失败: {e}")
            return False
    
    def batch_process(self, filepaths, output_dir, bg_color_bgr, size_name, save_png, 
                      brightness=1.0, contrast=1.0, sharpness=1.0,
                      progress_callback=None):
        """批量处理图片"""
        results = []
        total = len(filepaths)
        
        for i, filepath in enumerate(filepaths):
            try:
                if progress_callback:
                    progress = int((i / total) * 100)
                    progress_callback(progress, f"处理中 ({i+1}/{total}): {os.path.basename(filepath)}")
                
                # 加载并处理单张图片
                temp_processor = ImageProcessor()
                temp_processor.brightness = brightness
                temp_processor.contrast = contrast
                temp_processor.sharpness = sharpness
                
                if not temp_processor.load_image(filepath):
                    results.append((filepath, False, "加载失败"))
                    continue
                
                if not temp_processor.segment_background():
                    results.append((filepath, False, "分割失败"))
                    continue
                
                # 应用背景色 (BGR格式)
                result_rgb = temp_processor.apply_background_color(bg_color_bgr)
                
                # 裁剪
                if size_name and size_name != '原图':
                    result_rgb = temp_processor.crop_to_size(result_rgb, size_name)
                
                # 生成输出文件名
                base_name = os.path.splitext(os.path.basename(filepath))[0]
                ext = '.png' if save_png else '.jpg'
                out_path = os.path.join(output_dir, f"{base_name}_processed{ext}")
                
                if temp_processor.save_image(out_path, result_rgb, as_png=save_png):
                    results.append((filepath, True, out_path))
                else:
                    results.append((filepath, False, "保存失败"))
                    
            except Exception as e:
                results.append((filepath, False, str(e)))
        
        if progress_callback:
            progress_callback(100, "批量处理完成!")
        
        return results


# ============================================================
# 拖拽支持组件
# ============================================================
class DropTarget:
    """简化的拖拽支持 (Tkinter DnD 兼容)"""
    
    @staticmethod
    def bind_drag_drop(widget, callback):
        """为控件绑定拖拽事件"""
        try:
            import tkinterdnd2
            widget.drop_target_register(tkinterdnd2.DND_FILES)
            widget.dnd_bind('<<Drop>>', lambda e: callback(e.data))
            return True
        except ImportError:
            return False


# ============================================================
# 图片显示Canvas
# ============================================================
class ImageCanvas(tk.Canvas):
    """支持缩放、拖拽的图片显示控件"""
    
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self.image = None  # PIL Image
        self.photo = None  # PhotoImage
        self.zoom = 1.0
        self.configure(bg='#2b2b2b', highlightthickness=0)
        
        # 绑定事件
        self.bind('<MouseWheel>', self._on_mousewheel)
        self.bind('<Button-4>', lambda e: self._on_mousewheel(e, 1))
        self.bind('<Button-5>', lambda e: self._on_mousewheel(e, -1))
        
        # 延迟更新显示
        self.bind('<Configure>', lambda e: self._update_display())
    
    def set_image(self, image_rgb):
        """设置显示的图片 (RGB numpy array)"""
        if image_rgb is None:
            self.delete('all')
            self.image = None
            self.photo = None
            return
            
        self.image = Image.fromarray(image_rgb)
        self.zoom = 1.0
        self._update_display()
    
    def _update_display(self):
        """更新显示"""
        if self.image is None:
            return
            
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10 or h < 10:
            return
            
        # 计算缩放比例以适应画布
        img_w, img_h = self.image.size
        scale = min(w / img_w, h / img_h) * self.zoom
        new_w, new_h = int(img_w * scale), int(img_h * scale)
        
        if new_w > 0 and new_h > 0:
            resized = self.image.resize((new_w, new_h), Image.LANCZOS)
            self.photo = ImageTk.PhotoImage(resized)
            
            self.delete('all')
            x = (w - new_w) // 2
            y = (h - new_h) // 2
            self.create_image(x, y, anchor='nw', image=self.photo)
    
    def _on_mousewheel(self, event, delta=None):
        """鼠标滚轮缩放"""
        if delta is None:
            delta = event.delta
        
        if delta > 0:
            self.zoom = min(self.zoom * 1.2, 5.0)
        else:
            self.zoom = max(self.zoom / 1.2, 0.2)
        self._update_display()
    
    def reset_zoom(self):
        """重置缩放"""
        self.zoom = 1.0
        self._update_display()


# ============================================================
# 主应用窗口 v3.0
# ============================================================
class IDPhotoApp:
    """证件照抠图主应用 v4.1"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("证件照智能抠图与换底色工具 v4.1")
        self.root.geometry("1280x820")
        self.root.minsize(1000, 700)
        
        # 主题样式
        self._setup_style()
        
        # 处理器
        self.processor = ImageProcessor()
        self.history = []  # 操作历史
        self.history_index = -1  # 当前历史索引
        self.current_preview = None  # 当前预览图(RGB)
        self.is_compare_mode = False  # 对比模式标志
        self.normal_preview = None  # 保存正常模式的预览
        self.is_saving_history = False  # 防止递归保存历史
        
        # 状态变量
        self.status_var = tk.StringVar(value="就绪")
        self.progress_var = tk.DoubleVar(value=0)
        self.bg_color_var = tk.StringVar(value='纯白')
        self.size_var = tk.StringVar(value='原图')
        self.zoom_var = tk.StringVar(value='100%')
        
        # 构建界面
        self._build_menu()
        self._build_toolbar()
        self._build_main_area()
        self._build_statusbar()
        self._build_shortcuts()
        
        # 消息队列 (用于线程间通信)
        self.msg_queue = queue.Queue()
        self._check_queue()
    
    def _setup_style(self):
        """设置界面样式"""
        style = ttk.Style()
        try:
            style.theme_use('clam')
        except:
            pass
        
        # 自定义颜色
        self.bg_dark = '#2b2b2b'
        self.bg_light = '#f5f5f5'
        self.accent = '#4a90d9'
        self.accent_dark = '#357abd'
        self.text_dark = '#333333'
        self.text_light = '#ffffff'
        
        # 配置样式
        style.configure('TFrame', background=self.bg_light)
        style.configure('Dark.TFrame', background=self.bg_dark)
        style.configure('TLabel', background=self.bg_light, foreground=self.text_dark, font=('微软雅黑', 10))
        style.configure('TButton', font=('微软雅黑', 10), padding=6)
        style.configure('Accent.TButton', background=self.accent, foreground='white')
        style.map('Accent.TButton', background=[('active', self.accent_dark)])
        style.configure('TCombobox', font=('微软雅黑', 10))
        style.configure('Vertical.TScrollbar', background='#cccccc')
        style.configure('TProgressbar', thickness=8)
        
        self.root.configure(bg=self.bg_light)
    
    def _build_menu(self):
        """构建菜单栏"""
        menubar = tk.Menu(self.root)
        
        # 文件菜单
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="打开图片...", command=self.open_file, accelerator="Ctrl+O")
        file_menu.add_command(label="批量处理...", command=self.batch_process, accelerator="Ctrl+B")
        file_menu.add_separator()
        file_menu.add_command(label="保存为JPG...", command=lambda: self.save_file(False), accelerator="Ctrl+S")
        file_menu.add_command(label="保存为PNG(透明底)...", command=lambda: self.save_file(True), accelerator="Ctrl+Shift+S")
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.quit, accelerator="Ctrl+Q")
        menubar.add_cascade(label="文件", menu=file_menu)
        
        # 编辑菜单
        edit_menu = tk.Menu(menubar, tearoff=0)
        edit_menu.add_command(label="重置图片", command=self.reset_image, accelerator="Ctrl+R")
        edit_menu.add_command(label="撤销操作", command=self.undo, accelerator="Ctrl+Z")
        edit_menu.add_command(label="重做操作", command=self.redo, accelerator="Ctrl+Y")
        edit_menu.add_separator()
        edit_menu.add_command(label="重置美颜参数", command=self.reset_beauty)
        menubar.add_cascade(label="编辑", menu=edit_menu)
        
        # 视图菜单
        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_command(label="重置缩放", command=self.reset_zoom, accelerator="Ctrl+0")
        view_menu.add_command(label="全屏预览", command=self.fullscreen_preview, accelerator="F11")
        view_menu.add_command(label="对比原图", command=self.toggle_compare, accelerator="Tab")
        menubar.add_cascade(label="视图", menu=view_menu)
        
        # 帮助菜单
        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="使用说明", command=self.show_help)
        help_menu.add_command(label="快捷键", command=self.show_shortcuts)
        help_menu.add_command(label="关于", command=self.show_about)
        menubar.add_cascade(label="帮助", menu=help_menu)
        
        self.root.config(menu=menubar)
    
    def _build_toolbar(self):
        """构建工具栏"""
        toolbar = ttk.Frame(self.root, style='TFrame')
        toolbar.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(10, 5))
        
        # 左侧：文件操作
        left_frame = ttk.Frame(toolbar)
        left_frame.pack(side=tk.LEFT)
        
        ttk.Button(left_frame, text="📂 打开", command=self.open_file, 
                  style='Accent.TButton').pack(side=tk.LEFT, padx=3)
        ttk.Button(left_frame, text="💾 保存", command=lambda: self.save_file(False)).pack(side=tk.LEFT, padx=3)
        ttk.Button(left_frame, text="⚙ 批量", command=self.batch_process).pack(side=tk.LEFT, padx=3)
        
        # 中间：背景色选择
        center_frame = ttk.Frame(toolbar)
        center_frame.pack(side=tk.LEFT, padx=30)
        
        ttk.Label(center_frame, text="底色:").pack(side=tk.LEFT, padx=(0, 5))
        self.bg_combo = ttk.Combobox(center_frame, textvariable=self.bg_color_var, 
                                    values=list(ImageProcessor.BG_COLORS.keys()), 
                                    width=10, state='readonly')
        self.bg_combo.pack(side=tk.LEFT, padx=3)
        self.bg_combo.bind('<<ComboboxSelected>>', lambda e: self._on_bg_color_change())
        
        # 自定义颜色按钮
        ttk.Button(center_frame, text="🎨 自定义", command=self.choose_custom_color, width=8).pack(side=tk.LEFT, padx=3)
        
        # 尺寸选择
        ttk.Label(center_frame, text="  尺寸:").pack(side=tk.LEFT, padx=(15, 5))
        size_values = ['原图'] + list(ImageProcessor.PHOTO_SIZES.keys())
        self.size_combo = ttk.Combobox(center_frame, textvariable=self.size_var, 
                                      values=size_values, width=12, state='readonly')
        self.size_combo.pack(side=tk.LEFT, padx=3)
        self.size_combo.bind('<<ComboboxSelected>>', lambda e: self._on_size_change())
        
        # 右侧：操作按钮
        right_frame = ttk.Frame(toolbar)
        right_frame.pack(side=tk.RIGHT)
        
        ttk.Button(right_frame, text="🔄 重置", command=self.reset_image).pack(side=tk.LEFT, padx=3)
        ttk.Button(right_frame, text="↩ 撤销", command=self.undo).pack(side=tk.LEFT, padx=3)
        ttk.Button(right_frame, text="↪ 重做", command=self.redo).pack(side=tk.LEFT, padx=3)
        ttk.Button(right_frame, text="👁 对比", command=self.toggle_compare).pack(side=tk.LEFT, padx=3)
    
    def _build_main_area(self):
        """构建主内容区域"""
        main_frame = ttk.Frame(self.root, style='TFrame')
        main_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 左侧：原图
        left_panel = ttk.Frame(main_frame, style='Dark.TFrame')
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        left_header = ttk.Frame(left_panel, style='Dark.TFrame')
        left_header.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        ttk.Label(left_header, text="原图", background=self.bg_dark, 
                 foreground='white', font=('微软雅黑', 11, 'bold')).pack(side=tk.LEFT)
        
        self.canvas_original = ImageCanvas(left_panel)
        self.canvas_original.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))
        
        # 中间：美颜控制面板
        beauty_panel = ttk.Frame(main_frame, width=200)
        beauty_panel.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        beauty_panel.pack_propagate(False)
        
        ttk.Label(beauty_panel, text="✨ 美颜调整", font=('微软雅黑', 11, 'bold')).pack(pady=(10, 15))
        
        # 亮度
        ttk.Label(beauty_panel, text="亮度").pack(anchor='w')
        self.brightness_scale = tk.Scale(beauty_panel, from_=0.5, to=1.5, resolution=0.05,
                                        orient=tk.HORIZONTAL, command=self._on_beauty_change)
        self.brightness_scale.set(1.0)
        self.brightness_scale.pack(fill=tk.X, pady=(0, 10))
        
        # 对比度
        ttk.Label(beauty_panel, text="对比度").pack(anchor='w')
        self.contrast_scale = tk.Scale(beauty_panel, from_=0.5, to=1.5, resolution=0.05,
                                      orient=tk.HORIZONTAL, command=self._on_beauty_change)
        self.contrast_scale.set(1.0)
        self.contrast_scale.pack(fill=tk.X, pady=(0, 10))
        
        # 锐化
        ttk.Label(beauty_panel, text="锐化").pack(anchor='w')
        self.sharpness_scale = tk.Scale(beauty_panel, from_=0.5, to=2.0, resolution=0.05,
                                       orient=tk.HORIZONTAL, command=self._on_beauty_change)
        self.sharpness_scale.set(1.0)
        self.sharpness_scale.pack(fill=tk.X, pady=(0, 15))
        
        # 一键美化按钮
        ttk.Button(beauty_panel, text="🎯 一键优化", command=self.auto_beauty, 
                  style='Accent.TButton').pack(fill=tk.X, pady=5)
        
        ttk.Button(beauty_panel, text="↺ 重置参数", command=self.reset_beauty).pack(fill=tk.X, pady=5)
        
        # 处理按钮
        ttk.Separator(beauty_panel).pack(fill=tk.X, pady=15)
        ttk.Button(beauty_panel, text="🖼 开始抠图", command=self.start_processing, 
                  style='Accent.TButton').pack(fill=tk.X, pady=5)
        
        ttk.Button(beauty_panel, text="📤 导出JPG", command=lambda: self.save_file(False)).pack(fill=tk.X, pady=5)
        ttk.Button(beauty_panel, text="📤 导出PNG", command=lambda: self.save_file(True)).pack(fill=tk.X, pady=5)
        
        # 右侧：处理后预览
        right_panel = ttk.Frame(main_frame, style='Dark.TFrame')
        right_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        right_header = ttk.Frame(right_panel, style='Dark.TFrame')
        right_header.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        ttk.Label(right_header, text="预览", background=self.bg_dark, 
                 foreground='white', font=('微软雅黑', 11, 'bold')).pack(side=tk.LEFT)
        self.zoom_label = ttk.Label(right_header, textvariable=self.zoom_var, 
                                   background=self.bg_dark, foreground='#aaaaaa', font=('微软雅黑', 9))
        self.zoom_label.pack(side=tk.RIGHT)
        
        self.canvas_processed = ImageCanvas(right_panel)
        self.canvas_processed.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))
    
    def _build_statusbar(self):
        """构建状态栏"""
        statusbar = ttk.Frame(self.root, style='TFrame')
        statusbar.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(5, 10))
        
        # 左侧状态文本
        self.status_label = ttk.Label(statusbar, textvariable=self.status_var, 
                                     anchor='w', font=('微软雅黑', 9))
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        # 中间进度条
        self.progress = ttk.Progressbar(statusbar, variable=self.progress_var, 
                                       maximum=100, length=200, mode='determinate')
        self.progress.pack(side=tk.LEFT, padx=10)
        
        # 右侧信息
        self.size_info = ttk.Label(statusbar, text="", anchor='e', font=('微软雅黑', 9))
        self.size_info.pack(side=tk.RIGHT)
    
    def _build_shortcuts(self):
        """绑定快捷键"""
        self.root.bind('<Control-o>', lambda e: self.open_file())
        self.root.bind('<Control-O>', lambda e: self.open_file())
        self.root.bind('<Control-s>', lambda e: self.save_file(False))
        self.root.bind('<Control-S>', lambda e: self.save_file(True))
        self.root.bind('<Control-r>', lambda e: self.reset_image())
        self.root.bind('<Control-R>', lambda e: self.reset_image())
        self.root.bind('<Control-z>', lambda e: self.undo())
        self.root.bind('<Control-Z>', lambda e: self.undo())
        self.root.bind('<Control-y>', lambda e: self.redo())
        self.root.bind('<Control-Y>', lambda e: self.redo())
        self.root.bind('<Control-b>', lambda e: self.batch_process())
        self.root.bind('<Control-B>', lambda e: self.batch_process())
        self.root.bind('<Control-0>', lambda e: self.reset_zoom())
        self.root.bind('<F11>', lambda e: self.fullscreen_preview())
        self.root.bind('<Tab>', lambda e: self.toggle_compare())
        self.root.bind('<Control-q>', lambda e: self.root.quit())
        self.root.bind('<Escape>', lambda e: self._on_escape())
        
        # 拖拽支持 (延迟初始化)
        try:
            import tkinterdnd2
            DropTarget.bind_drag_drop(self.canvas_original, self._on_drop)
            DropTarget.bind_drag_drop(self.canvas_processed, self._on_drop)
        except ImportError:
            pass
    
    # ============================================================
    # 事件处理方法
    # ============================================================
    def _on_drop(self, files):
        """拖拽文件处理"""
        if files:
            if isinstance(files, str):
                files = files.strip('{}').split()
            if files:
                self.load_file(files[0])
    
    def _on_beauty_change(self, _):
        """美颜参数变化"""
        old_brightness = self.processor.brightness
        old_contrast = self.processor.contrast
        old_sharpness = self.processor.sharpness
        
        self.processor.brightness = self.brightness_scale.get()
        self.processor.contrast = self.contrast_scale.get()
        self.processor.sharpness = self.sharpness_scale.get()
        
        # 如果参数有变化，保存历史
        if (old_brightness != self.processor.brightness or
            old_contrast != self.processor.contrast or
            old_sharpness != self.processor.sharpness):
            # 延迟保存，避免频繁保存
            if not hasattr(self, '_beauty_history_timer'):
                self._beauty_history_timer = None
            if self._beauty_history_timer:
                self.root.after_cancel(self._beauty_history_timer)
            self._beauty_history_timer = self.root.after(
                500, lambda: self._save_to_history("美颜调整")
            )
        
        self.update_preview()
    
    def _on_bg_color_change(self):
        """背景色变化"""
        self._save_to_history(f"背景色: {self.bg_color_var.get()}")
        self.update_preview()
    
    def _on_size_change(self):
        """尺寸变化"""
        self._save_to_history(f"尺寸: {self.size_var.get()}")
        self.update_preview()
    
    def _check_queue(self):
        """检查消息队列"""
        try:
            while True:
                msg = self.msg_queue.get_nowait()
                if msg['type'] == 'progress':
                    self.progress_var.set(msg['value'])
                    self.status_var.set(msg['text'])
                elif msg['type'] == 'done':
                    self.progress_var.set(0)
                    self.status_var.set(msg['text'])
                    self.update_preview()
        except queue.Empty:
            pass
        self.root.after(100, self._check_queue)
    
    def _on_escape(self):
        """ESC键按下"""
        pass  # 预留
    
    # ============================================================
    # 业务方法 - 改进版本
    # ============================================================
    def open_file(self):
        """打开文件对话框"""
        filetypes = [('图片文件', '*.jpg *.jpeg *.png'), ('JPEG文件', '*.jpg *.jpeg'), ('PNG文件', '*.png')]
        filepath = filedialog.askopenfilename(title="选择图片", filetypes=filetypes)
        if filepath:
            self.load_file(filepath)
    
    def load_file(self, filepath):
        """加载文件"""
        self.status_var.set(f"正在加载: {os.path.basename(filepath)}")
        self.root.update()
        
        if self.processor.load_image(filepath):
            # 重置历史记录
            self.history = []
            self.history_index = -1
            self.is_compare_mode = False
            
            # 显示原图
            img_rgb = cv2.cvtColor(self.processor.original_image, cv2.COLOR_BGR2RGB)
            self.canvas_original.set_image(img_rgb)
            
            # 更新尺寸信息
            h, w = self.processor.original_image.shape[:2]
            self.size_info.config(text=f"尺寸: {w}×{h}")
            
            # 清空处理结果
            self.canvas_processed.set_image(None)
            self.current_preview = None
            
            # 自动开始处理
            self.status_var.set("图片加载完成，自动处理中...")
            threading.Thread(target=self._process_thread, daemon=True).start()
        else:
            messagebox.showerror("错误", "无法加载图片，请检查文件格式！")
            self.status_var.set("加载失败")
    
    def start_processing(self):
        """开始处理"""
        if self.processor.original_image is None:
            messagebox.showwarning("提示", "请先打开一张图片！")
            return
            
        self.status_var.set("处理中...")
        threading.Thread(target=self._process_thread, daemon=True).start()
    
    def _process_thread(self):
        """处理线程"""
        def progress_callback(value, text):
            self.msg_queue.put({'type': 'progress', 'value': value, 'text': text})
        
        try:
            success = self.processor.segment_background(progress_callback)
            if success:
                # 保存完整状态到历史
                self._save_to_history("抠图完成")
                self.msg_queue.put({'type': 'done', 'text': '抠图完成！'})
            else:
                self.msg_queue.put({'type': 'done', 'text': '处理失败'})
        except Exception as e:
            self.msg_queue.put({'type': 'done', 'text': f'处理出错: {str(e)}'})
    
    def _save_to_history(self, action_name="操作"):
        """保存当前完整状态到历史记录"""
        if self.is_saving_history:
            return
        
        self.is_saving_history = True
        
        try:
            # 如果处理器没有处理结果，不保存
            if self.processor.processed_image is None or self.processor.alpha_mask is None:
                return
            
            # 保存完整状态
            history_item = {
                'alpha': self.processor.alpha_mask.copy(),
                'processed': self.processor.processed_image.copy(),
                'brightness': self.processor.brightness,
                'contrast': self.processor.contrast,
                'sharpness': self.processor.sharpness,
                'bg_color': self.bg_color_var.get(),
                'size': self.size_var.get(),
                'custom_bg_color': getattr(self, 'custom_bg_color_bgr', None),
                'action': action_name
            }
            
            # 如果不是在历史末尾，清除后面的历史
            if self.history_index < len(self.history) - 1:
                self.history = self.history[:self.history_index + 1]
            
            self.history.append(history_item)
            self.history_index = len(self.history) - 1
            
            # 限制历史记录数量
            if len(self.history) > 50:
                self.history = self.history[-50:]
                self.history_index = len(self.history) - 1
            
        finally:
            self.is_saving_history = False
    
    def update_preview(self):
        """更新预览"""
        if self.processor.processed_image is None:
            return
            
        # 如果在对比模式，不更新预览
        if self.is_compare_mode:
            return
            
        # 获取背景色 (BGR格式)
        if self.bg_color_var.get() in ImageProcessor.BG_COLORS:
            bg_color_bgr = ImageProcessor.BG_COLORS[self.bg_color_var.get()]
        elif hasattr(self, 'custom_bg_color_bgr'):
            bg_color_bgr = self.custom_bg_color_bgr
        else:
            bg_color_bgr = (255, 255, 255)
        
        # 生成预览
        result_rgb = self.processor.apply_background_color(bg_color_bgr)
        
        # 裁剪
        if self.size_var.get() != '原图':
            result_rgb = self.processor.crop_to_size(result_rgb, self.size_var.get())
        
        self.current_preview = result_rgb
        self.normal_preview = result_rgb
        self.canvas_processed.set_image(result_rgb)
        
        # 更新尺寸信息
        if self.size_var.get() != '原图':
            h, w = result_rgb.shape[:2]
            self.size_info.config(text=f"尺寸: {w}×{h} ({self.size_var.get()})")
    
    def choose_custom_color(self):
        """选择自定义颜色"""
        color = colorchooser.askcolor(title="选择背景色", color=(255, 255, 255))
        if color[0]:
            rgb = tuple(map(int, color[0]))
            self.custom_bg_color_bgr = (rgb[2], rgb[1], rgb[0])
            self.bg_color_var.set("自定义")
            self._save_to_history("自定义背景色")
            self.update_preview()
    
    def auto_beauty(self):
        """一键美化"""
        self.brightness_scale.set(1.05)
        self.contrast_scale.set(1.1)
        self.sharpness_scale.set(1.2)
        self._on_beauty_change(None)
    
    def reset_beauty(self):
        """重置美颜参数"""
        self.brightness_scale.set(1.0)
        self.contrast_scale.set(1.0)
        self.sharpness_scale.set(1.0)
        self._on_beauty_change(None)
    
    def reset_image(self):
        """重置图片"""
        if self.processor.original_image is not None:
            # 退出对比模式
            self.is_compare_mode = False
            
            # 显示原图
            img_rgb = cv2.cvtColor(self.processor.original_image, cv2.COLOR_BGR2RGB)
            self.canvas_processed.set_image(img_rgb)
            self.current_preview = img_rgb
            self.status_var.set("已重置 - 点击对比按钮返回处理结果")
    
    def undo(self):
        """撤销操作 - 恢复完整状态"""
        if self.history_index > 0:
            self.history_index -= 1
            prev = self.history[self.history_index]
            
            # 恢复图片数据
            self.processor.alpha_mask = prev['alpha'].copy()
            self.processor.processed_image = prev['processed'].copy()
            
            # 恢复美颜参数
            self.processor.brightness = prev['brightness']
            self.processor.contrast = prev['contrast']
            self.processor.sharpness = prev['sharpness']
            
            # 恢复UI控件的美颜参数
            self.brightness_scale.set(prev['brightness'])
            self.contrast_scale.set(prev['contrast'])
            self.sharpness_scale.set(prev['sharpness'])
            
            # 恢复背景色
            self.bg_color_var.set(prev['bg_color'])
            if prev['custom_bg_color'] is not None:
                self.custom_bg_color_bgr = prev['custom_bg_color']
            
            # 恢复尺寸
            self.size_var.set(prev['size'])
            
            # 退出对比模式
            self.is_compare_mode = False
            self.update_preview()
            
            action_name = prev.get('action', '操作')
            self.status_var.set(f"已撤销: {action_name} ({self.history_index + 1}/{len(self.history)})")
        else:
            self.status_var.set("没有可撤销的操作")
            messagebox.showinfo("提示", "没有更多可撤销的操作")
    
    def redo(self):
        """重做操作 - 恢复完整状态"""
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            prev = self.history[self.history_index]
            
            # 恢复图片数据
            self.processor.alpha_mask = prev['alpha'].copy()
            self.processor.processed_image = prev['processed'].copy()
            
            # 恢复美颜参数
            self.processor.brightness = prev['brightness']
            self.processor.contrast = prev['contrast']
            self.processor.sharpness = prev['sharpness']
            
            # 恢复UI控件的美颜参数
            self.brightness_scale.set(prev['brightness'])
            self.contrast_scale.set(prev['contrast'])
            self.sharpness_scale.set(prev['sharpness'])
            
            # 恢复背景色
            self.bg_color_var.set(prev['bg_color'])
            if prev['custom_bg_color'] is not None:
                self.custom_bg_color_bgr = prev['custom_bg_color']
            
            # 恢复尺寸
            self.size_var.set(prev['size'])
            
            # 退出对比模式
            self.is_compare_mode = False
            self.update_preview()
            
            action_name = prev.get('action', '操作')
            self.status_var.set(f"已重做: {action_name} ({self.history_index + 1}/{len(self.history)})")
        else:
            self.status_var.set("没有可重做的操作")
    
    def reset_zoom(self):
        """重置缩放"""
        self.canvas_original.reset_zoom()
        self.canvas_processed.reset_zoom()
    
    def toggle_compare(self):
        """对比原图 - 修复版本"""
        if self.processor.original_image is None:
            return
        
        if not self.is_compare_mode:
            # 进入对比模式
            if self.current_preview is not None:
                self.normal_preview = self.current_preview
                
                orig_rgb = cv2.cvtColor(self.processor.original_image, cv2.COLOR_BGR2RGB)
                orig_img = Image.fromarray(orig_rgb)
                current_img = Image.fromarray(self.current_preview)
                
                # 调整大小一致
                if orig_img.size != current_img.size:
                    current_img = current_img.resize(orig_img.size, Image.LANCZOS)
                
                # 左右拼接对比
                w, h = orig_img.size
                compare = Image.new('RGB', (w * 2, h))
                compare.paste(orig_img, (0, 0))
                compare.paste(current_img, (w, 0))
                
                self.canvas_processed.set_image(np.array(compare))
                self.is_compare_mode = True
                self.status_var.set("对比模式 (点击对比按钮返回)")
        else:
            # 退出对比模式，恢复正常预览
            self.is_compare_mode = False
            if self.normal_preview is not None:
                self.canvas_processed.set_image(self.normal_preview)
                self.current_preview = self.normal_preview
                self.status_var.set("已返回预览模式")
    
    def fullscreen_preview(self):
        """全屏预览"""
        if self.current_preview is None:
            return
            
        top = tk.Toplevel(self.root)
        top.title("全屏预览 - 按ESC退出")
        top.attributes('-fullscreen', True)
        top.configure(bg='black')
        
        img = Image.fromarray(self.current_preview)
        sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
        iw, ih = img.size
        scale = min(sw / iw, sh / ih)
        img = img.resize((int(iw * scale), int(ih * scale)), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        
        label = tk.Label(top, image=photo, bg='black')
        label.image = photo
        label.pack(expand=True)
        
        top.bind('<Escape>', lambda e: top.destroy())
    
    def save_file(self, as_png):
        """保存文件"""
        if self.current_preview is None:
            messagebox.showwarning("提示", "没有可保存的图片！请先处理图片")
            return
            
        ext = '.png' if as_png else '.jpg'
        ftype = 'PNG文件' if as_png else 'JPEG文件'
        
        filepath = filedialog.asksaveasfilename(
            title=f"保存为{ftype}",
            defaultextension=ext,
            filetypes=[(ftype, f'*{ext}'), ('所有文件', '*.*')]
        )
        
        if filepath:
            if self.processor.save_image(filepath, self.current_preview, as_png=as_png):
                self.status_var.set(f"已保存到: {filepath}")
                messagebox.showinfo("成功", "图片保存成功！")
            else:
                messagebox.showerror("错误", "保存失败！")
    
    def batch_process(self):
        """批量处理"""
        BatchProcessDialog(self.root, self.processor)
    
    # ============================================================
    # 帮助与关于
    # ============================================================
    def show_help(self):
        """显示使用说明"""
        help_text = """
📖 证件照智能抠图工具 v3.0 - 使用说明

【基本操作】
1. 点击"打开"按钮或拖拽图片到窗口
2. 系统会自动进行背景分割
3. 选择需要的底色：纯白、中国红、标准蓝或自定义
4. 选择证件照尺寸：1寸、2寸、小2寸(护照)
5. 调整美颜参数使照片更自然
6. 点击"保存"导出处理后的图片

【v3.0 改进】
• 修复颜色通道问题，红色蓝色显示正确
• 增加人脸检测，保护眼睛、鼻子、嘴巴细节
• 增加头发和衣领区域保护
• 修复撤销功能，支持撤销/重做
• 修复对比功能，点击切换对比/预览模式
• 改进边缘处理，抠图更精细

【温馨提示】
• 建议使用光线均匀、背景简单的照片
• 人像居中、肩膀完整效果更佳
• 处理速度取决于图片大小和电脑性能
        """
        messagebox.showinfo("使用说明", help_text)
    
    def show_shortcuts(self):
        """显示快捷键"""
        shortcuts = """
⌨ 快捷键列表

文件操作:
  Ctrl+O  打开图片
  Ctrl+S  保存为JPG
  Ctrl+Shift+S  保存为PNG
  Ctrl+B  批量处理
  Ctrl+Q  退出程序

编辑操作:
  Ctrl+R  重置图片
  Ctrl+Z  撤销操作
  Ctrl+Y  重做操作

视图操作:
  Ctrl+0  重置缩放
  F11     全屏预览
  Tab     对比原图/返回
  ESC     退出全屏

其他:
  鼠标滚轮  缩放图片
  拖拽文件到窗口  快速打开
        """
        messagebox.showinfo("快捷键", shortcuts)
    
    def show_about(self):
        """显示关于"""
        about_text = """
证件照智能抠图与换底色工具 v3.0

技术栈:
  • OpenCV - 图像处理
  • PIL/Pillow - 图像编解码
  • Tkinter - 图形界面
  • NumPy - 数值计算

v3.0 改进:
  ✔ 修复颜色通道问题
  ✔ 增加人脸细节保护
  ✔ 增加头发衣领保护
  ✔ 修复撤销/重做功能
  ✔ 修复对比功能
  ✔ 改进分割算法精度

本软件免费使用，请勿用于商业用途。
        """
        messagebox.showinfo("关于", about_text)


# ============================================================
# 批量处理对话框
# ============================================================
class BatchProcessDialog(tk.Toplevel):
    """批量处理对话框"""
    
    def __init__(self, master, processor):
        super().__init__(master)
        self.title("批量处理")
        self.geometry("600x550")
        self.resizable(True, True)
        self.processor = processor
        self.files = []
        
        self._build_ui()
    
    def _build_ui(self):
        """构建界面"""
        # 顶部控制区
        top_frame = ttk.Frame(self)
        top_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)
        
        ttk.Button(top_frame, text="添加图片", command=self.add_files, 
                  style='Accent.TButton').pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="清空列表", command=self.clear_files).pack(side=tk.LEFT, padx=5)
        
        # 文件列表
        list_frame = ttk.Frame(self)
        list_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.listbox = tk.Listbox(list_frame, selectmode=tk.EXTENDED, font=('微软雅黑', 9))
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scrollbar.set)
        
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 选项区
        opt_frame = ttk.LabelFrame(self, text="处理选项", padding=10)
        opt_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        
        # 底色选择
        ttk.Label(opt_frame, text="底色:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        self.bg_combo = ttk.Combobox(opt_frame, values=list(ImageProcessor.BG_COLORS.keys()), 
                                    width=10, state='readonly')
        self.bg_combo.set('纯白')
        self.bg_combo.grid(row=0, column=1, padx=5, pady=5)
        
        # 尺寸选择
        ttk.Label(opt_frame, text="尺寸:").grid(row=0, column=2, padx=5, pady=5, sticky='w')
        size_values = ['原图'] + list(ImageProcessor.PHOTO_SIZES.keys())
        self.size_combo = ttk.Combobox(opt_frame, values=size_values, width=12, state='readonly')
        self.size_combo.set('原图')
        self.size_combo.grid(row=0, column=3, padx=5, pady=5)
        
        # 格式选择
        self.png_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt_frame, text="保存为PNG(透明底)", variable=self.png_var).grid(
            row=0, column=4, padx=10, pady=5)
        
        # 美颜参数
        beauty_frame = ttk.Frame(opt_frame)
        beauty_frame.grid(row=1, column=0, columnspan=5, pady=(10, 0), sticky='w')
        
        ttk.Label(beauty_frame, text="亮度:").pack(side=tk.LEFT, padx=5)
        self.brightness_val = tk.DoubleVar(value=1.0)
        tk.Scale(beauty_frame, from_=0.5, to=1.5, resolution=0.05, orient=tk.HORIZONTAL,
                variable=self.brightness_val, length=100).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(beauty_frame, text="对比度:").pack(side=tk.LEFT, padx=5)
        self.contrast_val = tk.DoubleVar(value=1.0)
        tk.Scale(beauty_frame, from_=0.5, to=1.5, resolution=0.05, orient=tk.HORIZONTAL,
                variable=self.contrast_val, length=100).pack(side=tk.LEFT, padx=5)
        
        ttk.Label(beauty_frame, text="锐化:").pack(side=tk.LEFT, padx=5)
        self.sharpness_val = tk.DoubleVar(value=1.0)
        tk.Scale(beauty_frame, from_=0.5, to=2.0, resolution=0.05, orient=tk.HORIZONTAL,
                variable=self.sharpness_val, length=100).pack(side=tk.LEFT, padx=5)
        
        # 进度和按钮
        bottom_frame = ttk.Frame(self)
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)
        
        self.progress = ttk.Progressbar(bottom_frame, mode='determinate', maximum=100)
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        ttk.Button(bottom_frame, text="开始处理", command=self.start_process, 
                  style='Accent.TButton').pack(side=tk.RIGHT)
    
    def add_files(self):
        """添加文件"""
        filetypes = [('图片文件', '*.jpg *.jpeg *.png')]
        files = filedialog.askopenfilenames(title="选择图片", filetypes=filetypes)
        for f in files:
            if f not in self.files:
                self.files.append(f)
                self.listbox.insert(tk.END, os.path.basename(f))
    
    def clear_files(self):
        """清空列表"""
        self.files.clear()
        self.listbox.delete(0, tk.END)
    
    def start_process(self):
        """开始处理"""
        if not self.files:
            messagebox.showwarning("提示", "请先添加图片！")
            return
            
        output_dir = filedialog.askdirectory(title="选择输出目录")
        if not output_dir:
            return
            
        # 获取参数 - BG_COLORS现在是BGR格式
        bg_color_bgr = ImageProcessor.BG_COLORS[self.bg_combo.get()]
        size_name = self.size_combo.get()
        save_png = self.png_var.get()
        
        brightness = self.brightness_val.get()
        contrast = self.contrast_val.get()
        sharpness = self.sharpness_val.get()
        
        # 执行处理
        def progress_cb(value, text):
            self.progress['value'] = value
            self.update_idletasks()
        
        # 禁用按钮防止重复点击
        for child in self.winfo_children():
            if isinstance(child, ttk.Button):
                child.configure(state='disabled')
        
        # 处理线程
        def process_thread():
            processor = ImageProcessor()
            results = processor.batch_process(
                self.files, output_dir, bg_color_bgr, size_name, save_png,
                brightness, contrast, sharpness, progress_cb
            )
            
            # 统计结果
            success = sum(1 for r in results if r[1])
            fail = len(results) - success
            
            self.after(0, lambda: self._show_results(success, fail, output_dir))
        
        threading.Thread(target=process_thread, daemon=True).start()
    
    def _show_results(self, success, fail, output_dir):
        """显示结果"""
        for child in self.winfo_children():
            if isinstance(child, ttk.Button):
                child.configure(state='normal')
        
        self.progress['value'] = 0
        messagebox.showinfo("处理完成", 
                           f"成功: {success} 张\n失败: {fail} 张\n\n输出目录: {output_dir}")


# ============================================================
# 程序入口
# ============================================================
def main():
    """程序主入口"""
    # 优先尝试使用支持拖拽的Tk
    root = None
    try:
        import tkinterdnd2
        root = tkinterdnd2.TkinterDnD.Tk()
    except ImportError:
        root = tk.Tk()
    
    app = IDPhotoApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
