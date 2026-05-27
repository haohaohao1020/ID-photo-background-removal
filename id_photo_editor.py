# -*- coding: utf-8 -*-
"""
证件照智能抠图与换底色工具 v3.0
技术栈: OpenCV + PIL/Pillow + Tkinter + NumPy
纯算法实现，无需联网，无需模型权重

功能特性:
1. 高精度背景分割: GrabCut + 颜色聚类 + 边缘检测 + 漫水填充 + 形态学处理
2. 发丝级边缘优化: 高斯模糊 + 羽化 + 透明度融合 + 细节保护
3. 标准证件照底色: 纯白、中国红、标准蓝
4. 证件照规格裁剪: 1寸、2寸、小2寸(护照)
5. 美颜优化: 亮度、对比度、锐化
6. 批量处理: 多张图片一键处理
7. 实时预览: 左右分屏对比、缩放查看

v3.0 更新:
- 修复颜色通道混淆问题
- 增加人像细节保护（眼睛、头发、衣领）
- 修复撤销和对比功能
- 改进分割算法，提升抠图精度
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
# 核心图像处理算法类
# ============================================================
class ImageProcessor:
    """图像处理核心引擎 v3.0"""
    
    # 标准证件照规格 (像素, 300dpi)
    PHOTO_SIZES = {
        '1寸': (295, 413),
        '2寸': (413, 579),
        '小2寸(护照)': (390, 567)
    }
    
    # 标准证件照底色 - 使用BGR格式（OpenCV原生格式）
    BG_COLORS = {
        '纯白': (255, 255, 255),
        '中国红': (0, 0, 255),
        '标准蓝': (175, 71, 14)
    }
    
    def __init__(self):
        self.original_image = None  # 原始图像 (BGR)
        self.processed_image = None  # 处理后的图像 (BGRA)
        self.mask = None  # 分割掩膜
        self.alpha_mask = None  # alpha通道掩膜
        self.bg_color = (255, 255, 255)  # 当前背景色 (BGR)
        self.brightness = 1.0  # 亮度
        self.contrast = 1.0  # 对比度
        self.sharpness = 1.0  # 锐化
    
    def load_image(self, filepath):
        """加载图片"""
        try:
            img = cv2.imdecode(np.fromfile(filepath, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return False
            self.original_image = img.copy()
            return True
        except Exception as e:
            print(f"加载图片失败: {e}")
            return False
    
    def detect_background(self, image, num_samples=20):
        """自动检测背景颜色 - 改进采样策略"""
        h, w = image.shape[:2]
        samples = []
        
        # 从图像边缘多点采样
        step = min(h, w) // (num_samples + 1)
        for i in range(1, num_samples + 1):
            # 上边
            samples.append(image[3, min(i * step, w - 1)])
            samples.append(image[8, min(i * step, w - 1)])
            # 下边
            samples.append(image[h - 3, min(i * step, w - 1)])
            samples.append(image[h - 8, min(i * step, w - 1)])
            # 左边
            samples.append(image[min(i * step, h - 1), 3])
            samples.append(image[min(i * step, h - 1), 8])
            # 右边
            samples.append(image[min(i * step, h - 1), w - 3])
            samples.append(image[min(i * step, h - 1), w - 8])
        
        # 四角采样
        samples.append(image[3, 3])
        samples.append(image[3, w - 3])
        samples.append(image[h - 3, 3])
        samples.append(image[h - 3, w - 3])
        
        samples = np.array(samples, dtype=np.float32)
        return np.median(samples, axis=0)
    
    def create_fg_mask(self, image):
        """改进的前景分割 - 保护人像细节"""
        h, w = image.shape[:2]
        
        # 初始化掩膜
        mask = np.zeros(image.shape[:2], np.uint8)
        
        # 定义更精确的前景区域 (中心区域)
        rect = (int(w * 0.12), int(h * 0.08), int(w * 0.76), int(h * 0.88))
        
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        try:
            # 使用更多迭代次数的GrabCut
            cv2.grabCut(image, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
            
            # 将确定的和可能的前景设为1
            mask2 = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
            
            # 保护中心区域 - 强制中心区域为前景
            center_region = np.zeros_like(mask2)
            center_x1, center_x2 = int(w * 0.2), int(w * 0.8)
            center_y1, center_y2 = int(h * 0.15), int(h * 0.85)
            center_region[center_y1:center_y2, center_x1:center_x2] = 1
            mask2 = np.maximum(mask2, center_region)
            
        except Exception as e:
            print(f"GrabCut失败: {e}, 使用颜色分割")
            mask2 = self.color_based_segmentation(image)
        
        return mask2
    
    def color_based_segmentation(self, image):
        """基于颜色聚类的分割 - 改进版本"""
        h, w = image.shape[:2]
        
        # 转换到HSV空间
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 检测背景色
        bg_color = self.detect_background(image)
        bg_hsv = cv2.cvtColor(np.uint8([[bg_color]]), cv2.COLOR_BGR2HSV)[0][0]
        
        # 创建背景掩膜 - 使用更严格的阈值
        lower = np.array([max(0, bg_hsv[0] - 25), 20, 20])
        upper = np.array([min(180, bg_hsv[0] + 25), 255, 255])
        
        bg_mask = cv2.inRange(hsv, lower, upper)
        
        # 形态学处理 - 使用更小的核
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_medium = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        # 先闭运算填充小孔，再开运算去除噪点
        bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_CLOSE, kernel_small)
        bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_OPEN, kernel_medium)
        
        # 反转得到前景
        fg_mask = cv2.bitwise_not(bg_mask)
        
        # 漫水填充中心区域 - 保护人像
        center = (w // 2, h // 2)
        mask_flood = fg_mask.copy()
        cv2.floodFill(mask_flood, None, center, 255, loDiff=15, upDiff=15)
        
        # 填充中心区域周围
        for offset in [(0, 0), (w//4, 0), (-w//4, 0), (0, h//4), (0, -h//4)]:
            pt = (w//2 + offset[0], h//2 + offset[1])
            if 0 < pt[0] < w and 0 < pt[1] < h:
                cv2.floodFill(mask_flood, None, pt, 255, loDiff=10, upDiff=10)
        
        return mask_flood
    
    def protect_face_details(self, image, mask):
        """保护人脸细节 - 眼睛、鼻子、嘴巴区域"""
        h, w = image.shape[:2]
        
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 使用Haar级联检测器检测人脸
        try:
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) > 0:
                for (x, y, fw, fh) in faces:
                    # 扩展人脸区域
                    expand_x = int(fw * 0.2)
                    expand_y = int(fh * 0.2)
                    
                    face_x1 = max(0, x - expand_x)
                    face_y1 = max(0, y - expand_y)
                    face_x2 = min(w, x + fw + expand_x)
                    face_y2 = min(h, y + fh + expand_y)
                    
                    # 强制人脸区域为前景
                    mask[face_y1:face_y2, face_x1:face_x2] = 255
                    
                    # 检测眼睛并保护
                    roi_gray = gray[y:y+fh, x:x+fw]
                    eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 5)
                    
                    for (ex, ey, ew, eh) in eyes:
                        eye_x1 = max(0, x + ex - int(ew * 0.5))
                        eye_y1 = max(0, y + ey - int(eh * 0.5))
                        eye_x2 = min(w, x + ex + ew + int(ew * 0.5))
                        eye_y2 = min(h, y + ey + eh + int(eh * 0.5))
                        mask[eye_y1:eye_y2, eye_x1:eye_x2] = 255
                    
                    # 保护嘴巴区域 (人脸下半部中央)
                    mouth_x1 = max(0, x + int(fw * 0.3))
                    mouth_y1 = max(0, y + int(fh * 0.6))
                    mouth_x2 = min(w, x + int(fw * 0.7))
                    mouth_y2 = min(h, y + int(fh * 0.9))
                    mask[mouth_y1:mouth_y2, mouth_x1:mouth_x2] = 255
                    
        except Exception as e:
            print(f"人脸检测跳过: {e}")
        
        return mask
    
    def protect_hair_region(self, image, mask):
        """保护头发区域 - 基于颜色和位置分析"""
        h, w = image.shape[:2]
        
        # 转换到YCrCb空间检测肤色
        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        
        # 肤色范围
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)
        
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)
        
        # 头发通常在图像上部且为深色
        # 检测深色区域 (头发)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        dark_mask = cv2.inRange(gray, 0, 80)
        
        # 只考虑图像上半部分的深色区域作为头发
        top_region = np.zeros_like(dark_mask)
        top_region[0:int(h * 0.5), :] = 255
        hair_candidate = cv2.bitwise_and(dark_mask, top_region)
        
        # 结合非肤色区域和深色区域，且不在中心(中心通常是脸)
        non_skin = cv2.bitwise_not(skin_mask)
        hair_mask = cv2.bitwise_and(hair_candidate, non_skin)
        
        # 形态学处理，连接头发区域
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_CLOSE, kernel)
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_OPEN, kernel)
        
        # 膨胀头发区域以保护更多细节
        hair_mask = cv2.dilate(hair_mask, kernel, iterations=2)
        
        # 合并头发区域到前景掩膜
        mask = np.maximum(mask, hair_mask)
        
        # 保护衣领区域 - 图像中下部的非肤色区域
        collar_region = np.zeros_like(mask)
        collar_y1 = int(h * 0.6)
        collar_y2 = int(h * 0.95)
        collar_x1 = int(w * 0.2)
        collar_x2 = int(w * 0.8)
        
        collar_area = image[collar_y1:collar_y2, collar_x1:collar_x2]
        collar_gray = cv2.cvtColor(collar_area, cv2.COLOR_BGR2GRAY)
        
        # 衣领通常有明显的颜色变化或边缘
        collar_edges = cv2.Canny(collar_gray, 30, 100)
        collar_mask = cv2.dilate(collar_edges, np.ones((5,5), np.uint8), iterations=2)
        
        # 将衣领区域扩展回原图
        collar_full = np.zeros_like(mask)
        collar_full[collar_y1:collar_y2, collar_x1:collar_x2] = collar_mask
        
        mask = np.maximum(mask, collar_full)
        
        return mask
    
    def edge_refinement(self, image, mask):
        """边缘精细化处理 - 改进版本"""
        # 检测边缘
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 30, 100)
        
        # 膨胀边缘区域
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        edge_region = cv2.dilate(edges, kernel, iterations=1)
        
        # 找到边界区域
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boundary_mask = np.zeros_like(mask)
        cv2.drawContours(boundary_mask, contours, -1, 255, thickness=8)
        
        # 合并边缘区域
        refine_region = cv2.bitwise_and(edge_region, boundary_mask)
        
        return refine_region
    
    def create_alpha_mask(self, image, mask):
        """创建带羽化效果的alpha掩膜 - 改进版本"""
        # 首先对掩膜进行形态学平滑
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask_smooth = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask_smooth = cv2.morphologyEx(mask_smooth, cv2.MORPH_OPEN, kernel)
        
        # 距离变换 - 计算每个像素到最近背景的距离
        dist_transform = cv2.distanceTransform(mask_smooth, cv2.DIST_L2, 5)
        dist_transform = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX)
        
        # 创建羽化边缘 - 使用更柔和的模糊
        blur_amount = 3
        mask_blur = cv2.GaussianBlur(mask_smooth, (blur_amount * 2 + 1, blur_amount * 2 + 1), 0)
        
        # 结合距离变换和高斯模糊
        alpha = cv2.addWeighted(mask_blur.astype(np.float32), 0.6, 
                                dist_transform.astype(np.float32), 0.4, 0)
        
        # 归一化
        alpha = cv2.normalize(alpha, None, 0, 255, cv2.NORM_MINMAX)
        alpha = alpha.astype(np.uint8)
        
        # 强制内部为不透明 (距离边缘较远的区域)
        _, sure_fg = cv2.threshold(dist_transform, 20, 255, cv2.THRESH_BINARY)
        alpha = cv2.max(alpha, sure_fg.astype(np.uint8))
        
        # 限制边缘过渡区域，避免生硬过渡
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
        
        return alpha
    
    def segment_background(self, progress_callback=None):
        """执行背景分割主流程 - 改进版本"""
        if self.original_image is None:
            return False
        
        if progress_callback:
            progress_callback(10, "开始处理...")
        
        image = self.original_image.copy()
        h, w = image.shape[:2]
        
        if progress_callback:
            progress_callback(20, "检测背景区域...")
        
        # 创建初始前景掩膜
        fg_mask = self.create_fg_mask(image)
        
        if progress_callback:
            progress_callback(40, "保护人像细节...")
        
        # 保护人脸细节
        fg_mask = self.protect_face_details(image, fg_mask)
        
        # 保护头发和衣领区域
        fg_mask = self.protect_hair_region(image, fg_mask)
        
        if progress_callback:
            progress_callback(55, "边缘精细化处理...")
        
        # 边缘精细化
        refine_region = self.edge_refinement(image, fg_mask)
        
        # 确保边缘区域在前景中
        fg_mask = np.maximum(fg_mask, refine_region)
        
        if progress_callback:
            progress_callback(70, "创建alpha通道...")
        
        # 创建alpha掩膜
        self.alpha_mask = self.create_alpha_mask(image, fg_mask)
        
        if progress_callback:
            progress_callback(85, "优化融合效果...")
        
        # 生成带alpha通道的图像
        b, g, r = cv2.split(image)
        self.processed_image = cv2.merge([b, g, r, self.alpha_mask])
        
        # 保存掩膜
        self.mask = fg_mask
        
        if progress_callback:
            progress_callback(100, "处理完成!")
        
        return True
    
    def apply_background_color(self, color_bgr):
        """应用背景色 (输入为BGR格式，与OpenCV一致)"""
        if self.processed_image is None:
            return None
        
        b, g, r, a = cv2.split(self.processed_image)
        
        # 创建背景图像 (BGR格式)
        bg = np.zeros_like(self.processed_image[:, :, :3])
        bg[:] = color_bgr
        
        # 归一化alpha
        alpha = a.astype(np.float32) / 255.0
        alpha_3ch = cv2.merge([alpha, alpha, alpha])
        
        # 混合 (使用BGR格式)
        fg = cv2.merge([b, g, r]).astype(np.float32)
        result = fg * alpha_3ch + bg.astype(np.float32) * (1 - alpha_3ch)
        result = result.astype(np.uint8)
        
        # 转换为RGB用于显示和PIL处理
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
    """证件照抠图主应用 v3.0"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("证件照智能抠图与换底色工具 v3.0")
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
        self.bg_combo.bind('<<ComboboxSelected>>', lambda e: self.update_preview())
        
        # 自定义颜色按钮
        ttk.Button(center_frame, text="🎨 自定义", command=self.choose_custom_color, width=8).pack(side=tk.LEFT, padx=3)
        
        # 尺寸选择
        ttk.Label(center_frame, text="  尺寸:").pack(side=tk.LEFT, padx=(15, 5))
        size_values = ['原图'] + list(ImageProcessor.PHOTO_SIZES.keys())
        self.size_combo = ttk.Combobox(center_frame, textvariable=self.size_var, 
                                      values=size_values, width=12, state='readonly')
        self.size_combo.pack(side=tk.LEFT, padx=3)
        self.size_combo.bind('<<ComboboxSelected>>', lambda e: self.update_preview())
        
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
        self.processor.brightness = self.brightness_scale.get()
        self.processor.contrast = self.contrast_scale.get()
        self.processor.sharpness = self.sharpness_scale.get()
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
                # 保存到历史
                history_item = {
                    'alpha': self.processor.alpha_mask.copy(),
                    'processed': self.processor.processed_image.copy()
                }
                
                # 如果不是在历史末尾，清除后面的历史
                if self.history_index < len(self.history) - 1:
                    self.history = self.history[:self.history_index + 1]
                
                self.history.append(history_item)
                self.history_index = len(self.history) - 1
                
                self.msg_queue.put({'type': 'done', 'text': '抠图完成！'})
            else:
                self.msg_queue.put({'type': 'done', 'text': '处理失败'})
        except Exception as e:
            self.msg_queue.put({'type': 'done', 'text': f'处理出错: {str(e)}'})
    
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
        # colorchooser返回的是RGB格式，需要转换
        color = colorchooser.askcolor(title="选择背景色", color=(255, 255, 255))
        if color[0]:
            # colorchooser返回RGB格式，转换为BGR格式存储
            rgb = tuple(map(int, color[0]))
            self.custom_bg_color_bgr = (rgb[2], rgb[1], rgb[0])  # RGB -> BGR
            self.bg_color_var.set("自定义")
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
        """撤销操作"""
        if self.history_index > 0:
            self.history_index -= 1
            prev = self.history[self.history_index]
            self.processor.alpha_mask = prev['alpha'].copy()
            self.processor.processed_image = prev['processed'].copy()
            self.is_compare_mode = False
            self.update_preview()
            self.status_var.set(f"已撤销 (历史: {self.history_index + 1}/{len(self.history)})")
        else:
            self.status_var.set("没有可撤销的操作")
            messagebox.showinfo("提示", "没有更多可撤销的操作")
    
    def redo(self):
        """重做操作"""
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            prev = self.history[self.history_index]
            self.processor.alpha_mask = prev['alpha'].copy()
            self.processor.processed_image = prev['processed'].copy()
            self.is_compare_mode = False
            self.update_preview()
            self.status_var.set(f"已重做 (历史: {self.history_index + 1}/{len(self.history)})")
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
