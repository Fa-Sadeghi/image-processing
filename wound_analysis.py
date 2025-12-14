"""
🏥 Wound Analysis System - Complete Version with Depth Filter
=============================================================
Version: 3.0.0 - Therapy-Based + Depth + Skin + Uniformity Filters

✅ فیلتر عمق (نزدیکی به دوربین) - اولویت اول
✅ فیلتر نزدیکی به پوست
✅ فیلتر یکدستی برای زخم
✅ ساختار Therapy-based
✅ therapy_session اختیاری
"""

# ═══════════════════════════════════════════════════════════════════════════
# 📦 IMPORTS
# ═══════════════════════════════════════════════════════════════════════════

import os
import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional, List
import warnings

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers

import segmentation_models_pytorch as smp
from ultralytics import YOLO

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ═══════════════════════════════════════════════════════════════════════════
# ⚙️ CONFIG
# ═══════════════════════════════════════════════════════════════════════════

class Config:
    """تنظیمات سیستم"""
    
    # 📁 مسیر پایه پروژه
    BASE_DIR = Path(__file__).parent.absolute()
    
    # 📦 مسیر مدل‌ها
    BINARY_MODEL_PATH = r"C:\Users\safar\Dropbox\PC\Desktop\img prossing python\FABESKO\masular5model\secend model\models\model_weights_final.weights.h5"
    YOLO_SQUARE_MODEL = r"C:\Users\safar\Dropbox\PC\Desktop\img prossing python\FABESKO\masular5model\secend model\models\square_detector_yolo_obb.pt"
    
    # مدل‌های سگمنتیشن (fine-tuned)
    SKIN_MODEL_PATH = r"C:\Users\safar\Dropbox\PC\Desktop\img prossing python\FABESKO\masular5model\secend model\models\SKIN.pth"
    WOUND_MODEL_PATH = r"C:\Users\safar\Dropbox\PC\Desktop\img prossing python\FABESKO\masular5model\secend model\tiuned model\wound_model_finetuned.pth"
    NECROSIS_MODEL_PATH = r"C:\Users\safar\Dropbox\PC\Desktop\img prossing python\FABESKO\masular5model\secend model\tiuned model\necrosis_slough_model_finetuned.pth"
    BONE_MODEL_PATH = r"C:\Users\safar\Dropbox\PC\Desktop\img prossing python\FABESKO\masular5model\secend model\tiuned model\bone_model_finetuned.pth"
    
    # 📁 پوشه خروجی
    BASE_OUTPUT_DIR = str(BASE_DIR / "therapies")
    
    # 📐 مربع مرجع
    REFERENCE_SQUARE_MM2 = 100
    
    # ═══════════════════════════════════════════════════════════════════════
    # 🎛️ THRESHOLDS
    # ═══════════════════════════════════════════════════════════════════════
    
    THRESHOLDS = {
        'skin': 0.2,
        'wound': 0.1,
        'slough': 0.2,
        'necrosis': 0.3,
        'bone': 0.4,
    }
    
    # ═══════════════════════════════════════════════════════════════════════
    # ⭐ تنظیمات الگوریتم فیلترینگ
    # ═══════════════════════════════════════════════════════════════════════
    
    ALGORITHM = {
        # ⭐ فیلتر عمق (Depth) - اولویت اول
        'use_depth_filter': True,
        'depth_threshold': 0.4,             # 0-1: کمتر = نزدیک‌تر
        'depth_model': 'MiDaS_small',       # MiDaS_small, DPT_Large, DPT_Hybrid
        
        # فیلتر اندازه
        'min_component_size': 100,
        
        # فیلتر نزدیکی به پوست
        'max_distance_to_skin': 50,
        'adaptive_distance': True,
        'distance_per_100px': 5,
        'connectivity': 8,
        
        # فیلتر یکدستی (فقط برای زخم)
        'check_uniformity': True,
        'uniformity_methods': ['std', 'edge', 'entropy'],
        
        # آستانه‌های یکدستی
        'min_color_std': 15,
        'min_edge_density': 0.05,
        'min_entropy': 3.0,
    }
    
    # اندازه تصاویر
    IMG_SIZES = {
        'binary': 224,
        'skin': 512,
        'segment': 320,
    }
    
    # 🎨 رنگ‌ها (BGR)
    COLORS = {
        'wound': (0, 255, 0),               # سبز
        'slough': (0, 255, 255),            # زرد
        'necrosis': (128, 0, 128),          # بنفش
        'bone': (255, 255, 255),            # سفید
        'square': (255, 0, 0),              # آبی
        'skin_boundary': (255, 0, 0),       # آبی
        'rejected': (0, 0, 255),            # قرمز
        'rejected_depth': (128, 128, 128),  # خاکستری
        'rejected_uniform': (0, 165, 255),  # نارنجی
    }
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════════════════════
# 🔧 UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
# 🔧 UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def safe_torch_load(path: str, device: torch.device):
    return torch.load(path, map_location=device, weights_only=False)


def ensure_dir(path) -> str:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return str(path_obj.absolute())


def save_image_safe(image: np.ndarray, path: str) -> bool:
    try:
        parent_dir = Path(path).parent
        ensure_dir(parent_dir)
        path_str = str(Path(path).absolute())
        success = cv2.imwrite(path_str, image)
        if success and os.path.exists(path_str):
            file_size = os.path.getsize(path_str)
            print(f"✅ Image saved: {path_str} ({file_size} bytes)")
            return True
        return False
    except Exception as e:
        print(f"❌ Error saving image: {e}")
        return False


def to_python_native(obj):
    """
    تبدیل تمام numpy types به Python native types
    برای JSON serialization
    """
    if isinstance(obj, dict):
        return {k: to_python_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_python_native(i) for i in obj]
    elif isinstance(obj, tuple):
        return tuple(to_python_native(i) for i in obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, np.str_):
        return str(obj)
    else:
        return obj


# ═══════════════════════════════════════════════════════════════════════════
# 📄 THERAPY HISTORY MANAGER
# ═══════════════════════════════════════════════════════════════════════════

class TherapyHistoryManager:
    
    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        ensure_dir(self.base_dir)
    
    def _get_therapy_dir(self, therapy_id: str) -> Path:
        return self.base_dir / therapy_id
    
    def _get_history_file(self, therapy_id: str) -> Path:
        return self._get_therapy_dir(therapy_id) / "history.json"
    
    def _get_chart_dir(self, therapy_id: str) -> Path:
        return self._get_therapy_dir(therapy_id) / "chart"
    
    def _get_next_image_filename(self, therapy_id: str, has_session: bool) -> str:
        """
        محاسبه نام فایل بعدی
        
        با session:    img_1.png, img_2.png, img_3.png (با underscore)
        بدون session:  img1.png, img2.png, img3.png (بدون underscore)
        """
        therapy_dir = self._get_therapy_dir(therapy_id)
        
        if not therapy_dir.exists():
            if has_session:
                return "img_1.png"
            else:
                return "img1.png"
        
        if has_session:
            # شمارش فایل‌های با underscore: img_*.png
            existing_files = list(therapy_dir.glob("img_*.png"))
            count = len(existing_files)
            return f"img_{count + 1}.png"
        else:
            # شمارش فایل‌های بدون underscore: img[0-9]*.png
            # باید فقط img1.png, img2.png را بشماریم نه img_1.png
            existing_files = [f for f in therapy_dir.glob("img*.png") 
                            if not f.name.startswith("img_")]
            count = len(existing_files)
            return f"img{count + 1}.png"
    
    def load_history(self, therapy_id: str) -> Dict:
        file_path = self._get_history_file(therapy_id)
        if not file_path.exists():
            return {"therapy_id": therapy_id, "sessions": {}}
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return {"therapy_id": therapy_id, "sessions": {}}
    
    def save_entry(self, therapy_id: str, session: Optional[int], areas: Dict, 
                   image_path: str, pixels_per_mm2: float, filter_stats: Dict = None) -> Dict:
        if session is None:
            print("ℹ️ No session provided - skipping history update")
            return self.load_history(therapy_id)
        
        history = self.load_history(therapy_id)
        
        if "sessions" not in history:
            history["sessions"] = {}
        
        session_key = str(session)
        if session_key not in history["sessions"]:
            history["sessions"][session_key] = []
        
        # تبدیل areas به Python native
        areas_native = to_python_native(areas)
        
        new_entry = {
            'entry_index': len(history["sessions"][session_key]) + 1,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'session': int(session),
            'areas': {
                'wound_mm2': float(areas_native['wound']['mm2']),
                'slough_mm2': float(areas_native['slough']['mm2']),
                'necrosis_mm2': float(areas_native['necrosis']['mm2']),
                'bone_mm2': float(areas_native['bone']['mm2']),
                'total_mm2': float(areas_native['total']['mm2'])
            },
            'image_path': str(image_path),
            'pixels_per_mm2': float(pixels_per_mm2)
        }
        
        if filter_stats:
            new_entry['filter_stats'] = {
                'accepted_pixels': int(filter_stats.get('accepted_pixels', 0)),
                'rejected_depth_pixels': int(filter_stats.get('rejected_depth_pixels', 0)),
                'rejected_proximity_pixels': int(filter_stats.get('rejected_pixels', 0)),
                'rejected_uniform_pixels': int(filter_stats.get('rejected_uniform_pixels', 0)),
            }
        
        history["sessions"][session_key].append(new_entry)
        self._save_history(therapy_id, history)
        return history
    
    def _save_history(self, therapy_id: str, history: Dict):
        file_path = self._get_history_file(therapy_id)
        ensure_dir(file_path.parent)
        
        history_native = to_python_native(history)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(history_native, f, ensure_ascii=False, indent=2)
        
        print(f"💾 History saved: {file_path}")
    
    def get_all_sessions_data(self, therapy_id: str) -> List[Dict]:
        history = self.load_history(therapy_id)
        sessions_dict = history.get("sessions", {})
        result = []
        for session_num in sorted(sessions_dict.keys(), key=int):
            entries = sessions_dict[session_num]
            if entries:
                result.append({
                    'session': int(session_num),
                    'data': entries[-1]
                })
        return result
# ═══════════════════════════════════════════════════════════════════════════
# 🌊 DEPTH ESTIMATOR (MiDaS)
# ═══════════════════════════════════════════════════════════════════════════

class DepthEstimator:
    """
    تخمین عمق با MiDaS
    - مقادیر کم = نزدیک به دوربین
    - مقادیر زیاد = دور از دوربین
    """
    
    def __init__(self, model_type="MiDaS_small"):
        print(f"  📥 Loading depth model ({model_type})...")
        
        self.model = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        self.model.eval()
        
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
        
        if model_type == "MiDaS_small":
            self.transform = midas_transforms.small_transform
        else:
            self.transform = midas_transforms.dpt_transform
        
        print("    ✅ Depth model loaded")
    
    def estimate(self, image_rgb: np.ndarray) -> np.ndarray:
        input_batch = self.transform(image_rgb)
        
        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=image_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
        
        depth_map = prediction.cpu().numpy()
        
        # نرمال‌سازی به 0-1
        depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
        
        # معکوس: 0 = نزدیک، 1 = دور
        depth_normalized = 1 - depth_normalized
        
        return depth_normalized
    
    def create_heatmap(self, depth_map: np.ndarray) -> np.ndarray:
        depth_uint8 = (depth_map * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_JET)
        return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    def get_near_mask(self, depth_map: np.ndarray, threshold: float = 0.4) -> np.ndarray:
        return (depth_map <= threshold).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════════════
# 🔍 UNIFORMITY CHECKER
# ═══════════════════════════════════════════════════════════════════════════

class UniformityChecker:
    """تشخیص یکدستی بافت"""
    
    def __init__(self, config=None):
        self.config = config if config else Config.ALGORITHM
    
    def is_uniform(self, image: np.ndarray, mask: np.ndarray, 
                   verbose: bool = False) -> Tuple[bool, dict]:
        
        if not self.config.get('check_uniformity', True):
            return False, {}
        
        methods = self.config.get('uniformity_methods', ['std', 'edge', 'entropy'])
        metrics = {}
        flags = []
        
        # انحراف معیار رنگ
        if 'std' in methods:
            color_std = self._calculate_color_std(image, mask)
            metrics['color_std'] = color_std
            min_std = self.config.get('min_color_std', 15)
            is_uniform_std = color_std < min_std
            flags.append(is_uniform_std)
        
        # تراکم لبه
        if 'edge' in methods:
            edge_density = self._calculate_edge_density(image, mask)
            metrics['edge_density'] = edge_density
            min_edge = self.config.get('min_edge_density', 0.05)
            is_uniform_edge = edge_density < min_edge
            flags.append(is_uniform_edge)
        
        # آنتروپی
        if 'entropy' in methods:
            entropy = self._calculate_entropy(image, mask)
            metrics['entropy'] = entropy
            min_entropy = self.config.get('min_entropy', 3.0)
            is_uniform_entropy = entropy < min_entropy
            flags.append(is_uniform_entropy)
        
        is_uniform = all(flags) if flags else False
        metrics['is_uniform'] = is_uniform
        
        return is_uniform, metrics
    
    def _calculate_color_std(self, image: np.ndarray, mask: np.ndarray) -> float:
        pixels = image[mask > 0]
        if len(pixels) == 0:
            return 0.0
        std_r = np.std(pixels[:, 0])
        std_g = np.std(pixels[:, 1])
        std_b = np.std(pixels[:, 2])
        return float((std_r + std_g + std_b) / 3)
    
    def _calculate_edge_density(self, image: np.ndarray, mask: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edges_in_region = edges & (mask > 0).astype(np.uint8) * 255
        num_edge_pixels = np.sum(edges_in_region > 0)
        num_total_pixels = np.sum(mask > 0)
        if num_total_pixels == 0:
            return 0.0
        return float(num_edge_pixels / num_total_pixels)
    
    def _calculate_entropy(self, image: np.ndarray, mask: np.ndarray) -> float:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        pixels = gray[mask > 0]
        if len(pixels) == 0:
            return 0.0
        hist, _ = np.histogram(pixels, bins=256, range=(0, 256))
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        return float(-np.sum(hist * np.log2(hist)))


# ═══════════════════════════════════════════════════════════════════════════
# 🎯 MULTI-STAGE FILTER
# ═══════════════════════════════════════════════════════════════════════════

class MultiStageFilter:
    """
    فیلتر چند مرحله‌ای:
    1. فیلتر عمق (نزدیکی به دوربین)
    2. فیلتر نزدیکی به پوست
    3. فیلتر یکدستی (فقط برای زخم)
    """
    
    def __init__(self, config=None):
        self.config = config if config else Config.ALGORITHM
        self.uniformity_checker = UniformityChecker(config)
        self.stats = {}
        self.distance_map = None
    
    def filter_tissues(self, 
                      tissue_mask: np.ndarray, 
                      skin_mask: np.ndarray,
                      original_image: np.ndarray,
                      depth_map: Optional[np.ndarray] = None,
                      verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
        """
        فیلتر چند مرحله‌ای
        
        Returns:
            accepted_mask, rejected_mask, rejected_uniform_mask, rejected_depth_mask, stats
        """
        
        h, w = tissue_mask.shape
        
        accepted_mask = np.zeros_like(tissue_mask)
        rejected_mask = np.zeros_like(tissue_mask)
        rejected_uniform_mask = np.zeros_like(tissue_mask)
        rejected_depth_mask = np.zeros_like(tissue_mask)
        
        self.stats = {
            'total_components': 0,
            'accepted_components': 0,
            'rejected_components': 0,
            'rejected_uniform': 0,
            'rejected_depth': 0,
            'accepted_pixels': 0,
            'rejected_pixels': 0,
            'rejected_uniform_pixels': 0,
            'rejected_depth_pixels': 0,
            'by_class': {},
            'skin_detected': True,
            'depth_used': depth_map is not None,
        }
        
        # چک پوست
        skin_pixels = np.sum(skin_mask > 0)
        has_skin = skin_pixels > 0
        self.stats['skin_detected'] = has_skin
        
        if verbose:
            if has_skin:
                skin_percent = (skin_pixels / skin_mask.size) * 100
                print(f"\n  ✅ Skin detected: {skin_pixels} pixels ({skin_percent:.1f}%)")
            else:
                print(f"\n  ⚠️  NO SKIN DETECTED - skipping proximity filter")
        
        # ماسک عمق
        use_depth = self.config.get('use_depth_filter', True) and depth_map is not None
        
        if use_depth:
            depth_threshold = self.config.get('depth_threshold', 0.4)
            near_mask = (depth_map <= depth_threshold).astype(np.uint8)
            if verbose:
                near_pixels = np.sum(near_mask)
                near_percent = (near_pixels / near_mask.size) * 100
                print(f"  🌊 Depth filter: threshold={depth_threshold:.2f}, near={near_percent:.1f}%")
        else:
            near_mask = np.ones((h, w), dtype=np.uint8)
        
        # Distance map
        if has_skin:
            skin_inverse = (skin_mask == 0).astype(np.uint8)
            self.distance_map = cv2.distanceTransform(skin_inverse, cv2.DIST_L2, 5)
            max_distance = self.config.get('max_distance_to_skin', 50)
        else:
            self.distance_map = None
            max_distance = None
        
        check_uniformity = self.config.get('check_uniformity', True)
        
        # پردازش هر کلاس
        class_names = {1: 'wound', 2: 'slough', 3: 'necrosis', 4: 'bone'}
        
        for class_id, class_name in class_names.items():
            
            class_binary = (tissue_mask == class_id).astype(np.uint8)
            if np.sum(class_binary) == 0:
                continue
            
            if verbose:
                print(f"\n  🔬 Processing {class_name.upper()}...")
            
            num_labels, labels, stats_cv, centroids = cv2.connectedComponentsWithStats(
                class_binary, connectivity=8
            )
            
            class_stats = {
                'accepted': 0, 'rejected': 0, 'rejected_uniform': 0, 'rejected_depth': 0,
                'accepted_pixels': 0, 'rejected_pixels': 0, 
                'rejected_uniform_pixels': 0, 'rejected_depth_pixels': 0
            }
            
            for label_id in range(1, num_labels):
                
                component = (labels == label_id)
                component_size = np.sum(component)
                self.stats['total_components'] += 1
                
                # فیلتر 1: اندازه
                min_size = self.config.get('min_component_size', 100)
                if component_size < min_size:
                    rejected_mask[component] = class_id
                    class_stats['rejected'] += 1
                    class_stats['rejected_pixels'] += component_size
                    continue
                
                # فیلتر 2: عمق
                if use_depth:
                    overlap = component & (near_mask > 0)
                    overlap_ratio = np.sum(overlap) / component_size
                    
                    if overlap_ratio < 0.3:
                        rejected_depth_mask[component] = class_id
                        class_stats['rejected_depth'] += 1
                        class_stats['rejected_depth_pixels'] += component_size
                        self.stats['rejected_depth'] += 1
                        self.stats['rejected_depth_pixels'] += component_size
                        
                        if verbose:
                            print(f"      ✗ Component #{label_id}: {overlap_ratio*100:.1f}% near → REJECTED (depth)")
                        continue
                
                # فیلتر 3: نزدیکی به پوست
                if has_skin:
                    adaptive = self.config.get('adaptive_distance', True)
                    if adaptive:
                        distance_per_100 = self.config.get('distance_per_100px', 5)
                        extra_distance = (component_size / 100) * distance_per_100
                        threshold = max_distance + extra_distance
                    else:
                        threshold = max_distance
                    
                    component_distances = self.distance_map[component]
                    min_dist = float(np.min(component_distances))
                    
                    if min_dist > threshold:
                        rejected_mask[component] = class_id
                        class_stats['rejected'] += 1
                        class_stats['rejected_pixels'] += component_size
                        self.stats['rejected_components'] += 1
                        self.stats['rejected_pixels'] += component_size
                        
                        if verbose:
                            print(f"      ✗ Component #{label_id}: dist={min_dist:.1f}px > {threshold:.1f}px → REJECTED (skin)")
                        continue
                
                # فیلتر 4: یکدستی (فقط زخم)
                if class_name == 'wound' and check_uniformity:
                    component_mask = component.astype(np.uint8)
                    is_uniform, _ = self.uniformity_checker.is_uniform(original_image, component_mask)
                    
                    if is_uniform:
                        rejected_uniform_mask[component] = class_id
                        class_stats['rejected_uniform'] += 1
                        class_stats['rejected_uniform_pixels'] += component_size
                        self.stats['rejected_uniform'] += 1
                        self.stats['rejected_uniform_pixels'] += component_size
                        
                        if verbose:
                            print(f"      ✗ Component #{label_id}: UNIFORM → REJECTED")
                        continue
                
                # قبول
                accepted_mask[component] = class_id
                class_stats['accepted'] += 1
                class_stats['accepted_pixels'] += component_size
                self.stats['accepted_components'] += 1
                self.stats['accepted_pixels'] += component_size
                
                if verbose:
                    print(f"      ✓ Component #{label_id}: {component_size}px → ACCEPTED")
            
            self.stats['by_class'][class_name] = class_stats
        
        # خلاصه
        if verbose:
            print(f"\n  📊 SUMMARY:")
            print(f"    ✅ Accepted: {self.stats['accepted_components']} ({self.stats['accepted_pixels']}px)")
            if use_depth:
                print(f"    ⚫ Rejected (depth): {self.stats['rejected_depth']} ({self.stats['rejected_depth_pixels']}px)")
            if has_skin:
                print(f"    ❌ Rejected (proximity): {self.stats['rejected_components']} ({self.stats['rejected_pixels']}px)")
            print(f"    🔶 Rejected (uniform): {self.stats['rejected_uniform']} ({self.stats['rejected_uniform_pixels']}px)")
        
        return accepted_mask, rejected_mask, rejected_uniform_mask, rejected_depth_mask, self.stats
    
    def get_proximity_zone_mask(self, skin_mask: np.ndarray) -> np.ndarray:
        max_distance = self.config.get('max_distance_to_skin', 50)
        skin_inverse = (skin_mask == 0).astype(np.uint8)
        distance_map = cv2.distanceTransform(skin_inverse, cv2.DIST_L2, 5)
        return (distance_map <= max_distance).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════════════
# 🔴 BINARY WOUND DETECTOR
# ═══════════════════════════════════════════════════════════════════════════

class BinaryWoundDetector:
    
    def __init__(self):
        base_model = MobileNetV2(
            input_shape=(Config.IMG_SIZES['binary'], Config.IMG_SIZES['binary'], 3),
            include_top=False, 
            weights='imagenet'
        )
        base_model.trainable = False
        
        self.model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001)),
            layers.Dense(1, activation='sigmoid')
        ])
        self.model.build((None, Config.IMG_SIZES['binary'], Config.IMG_SIZES['binary'], 3))
        self.model.load_weights(Config.BINARY_MODEL_PATH)
    
    def predict(self, image: np.ndarray) -> Tuple[bool, float]:
        img = cv2.resize(image, (Config.IMG_SIZES['binary'], Config.IMG_SIZES['binary']))
        img = np.expand_dims(img.astype('float32') / 255.0, axis=0)
        score = self.model.predict(img, verbose=0)[0][0]
        is_wound = score > 0.8
        return is_wound, float((score if is_wound else 1 - score) * 100)


# ═══════════════════════════════════════════════════════════════════════════
# 📐 SQUARE DETECTOR
# ═══════════════════════════════════════════════════════════════════════════

class QuadrilateralDetector:
    
    def __init__(self):
        self.min_area = 500
        self.max_area = 500000
    
    def detect_all_quads(self, image: np.ndarray) -> List[Dict]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edged = cv2.Canny(blurred, 50, 150)
        adaptive = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        combined = cv2.bitwise_or(edged, adaptive)
        kernel = np.ones((3, 3), np.uint8)
        combined = cv2.dilate(combined, kernel, iterations=1)
        combined = cv2.erode(combined, kernel, iterations=1)
        
        contours, _ = cv2.findContours(combined, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        quads = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > self.max_area:
                continue
            
            perimeter = cv2.arcLength(contour, True)
            epsilon = 0.02 * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            num_vertices = len(approx)
            
            if num_vertices == 4:
                corners = approx.reshape(4, 2)
                score = 100
            elif 5 <= num_vertices <= 8:
                rect = cv2.minAreaRect(contour)
                corners = cv2.boxPoints(rect)
                score = 80
            else:
                continue
            
            x, y, w, h = cv2.boundingRect(corners.astype(np.int32))
            aspect_ratio = float(w) / h if h > 0 else 0
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            score += solidity * 10
            if 0.8 <= aspect_ratio <= 1.2:
                score += 20
            
            corners = self._order_points(corners)
            quads.append({'corners': corners, 'area': area, 'score': score})
        
        quads.sort(key=lambda x: x['score'], reverse=True)
        return quads
    
    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        pts = np.array(pts, dtype=np.float32)
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect


class YOLOSquareDetector:
    
    def __init__(self):
        self.device = Config.DEVICE
        self.yolo_model = YOLO(Config.YOLO_SQUARE_MODEL)
        self.cv_detector = QuadrilateralDetector()
    
    def _calculate_similarity(self, corners1: np.ndarray, corners2: np.ndarray) -> float:
        center1 = corners1.mean(axis=0)
        center2 = corners2.mean(axis=0)
        distance = np.linalg.norm(center1 - center2)
        area1 = cv2.contourArea(corners1.astype(np.int32))
        area2 = cv2.contourArea(corners2.astype(np.int32))
        area_ratio = min(area1, area2) / max(area1, area2) if max(area1, area2) > 0 else 0
        distance_score = 1 / (1 + distance / 100)
        return distance_score * 0.5 + area_ratio * 0.5
    
    def detect(self, image: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        cv_quads = self.cv_detector.detect_all_quads(image)
        results = self.yolo_model.predict(source=image, conf=0.15, device=self.device, verbose=False)
        result = results[0]
        
        if result.obb is not None and len(result.obb) > 0:
            yolo_corners = result.obb[0].xyxyxyxy.cpu().numpy()[0].astype(np.float32)
            
            if cv_quads:
                best_score = 0
                best_match = None
                for quad in cv_quads:
                    score = self._calculate_similarity(yolo_corners, quad['corners'])
                    if score > best_score and score >= 0.4:
                        best_score = score
                        best_match = quad
                corners = best_match['corners'] if best_match else yolo_corners
            else:
                corners = yolo_corners
        elif cv_quads:
            corners = cv_quads[0]['corners']
        else:
            return None, 100
        
        area = cv2.contourArea(corners.astype(np.int32))
        if area < 50:
            return None, 100
        
        pixels_per_mm2 = area / Config.REFERENCE_SQUARE_MM2
        return corners.astype(np.int32), pixels_per_mm2


# ═══════════════════════════════════════════════════════════════════════════
# 🆕 SKIN SEGMENTATION
# ═══════════════════════════════════════════════════════════════════════════

class SkinSegmentation:
    """تشخیص پوست"""
    
    def __init__(self, model_path: str):
        print("  📥 Loading skin model...")
        self.device = Config.DEVICE
        self.threshold = Config.THRESHOLDS['skin']
        
        self.model = smp.DeepLabV3Plus(
            encoder_name='resnet50',
            encoder_weights=None,
            in_channels=3,
            classes=2,
            activation=None,
        ).to(self.device)
        
        checkpoint = safe_torch_load(model_path, self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        print("    ✅ Skin model loaded")
    
    def predict(self, image: np.ndarray) -> np.ndarray:
        h_orig, w_orig = image.shape[:2]
        img_size = Config.IMG_SIZES['skin']
        
        img = cv2.resize(image, (img_size, img_size))
        img = img.astype(np.float32) / 255.0
        img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        
        with torch.no_grad():
            output = self.model(tensor)
            probs = F.softmax(output, dim=1)
            skin_prob = probs[0, 1].cpu().numpy()
            skin_mask = (skin_prob >= self.threshold).astype(np.uint8)
        
        skin_mask = cv2.resize(skin_mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        
        return skin_mask


# ═══════════════════════════════════════════════════════════════════════════
# 🧠 TISSUE SEGMENTATION
# ═══════════════════════════════════════════════════════════════════════════

class TissueSegmentation:
    """پیش‌بینی بافت‌ها"""
    
    def __init__(self, wound_path: str, necrosis_path: str, bone_path: str):
        print("  📥 Loading tissue models...")
        self.device = Config.DEVICE
        
        self.wound_model = self._load_model(wound_path)
        self.necrosis_model = self._load_model(necrosis_path)
        self.bone_model = self._load_model(bone_path)
        
        print("    ✅ All tissue models loaded")
    
    def _load_model(self, path: str):
        ckpt = safe_torch_load(path, self.device)
        
        model = smp.UnetPlusPlus(
            encoder_name=ckpt['encoder'],
            encoder_weights=None,
            in_channels=3,
            classes=ckpt['num_classes'],
            activation=None,
            decoder_attention_type='scse'
        )
        
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(self.device).eval()
        return model
    
    def predict(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        img_size = Config.IMG_SIZES['segment']
        
        img = cv2.resize(image, (img_size, img_size))
        img = img.astype(np.float32) / 255.0
        img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        
        with torch.no_grad():
            wound_prob = torch.softmax(self.wound_model(tensor), dim=1)[0, 1].cpu().numpy()
            nec_out = torch.softmax(self.necrosis_model(tensor), dim=1)[0]
            slough_prob = nec_out[1].cpu().numpy()
            necrosis_prob = nec_out[2].cpu().numpy()
            bone_prob = torch.softmax(self.bone_model(tensor), dim=1)[0, 1].cpu().numpy()
        
        wound_prob = cv2.resize(wound_prob, (w, h))
        slough_prob = cv2.resize(slough_prob, (w, h))
        necrosis_prob = cv2.resize(necrosis_prob, (w, h))
        bone_prob = cv2.resize(bone_prob, (w, h))
        
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[wound_prob >= Config.THRESHOLDS['wound']] = 1
        mask[slough_prob >= Config.THRESHOLDS['slough']] = 2
        mask[necrosis_prob >= Config.THRESHOLDS['necrosis']] = 3
        mask[bone_prob >= Config.THRESHOLDS['bone']] = 4
        
        return mask


# ═══════════════════════════════════════════════════════════════════════════
# 📊 CHART GENERATOR
# ═══════════════════════════════════════════════════════════════════════════

class ChartGenerator:
    
    @staticmethod
    def create_therapy_chart(sessions_data: List[Dict], therapy_id: str, 
                            save_path: str) -> bool:
        if len(sessions_data) < 2:
            return False
        
        try:
            session_nums = [s['session'] for s in sessions_data]
            wound = [s['data']['areas']['wound_mm2'] for s in sessions_data]
            slough = [s['data']['areas']['slough_mm2'] for s in sessions_data]
            necrosis = [s['data']['areas']['necrosis_mm2'] for s in sessions_data]
            bone = [s['data']['areas']['bone_mm2'] for s in sessions_data]
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(f'Therapy Progress - {therapy_id}', fontsize=14, fontweight='bold')
            
            charts = [
                (axes[0, 0], wound, 'Granulation Tissue', '#2ecc71'),
                (axes[0, 1], slough, 'Slough', '#f1c40f'),
                (axes[1, 0], necrosis, 'Necrosis', '#9b59b6'),
                (axes[1, 1], bone, 'Exposed Bone', '#95a5a6'),
            ]
            
            for ax, data, title, color in charts:
                ax.plot(session_nums, data, 'o-', color=color, linewidth=2.5, 
                       markersize=10, markerfacecolor='white', markeredgewidth=2)
                ax.fill_between(session_nums, data, alpha=0.3, color=color)
                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.set_xlabel('Session Number', fontsize=10)
                ax.set_ylabel('Area (mm²)', fontsize=10)
                ax.grid(True, alpha=0.3, linestyle='--')
                ax.set_xticks(session_nums)
                
                for s, v in zip(session_nums, data):
                    ax.annotate(f'{v:.1f}', (s, v), textcoords="offset points",
                               xytext=(0, 10), ha='center', fontsize=9, fontweight='bold')
                
                if len(data) > 1 and data[0] > 0:
                    change = ((data[-1] - data[0]) / data[0]) * 100
                    symbol = '↓' if change < 0 else '↑'
                    color_text = '#27ae60' if change < 0 else '#e74c3c'
                    ax.text(0.95, 0.95, f'{symbol} {abs(change):.1f}%', 
                           transform=ax.transAxes, fontsize=12, color=color_text, 
                           fontweight='bold', va='top', ha='right',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                                    edgecolor=color_text, alpha=0.9))
            
            plt.tight_layout()
            plt.savefig(str(Path(save_path).absolute()), dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            
            if os.path.exists(save_path):
                print(f"📊 Therapy chart saved: {save_path}")
                return True
            return False
            
        except Exception as e:
            print(f"❌ Error creating chart: {e}")
            plt.close()
            return False


# ═══════════════════════════════════════════════════════════════════════════
# 🎨 RESULT VISUALIZER
# ═══════════════════════════════════════════════════════════════════════════

class ResultVisualizer:
    
    @staticmethod
    def draw_result(image: np.ndarray, 
                   accepted_mask: np.ndarray,
                   square_contour: Optional[np.ndarray],
                   areas: Dict, 
                   therapy_id: str, 
                   session: Optional[int],
                   filter_stats: Dict) -> np.ndarray:
        """تصویر نهایی با پنل اطلاعات"""
        
        result = image.copy()
        
        # رسم مربع مرجع
        if square_contour is not None:
            cv2.drawContours(result, [square_contour], -1, Config.COLORS['square'], 2)
            M = cv2.moments(square_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(result, "Ref 100mm2", (cx - 45, cy), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # رسم بافت‌ها
        for class_id, name in [(1, 'wound'), (2, 'slough'), (3, 'necrosis'), (4, 'bone')]:
            binary = (accepted_mask == class_id).astype(np.uint8) * 255
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                if cv2.contourArea(cnt) >= 50:
                    cv2.drawContours(result, [cnt], -1, Config.COLORS[name], 2)
                    overlay = result.copy()
                    cv2.drawContours(overlay, [cnt], -1, Config.COLORS[name], -1)
                    result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)
        
        # پنل اطلاعات
        h, w = result.shape[:2]
        panel_height = 160
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        # عنوان
        y = 25
        if session is not None:
            title = f"Therapy: {therapy_id} | Session: {session}"
        else:
            title = f"Therapy: {therapy_id}"
        cv2.putText(panel, title, (10, y), font, 0.7, (255, 255, 255), 2)
        
        # فیلترها
        y = 50
        filters_text = "Filters: "
        if filter_stats.get('depth_used'):
            filters_text += "DEPTH + "
        if filter_stats.get('skin_detected'):
            filters_text += "PROXIMITY + "
        filters_text += "UNIFORMITY"
        cv2.putText(panel, filters_text, (10, y), font, 0.5, (0, 255, 255), 1)
        
        # آمار فیلتر
        y = 75
        accepted_px = filter_stats.get('accepted_pixels', 0)
        cv2.putText(panel, f"Accepted: {accepted_px}px", (10, y), font, 0.5, (0, 255, 0), 1)
        
        y = 95
        rejections = []
        if filter_stats.get('rejected_depth_pixels', 0) > 0:
            rejections.append(f"Depth: {filter_stats['rejected_depth_pixels']}px")
        if filter_stats.get('rejected_pixels', 0) > 0:
            rejections.append(f"Proximity: {filter_stats['rejected_pixels']}px")
        if filter_stats.get('rejected_uniform_pixels', 0) > 0:
            rejections.append(f"Uniform: {filter_stats['rejected_uniform_pixels']}px")
        
        if rejections:
            rej_text = "Rejected: " + " | ".join(rejections)
            cv2.putText(panel, rej_text, (10, y), font, 0.45, (255, 100, 100), 1)
        
        # مساحت‌ها
        y = 125
        x = 10
        for name in ['wound', 'slough', 'necrosis', 'bone']:
            mm2 = areas[name]['mm2']
            if mm2 > 0:
                cv2.circle(panel, (x, y), 8, Config.COLORS[name], -1)
                cv2.putText(panel, f"{name}: {mm2:.2f}mm2", (x + 15, y + 5), 
                           font, 0.45, (255, 255, 255), 1)
                x += 160
        
        # مجموع
        y = 150
        total = areas['total']['mm2']
        cv2.putText(panel, f"TOTAL: {total:.2f} mm2", (10, y), font, 0.6, (0, 255, 255), 2)
        
        # ترکیب
        result = np.vstack([panel, result])
        return result


# ═══════════════════════════════════════════════════════════════════════════
# 🏥 MAIN WOUND ANALYSIS SYSTEM
# ═══════════════════════════════════════════════════════════════════════════

class WoundAnalysisSystem:
    
    def __init__(self):
        print("\n" + "=" * 80)
        print("🏥 WOUND ANALYSIS SYSTEM - VERSION 3.0 (WITH DEPTH)")
        print("=" * 80 + "\n")
        
        # مسیر پایه
        self.base_output = Path(Config.BASE_OUTPUT_DIR).absolute()
        ensure_dir(self.base_output)
        
        print(f"📂 Therapies directory: {self.base_output}\n")
        
        # تنظیمات
        print(f"⚙️  Configuration:")
        print(f"   • Use depth filter: {Config.ALGORITHM['use_depth_filter']}")
        print(f"   • Depth threshold: {Config.ALGORITHM['depth_threshold']}")
        print(f"   • Max distance to skin: {Config.ALGORITHM['max_distance_to_skin']}px")
        print(f"   • Check uniformity: {Config.ALGORITHM['check_uniformity']}")
        print()
        
        # بارگذاری مدل‌ها
        print("🔄 Loading models...")
        
        # Binary detector
        self.binary_detector = BinaryWoundDetector()
        print("  ✅ Binary detector loaded")
        
        # Square detector
        self.square_detector = YOLOSquareDetector()
        print("  ✅ Square detector loaded")
        
        # Depth estimator
        if Config.ALGORITHM.get('use_depth_filter', True):
            model_type = Config.ALGORITHM.get('depth_model', 'MiDaS_small')
            self.depth_estimator = DepthEstimator(model_type)
        else:
            self.depth_estimator = None
        
        # Skin segmentation
        self.skin_model = SkinSegmentation(Config.SKIN_MODEL_PATH)
        
        # Tissue segmentation
        self.tissue_model = TissueSegmentation(
            Config.WOUND_MODEL_PATH,
            Config.NECROSIS_MODEL_PATH,
            Config.BONE_MODEL_PATH
        )
        
        # Multi-stage filter
        self.multi_filter = MultiStageFilter(Config.ALGORITHM)
        
        # History manager
        self.history_manager = TherapyHistoryManager(str(self.base_output))
        
        print("\n✅ All models loaded successfully!\n")
    
    def _validate_input(self, data: Dict) -> Tuple[bool, str]:
        required_fields = ['image', 'therapy']
        
        for field in required_fields:
            if field not in data:
                return False, f"Missing required field: '{field}'"
            if data[field] is None or str(data[field]).strip() == '':
                return False, f"Field '{field}' cannot be empty"
        
        if 'therapy_session' in data and data['therapy_session'] is not None:
            try:
                session = int(data['therapy_session'])
                if session < 1:
                    return False, "Field 'therapy_session' must be a positive integer"
            except ValueError:
                return False, "Field 'therapy_session' must be a valid integer"
        
        return True, ""
    
    def _calculate_areas(self, mask: np.ndarray, pixels_per_mm2: float) -> Dict:
        ppm = pixels_per_mm2 if pixels_per_mm2 > 0 else 100
        areas = {}
        total = 0
        
        for cid, name in [(1, 'wound'), (2, 'slough'), (3, 'necrosis'), (4, 'bone')]:
            px = int(np.sum(mask == cid))
            mm2 = round(px / ppm, 2)
            areas[name] = {'pixels': px, 'mm2': mm2}
            total += px
        
        areas['total'] = {'pixels': total, 'mm2': round(total / ppm, 2)}
        return areas
    
    def analyze(self, json_input: str) -> Dict:
        try:
            print("\n" + "="*70)
            print("🔬 Starting wound analysis...")
            print("="*70)
            
            # 1️⃣ خواندن JSON
            if os.path.exists(json_input):
                with open(json_input, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                print(f"✅ JSON file loaded: {json_input}")
            else:
                data = json.loads(json_input)
                print("✅ JSON string parsed")
            
            # 2️⃣ اعتبارسنجی
            is_valid, error_msg = self._validate_input(data)
            if not is_valid:
                return {
                    "code": 400,
                    "image_path": data.get('image', 'unknown'),
                    "error_message": error_msg
                }
            
            image_path = str(data['image']).strip()
            therapy_id = str(data['therapy']).strip()
            
            session = None
            if 'therapy_session' in data and data['therapy_session'] is not None:
                try:
                    session = int(data['therapy_session'])
                except:
                    session = None
            
            if session is not None:
                print(f"📋 Therapy: {therapy_id}, Session: {session}")
            else:
                print(f"📋 Therapy: {therapy_id} (no session)")
            
            # 3️⃣ بررسی فایل
            if not os.path.exists(image_path):
                return {
                    "code": 400,
                    "image_path": image_path,
                    "error_message": f"Image file not found at path: {image_path}"
                }
            
            image = cv2.imread(image_path)
            if image is None:
                return {
                    "code": 400,
                    "image_path": image_path,
                    "error_message": "Failed to read image file."
                }
            
            print(f"✅ Image loaded: {image.shape}")
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 4️⃣ تشخیص باینری
            print("\n📌 Step 1: Binary wound detection...")
            is_wound, confidence = self.binary_detector.predict(image_rgb)
            
            if not is_wound:
                return {
                    "code": 400,
                    "image_path": image_path,
                    "error_message": f"This image does not contain a wound. Confidence: {confidence:.2f}%"
                }
            
            print(f"  ✅ Wound detected (confidence: {confidence:.2f}%)")
            
            # 5️⃣ تشخیص مربع مرجع
            print("\n📌 Step 2: Detecting reference square...")
            square_contour, pixels_per_mm2 = self.square_detector.detect(image_rgb)
            
            square_area_pixels = 0
            if square_contour is not None:
                square_area_pixels = int(cv2.contourArea(square_contour))
                print(f"  ✅ Reference square found: {square_area_pixels} pixels")
            else:
                print("  ⚠️ Reference square not found, using default calibration")
            
            # 6️⃣ تخمین عمق
            depth_map = None
            if self.depth_estimator:
                print("\n📌 Step 3: Estimating DEPTH...")
                depth_map = self.depth_estimator.estimate(image_rgb)
                near_pixels = np.sum(depth_map <= Config.ALGORITHM['depth_threshold'])
                print(f"  ✅ Depth map computed (near: {near_pixels} pixels)")
            
            # 7️⃣ تشخیص پوست
            print("\n📌 Step 4: Detecting SKIN...")
            skin_mask = self.skin_model.predict(image_rgb)
            skin_pixels = np.sum(skin_mask > 0)
            skin_percent = (skin_pixels / skin_mask.size) * 100
            print(f"  ✅ Skin: {skin_pixels} pixels ({skin_percent:.1f}%)")
            
            # 8️⃣ سگمنتیشن بافت‌ها
            print("\n📌 Step 5: Predicting TISSUES...")
            tissue_mask = self.tissue_model.predict(image_rgb)
            total_tissue = np.sum(tissue_mask > 0)
            print(f"  ✅ Total tissue: {total_tissue} pixels")
            
            # 9️⃣ فیلتر چند مرحله‌ای
            print("\n📌 Step 6: Multi-stage filtering...")
            accepted_mask, rejected_mask, rejected_uniform_mask, rejected_depth_mask, filter_stats = \
                self.multi_filter.filter_tissues(
                    tissue_mask, skin_mask, image_rgb, depth_map, verbose=True
                )
            
            # 🔟 محاسبه مساحت (فقط از accepted)
            areas = self._calculate_areas(accepted_mask, pixels_per_mm2)
            print(f"\n📏 Final wound area: {areas['total']['mm2']:.2f} mm²")
            
            # 1️⃣1️⃣ رسم نتیجه
            print("\n🎨 Drawing results...")
            result_image = ResultVisualizer.draw_result(
                image_rgb, accepted_mask, square_contour, 
                areas, therapy_id, session, filter_stats
            )
            
                        # 1️⃣2️⃣ ذخیره تصویر
            # همه عکس‌ها در پوشه therapy ذخیره می‌شوند
            has_session = session is not None
            filename = self.history_manager._get_next_image_filename(therapy_id, has_session)
            
            # همیشه در پوشه therapy
            therapy_dir = self.history_manager._get_therapy_dir(therapy_id)
            result_path = therapy_dir / filename
            
            result_path_str = str(result_path.absolute())
            
            print(f"💾 Saving result image to: {result_path_str}")
            
            result_image_bgr = cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR)
            
            if not save_image_safe(result_image_bgr, result_path_str):
                return {
                    "code": 400,
                    "image_path": image_path,
                    "error_message": f"Failed to save output image to: {result_path_str}"
                }
            
            # 1️⃣3️⃣ ذخیره تاریخچه
            if session is not None:
                print("💾 Saving history...")
                self.history_manager.save_entry(
                    therapy_id, session, areas, result_path_str, pixels_per_mm2, filter_stats
                )
            else:
                print("ℹ️ No session - skipping history")
            
            # 1️⃣4️⃣ تولید نمودار
            chart_path = None
            if session is not None:
                sessions_data = self.history_manager.get_all_sessions_data(therapy_id)
                
                if len(sessions_data) >= 2:
                    print(f"📊 Creating therapy chart ({len(sessions_data)} sessions)...")
                    chart_dir = self.history_manager._get_chart_dir(therapy_id)
                    ensure_dir(chart_dir)
                    
                    chart_file = chart_dir / "therapy_progress.png"
                    if ChartGenerator.create_therapy_chart(
                        sessions_data, therapy_id, str(chart_file.absolute())
                    ):
                        chart_path = str(chart_file.absolute())
            
            # 1️⃣5️⃣ توضیحات
            if session is not None:
                description = (
                    f"Wound analysis completed for Therapy {therapy_id}, Session {session}. "
                    f"Total: {areas['total']['mm2']:.2f} mm². "
                    f"Filters: Depth={filter_stats.get('depth_used', False)}, "
                    f"Skin={filter_stats.get('skin_detected', True)}. "
                    f"Accepted: {filter_stats.get('accepted_pixels', 0)}px, "
                    f"Rejected: {filter_stats.get('rejected_depth_pixels', 0) + filter_stats.get('rejected_pixels', 0) + filter_stats.get('rejected_uniform_pixels', 0)}px."
                )
            else:
                description = (
                    f"Wound analysis completed for Therapy {therapy_id}. "
                    f"Total: {areas['total']['mm2']:.2f} mm²."
                )
            
                        # 1️⃣6️⃣ خروجی
            result = {
                "code": 200,
                "output_image_path": result_path_str,
                "description": description,
                "areas": {
                    "wound_granulation_mm2": float(areas['wound']['mm2']),
                    "slough_mm2": float(areas['slough']['mm2']),
                    "necrosis_mm2": float(areas['necrosis']['mm2']),
                    "bone_mm2": float(areas['bone']['mm2']),
                    "total_wound_area_mm2": float(areas['total']['mm2'])
                },
                "reference_square": {
                    "area_pixels": int(square_area_pixels),
                    "area_mm2": int(Config.REFERENCE_SQUARE_MM2),
                    "pixels_per_mm2": round(float(pixels_per_mm2), 2)
                },
                "filter_stats": {
                    "depth_used": bool(filter_stats.get('depth_used', False)),
                    "skin_detected": bool(filter_stats.get('skin_detected', True)),
                    "accepted_pixels": int(filter_stats.get('accepted_pixels', 0)),
                    "rejected_depth_pixels": int(filter_stats.get('rejected_depth_pixels', 0)),
                    "rejected_proximity_pixels": int(filter_stats.get('rejected_pixels', 0)),
                    "rejected_uniform_pixels": int(filter_stats.get('rejected_uniform_pixels', 0)),
                }
            }
            
            if chart_path:
                result["therapy_chart_path"] = str(chart_path)
            
            print("\n✅ Analysis completed successfully!")
            print("="*70 + "\n")
            
            return result
            
        except json.JSONDecodeError as e:
            return {
                "code": 400,
                "image_path": "unknown",
                "error_message": f"Invalid JSON format: {str(e)}"
            }
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {
                "code": 400,
                "image_path": data.get('image', 'unknown') if 'data' in dir() else 'unknown',
                "error_message": f"Processing error: {str(e)}"
            }


# ═══════════════════════════════════════════════════════════════════════════
# 🚀 MAIN FUNCTION - PUBLIC API
# ═══════════════════════════════════════════════════════════════════════════

_system_instance = None


def analyze_wound(json_input: str) -> Dict:
    """
    🏥 تابع اصلی تحلیل زخم
    
    Args:
        json_input: مسیر فایل JSON یا رشته JSON
        
    Returns:
        Dict با کد 200 (موفق) یا 400 (خطا)
    """
    global _system_instance
    
    if _system_instance is None:
        _system_instance = WoundAnalysisSystem()
    
    return _system_instance.analyze(json_input)


# ═══════════════════════════════════════════════════════════════════════════
# 🧪 TEST
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🧪 TESTING WOUND ANALYSIS SYSTEM V3.0")
    print("="*70 + "\n")
    
    # تست با session
    test1 = {
        "id": "P008",
        "image": "public/img8.jpeg",
        "therapy": "T2",
        "therapy_session": 1
    }
    
    result = analyze_wound(json.dumps(test1))
    print("\n📊 RESULT:")
    print(json.dumps(result, indent=2, ensure_ascii=False))
