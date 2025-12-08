"""
🏥 سیستم تحلیل زخم - Wound Analysis System
==============================================
نسخه: 1.0.2 - با کامنت‌های فارسی
"""

# ═══════════════════════════════════════════════════════════════════════════════
# 📦 قسمت 1: کتابخانه‌ها (IMPORTS)
# ═══════════════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════════════
# ⚙️ قسمت 2: تنظیمات (CONFIG)
# ═══════════════════════════════════════════════════════════════════════════════

class Config:
    """تنظیمات سیستم - 🏆 بهینه‌شده با Optuna (IoU: 0.5990)"""
    
    # 📁 مسیرهای پروژه - تبدیل شده به نسبی
    BASE_DIR = Path(__file__).parent.absolute()
    MODELS_DIR = BASE_DIR / "models"
    
    BINARY_MODEL_PATH = str(MODELS_DIR / "model_weights_final.weights.h5")
    YOLO_SQUARE_MODEL = str(MODELS_DIR / "square_detector_yolo_obb.pt")
    WOUND_MODEL_PATH = str(MODELS_DIR / "wound_detector_final.pth")
    NECROSIS_MODEL_PATH = str(MODELS_DIR / "necrosis_slough_detector_final.pth")
    BONE_MODEL_PATH = str(MODELS_DIR / "bone_detector_final.pth")
    
    BASE_OUTPUT_DIR = str(BASE_DIR / "wound_analysis_output")
    
    # 📐 مربع مرجع
    REFERENCE_SQUARE_MM2 = 100
    
    # 🖼️ سایز تصاویر
    BINARY_IMG_SIZE = 224
    SEGMENT_IMG_SIZE = 320
    
    # 🎛️ آستانه‌ها - Sliding Window
    SW_WOUND_THRESHOLD = 0.45
    SW_SLOUGH_THRESHOLD = 0.45
    SW_NECROSIS_THRESHOLD = 0.2
    SW_BONE_THRESHOLD = 0.5
    
    # 🎛️ آستانه‌ها - Full Image
    FULL_WOUND_THRESHOLD = 0.45
    FULL_SLOUGH_THRESHOLD = 0.45
    FULL_NECROSIS_THRESHOLD = 0.2
    FULL_BONE_THRESHOLD = 0.5
    
    # 🪟 Sliding Window
    WINDOW_SIZE = 320
    OVERLAP = 96
    MIN_WINDOW_SIZE = 256
    
    # 🔀 Ensemble
    USE_ENSEMBLE = True
    
    # 📐 YOLO
    YOLO_CONF = 0.15
    MATCH_THRESHOLD = 0.4
    
    # 🎨 رنگ‌ها (BGR)
    COLORS = {
        'wound': (0, 255, 0),
        'slough': (0, 255, 255),
        'necrosis': (128, 0, 128),
        'bone': (255, 255, 255),
        'square': (255, 0, 0),
    }
    
    THERAPY_COLORS = [
        '#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00',
        '#ffff33', '#a65628', '#f781bf', '#999999', '#66c2a5'
    ]
    
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════════════════════════
# 🔧 قسمت 3: توابع کمکی (UTILS)
# ═══════════════════════════════════════════════════════════════════════════════

def safe_torch_load(path: str, device: torch.device):
    """بارگذاری امن مدل PyTorch"""
    return torch.load(path, map_location=device, weights_only=False)


def ensure_dir(path) -> str:
    """ایجاد پوشه و برگرداندن مسیر string"""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    abs_path = str(path_obj.absolute())
    print(f"📁 Directory ensured: {abs_path}")
    return abs_path


def save_image_safe(image: np.ndarray, path: str) -> bool:
    """ذخیره امن تصویر با چک کردن موفقیت"""
    try:
        parent_dir = Path(path).parent
        ensure_dir(parent_dir)
        
        path_str = str(Path(path).absolute())
        success = cv2.imwrite(path_str, image)
        
        if success:
            if os.path.exists(path_str):
                file_size = os.path.getsize(path_str)
                print(f"✅ Image saved: {path_str} ({file_size} bytes)")
                return True
            else:
                print(f"❌ Image not found after save: {path_str}")
                return False
        else:
            print(f"❌ cv2.imwrite failed: {path_str}")
            return False
            
    except Exception as e:
        print(f"❌ Error saving image: {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════════════
# 📄 قسمت 4: مدیریت تاریخچه بیمار (PATIENT HISTORY MANAGER)
# ═══════════════════════════════════════════════════════════════════════════════

class PatientHistoryManager:
    """مدیریت تاریخچه و پیشرفت درمان بیماران"""
    
    def __init__(self, base_dir: str):
        self.history_dir = Path(base_dir) / "history"
        ensure_dir(self.history_dir)
    
    def _get_history_file(self, patient_id: str) -> Path:
        return self.history_dir / f"{patient_id}_history.json"
    
    def load_history(self, patient_id: str) -> Dict:
        """بارگذاری تاریخچه بیمار"""
        file_path = self._get_history_file(patient_id)
        if not file_path.exists():
            return {"patient_id": patient_id, "entries": []}
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if 'entries' not in data:
                    data['entries'] = []
                return data
        except:
            return {"patient_id": patient_id, "entries": []}
    
    def save_entry(self, patient_id: str, therapy_id: str, session: int, 
                   areas: Dict, image_path: str, pixels_per_mm2: float) -> Dict:
        """ذخیره یک رکورد جدید"""
        history = self.load_history(patient_id)
        
        new_entry = {
            'entry_index': len(history['entries']) + 1,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'therapy_id': therapy_id,
            'session': session,
            'areas': {
                'wound_mm2': areas['wound']['mm2'],
                'slough_mm2': areas['slough']['mm2'],
                'necrosis_mm2': areas['necrosis']['mm2'],
                'bone_mm2': areas['bone']['mm2'],
                'total_mm2': areas['total']['mm2']
            },
            'image_path': image_path,
            'pixels_per_mm2': pixels_per_mm2
        }
        
        found = False
        for i, entry in enumerate(history['entries']):
            if entry.get('therapy_id') == therapy_id and entry.get('session') == session:
                new_entry['entry_index'] = entry.get('entry_index', i + 1)
                history['entries'][i] = new_entry
                found = True
                break
        
        if not found:
            history['entries'].append(new_entry)
        
        self._save_history(patient_id, history)
        return history
    
    def _save_history(self, patient_id: str, history: Dict):
        file_path = self._get_history_file(patient_id)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        print(f"💾 History saved: {file_path}")
    
    def get_therapy_sessions(self, patient_id: str, therapy_id: str) -> List[Dict]:
        """دریافت تمام جلسات یک درمان"""
        history = self.load_history(patient_id)
        sessions = [e for e in history.get('entries', []) if e.get('therapy_id') == therapy_id]
        sessions.sort(key=lambda x: x.get('session', 0))
        return sessions
    
    def get_all_entries_sorted(self, patient_id: str) -> List[Dict]:
        """دریافت تمام رکوردها به ترتیب"""
        history = self.load_history(patient_id)
        entries = history.get('entries', [])
        entries.sort(key=lambda x: x.get('entry_index', 0))
        return entries


# ═══════════════════════════════════════════════════════════════════════════════
# 🧠 قسمت 5: مدل‌های یادگیری عمیق (MODELS)
# ═══════════════════════════════════════════════════════════════════════════════

# ───────────────────────────────────────────────────────────────────────────────
# 🔴 مدل 1: تشخیص باینری زخم (Binary Wound Detector)
# ───────────────────────────────────────────────────────────────────────────────

class BinaryWoundDetector:
    """تشخیص وجود زخم در تصویر با MobileNetV2"""
    
    def __init__(self):
        base_model = MobileNetV2(
            input_shape=(Config.BINARY_IMG_SIZE, Config.BINARY_IMG_SIZE, 3),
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
        self.model.build((None, Config.BINARY_IMG_SIZE, Config.BINARY_IMG_SIZE, 3))
        self.model.load_weights(Config.BINARY_MODEL_PATH)
    
    def predict(self, image: np.ndarray) -> Tuple[bool, float]:
        """پیش‌بینی وجود زخم"""
        img = cv2.resize(image, (Config.BINARY_IMG_SIZE, Config.BINARY_IMG_SIZE))
        img = np.expand_dims(img.astype('float32') / 255.0, axis=0)
        score = self.model.predict(img, verbose=0)[0][0]
        is_wound = score > 0.8
        return is_wound, float((score if is_wound else 1 - score) * 100)


# ───────────────────────────────────────────────────────────────────────────────
# 📐 مدل 2: تشخیص مربع مرجع (Square Detector)
# ───────────────────────────────────────────────────────────────────────────────

class QuadrilateralDetector:
    """تشخیص چهارضلعی‌ها با Computer Vision کلاسیک"""
    
    def __init__(self):
        self.min_area = 500
        self.max_area = 500000
    
    def detect_all_quads(self, image: np.ndarray) -> List[Dict]:
        """تشخیص تمام چهارضلعی‌های موجود در تصویر"""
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
        """مرتب‌سازی گوشه‌ها"""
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
    """تشخیص مربع با ترکیب YOLO و Computer Vision"""
    
    def __init__(self):
        self.device = Config.DEVICE
        self.yolo_model = YOLO(Config.YOLO_SQUARE_MODEL)
        self.cv_detector = QuadrilateralDetector()
    
    def _calculate_similarity(self, corners1: np.ndarray, corners2: np.ndarray) -> float:
        """محاسبه شباهت دو مربع"""
        center1 = corners1.mean(axis=0)
        center2 = corners2.mean(axis=0)
        distance = np.linalg.norm(center1 - center2)
        area1 = cv2.contourArea(corners1.astype(np.int32))
        area2 = cv2.contourArea(corners2.astype(np.int32))
        area_ratio = min(area1, area2) / max(area1, area2) if max(area1, area2) > 0 else 0
        distance_score = 1 / (1 + distance / 100)
        return distance_score * 0.5 + area_ratio * 0.5
    
    def detect(self, image: np.ndarray) -> Tuple[Optional[np.ndarray], float]:
        """تشخیص مربع مرجع و محاسبه pixels_per_mm2"""
        cv_quads = self.cv_detector.detect_all_quads(image)
        results = self.yolo_model.predict(
            source=image, conf=Config.YOLO_CONF, 
            device=self.device, verbose=False
        )
        result = results[0]
        
        if result.obb is not None and len(result.obb) > 0:
            yolo_corners = result.obb[0].xyxyxyxy.cpu().numpy()[0].astype(np.float32)
            
            if cv_quads:
                best_score = 0
                best_match = None
                for quad in cv_quads:
                    score = self._calculate_similarity(yolo_corners, quad['corners'])
                    if score > best_score and score >= Config.MATCH_THRESHOLD:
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


# ───────────────────────────────────────────────────────────────────────────────
# 🧠 مدل 3: سگمنتیشن ترکیبی (Hybrid Ensemble Segmentation)
# ───────────────────────────────────────────────────────────────────────────────

class HybridEnsembleSegmentation:
    """سگمنتیشن چندکلاسه با روش Ensemble"""
    
    def __init__(self):
        self.device = Config.DEVICE
        self.wound_model = self._load_model(Config.WOUND_MODEL_PATH)
        self.necrosis_model = self._load_model(Config.NECROSIS_MODEL_PATH)
        self.bone_model = self._load_model(Config.BONE_MODEL_PATH)
    
    def _load_model(self, path: str):
        """بارگذاری مدل سگمنتیشن"""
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
    
    def _get_windows(self, h: int, w: int) -> List[Tuple[int, int, int, int]]:
        """محاسبه پنجره‌های sliding window"""
        if h <= Config.MIN_WINDOW_SIZE or w <= Config.MIN_WINDOW_SIZE:
            return [(0, 0, h, w)]
        
        windows = []
        step = Config.WINDOW_SIZE - Config.OVERLAP
        
        for y in range(0, h, step):
            for x in range(0, w, step):
                y_end = min(y + Config.WINDOW_SIZE, h)
                x_end = min(x + Config.WINDOW_SIZE, w)
                if (y_end - y) >= Config.MIN_WINDOW_SIZE and (x_end - x) >= Config.MIN_WINDOW_SIZE:
                    windows.append((y, x, y_end, x_end))
        
        return windows
    
    def _predict_window(self, window: np.ndarray) -> Dict[str, np.ndarray]:
        """پیش‌بینی یک پنجره"""
        h_orig, w_orig = window.shape[:2]
        
        img = cv2.resize(window, (Config.SEGMENT_IMG_SIZE, Config.SEGMENT_IMG_SIZE))
        img = img.astype(np.float32) / 255.0
        img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        
        with torch.no_grad():
            wound_prob = torch.softmax(self.wound_model(tensor), dim=1)[0, 1].cpu().numpy()
            nec_out = torch.softmax(self.necrosis_model(tensor), dim=1)[0]
            slough_prob = nec_out[1].cpu().numpy()
            necrosis_prob = nec_out[2].cpu().numpy()
            bone_prob = torch.softmax(self.bone_model(tensor), dim=1)[0, 1].cpu().numpy()
        
        return {
            'wound': cv2.resize(wound_prob, (w_orig, h_orig)),
            'slough': cv2.resize(slough_prob, (w_orig, h_orig)),
            'necrosis': cv2.resize(necrosis_prob, (w_orig, h_orig)),
            'bone': cv2.resize(bone_prob, (w_orig, h_orig))
        }
    
    def _predict_sliding_window(self, image: np.ndarray) -> np.ndarray:
        """پیش‌بینی با Sliding Window"""
        h, w = image.shape[:2]
        
        prob_maps = {k: np.zeros((h, w), dtype=np.float32) 
                     for k in ['wound', 'slough', 'necrosis', 'bone']}
        count_map = np.zeros((h, w), dtype=np.float32)
        
        windows = self._get_windows(h, w)
        for y1, x1, y2, x2 in windows:
            window = image[y1:y2, x1:x2]
            window_probs = self._predict_window(window)
            for key in prob_maps.keys():
                prob_maps[key][y1:y2, x1:x2] += window_probs[key]
            count_map[y1:y2, x1:x2] += 1
        
        for key in prob_maps.keys():
            prob_maps[key] = np.divide(
                prob_maps[key], count_map, 
                out=np.zeros_like(prob_maps[key]), 
                where=count_map != 0
            )
        
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[prob_maps['wound'] >= Config.SW_WOUND_THRESHOLD] = 1
        mask[prob_maps['slough'] >= Config.SW_SLOUGH_THRESHOLD] = 2
        mask[prob_maps['necrosis'] >= Config.SW_NECROSIS_THRESHOLD] = 3
        mask[prob_maps['bone'] >= Config.SW_BONE_THRESHOLD] = 4
        return mask
    
    def _predict_full(self, image: np.ndarray) -> np.ndarray:
        """پیش‌بینی تصویر کامل"""
        h, w = image.shape[:2]
        
        img = cv2.resize(image, (Config.SEGMENT_IMG_SIZE, Config.SEGMENT_IMG_SIZE))
        img = img.astype(np.float32) / 255.0
        img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        
        with torch.no_grad():
            wound_p = torch.softmax(self.wound_model(tensor), dim=1)[0, 1].cpu().numpy()
            nec_out = torch.softmax(self.necrosis_model(tensor), dim=1)[0]
            slough_p = nec_out[1].cpu().numpy()
            necrosis_p = nec_out[2].cpu().numpy()
            bone_p = torch.softmax(self.bone_model(tensor), dim=1)[0, 1].cpu().numpy()
        
        wound_p = cv2.resize(wound_p, (w, h))
        slough_p = cv2.resize(slough_p, (w, h))
        necrosis_p = cv2.resize(necrosis_p, (w, h))
        bone_p = cv2.resize(bone_p, (w, h))
        
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[wound_p >= Config.FULL_WOUND_THRESHOLD] = 1
        mask[slough_p >= Config.FULL_SLOUGH_THRESHOLD] = 2
        mask[necrosis_p >= Config.FULL_NECROSIS_THRESHOLD] = 3
        mask[bone_p >= Config.FULL_BONE_THRESHOLD] = 4
        return mask
    
    def predict(self, image: np.ndarray) -> np.ndarray:
        """پیش‌بینی نهایی با Ensemble"""
        if not Config.USE_ENSEMBLE:
            return self._predict_sliding_window(image)
        
        mask_sw = self._predict_sliding_window(image)
        mask_full = self._predict_full(image)
        
        final_mask = np.zeros_like(mask_sw)
        for class_id in [1, 2, 3, 4]:
            union_region = (mask_sw == class_id) | (mask_full == class_id)
            final_mask[union_region] = class_id
        
        return final_mask


# ═══════════════════════════════════════════════════════════════════════════════
# 📊 قسمت 6: تولید نمودارها (CHART GENERATOR)
# ═══════════════════════════════════════════════════════════════════════════════

class ChartGenerator:
    """تولید نمودارهای پیشرفت درمان"""
    
    @staticmethod
    def _get_area_value(entry: Dict, area_name: str) -> float:
        """استخراج مقدار مساحت از رکورد"""
        areas = entry.get('areas', {})
        key_with_suffix = f'{area_name}_mm2'
        if key_with_suffix in areas:
            return float(areas[key_with_suffix])
        if area_name in areas:
            val = areas[area_name]
            if isinstance(val, dict):
                return float(val.get('mm2', 0))
            elif isinstance(val, (int, float)):
                return float(val)
        return 0.0
    
    @staticmethod
    def _get_total_area(entry: Dict) -> float:
        """استخراج مساحت کل"""
        areas = entry.get('areas', {})
        if 'total_mm2' in areas:
            return float(areas['total_mm2'])
        if 'total' in areas:
            val = areas['total']
            if isinstance(val, dict):
                return float(val.get('mm2', 0))
            elif isinstance(val, (int, float)):
                return float(val)
        if 'total_wound_area_mm2' in areas:
            return float(areas['total_wound_area_mm2'])
        return 0.0
    
    @staticmethod
    def create_therapy_chart(sessions: List[Dict], patient_id: str, 
                            therapy_id: str, save_path: str) -> bool:
        """ایجاد نمودار پیشرفت یک درمان"""
        if len(sessions) < 2:
            return False
        
        try:
            session_nums = [s.get('session', i+1) for i, s in enumerate(sessions)]
            wound = [ChartGenerator._get_area_value(s, 'wound') for s in sessions]
            slough = [ChartGenerator._get_area_value(s, 'slough') for s in sessions]
            necrosis = [ChartGenerator._get_area_value(s, 'necrosis') for s in sessions]
            bone = [ChartGenerator._get_area_value(s, 'bone') for s in sessions]
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle(
                f'پیشرفت درمان\nبیمار: {patient_id} | درمان: {therapy_id}', 
                fontsize=14, fontweight='bold'
            )
            
            charts = [
                (axes[0, 0], wound, 'بافت گرانولاسیون', '#2ecc71'),
                (axes[0, 1], slough, 'Slough', '#f1c40f'),
                (axes[1, 0], necrosis, 'نکروز', '#9b59b6'),
                (axes[1, 1], bone, 'استخوان', '#95a5a6'),
            ]
            
            for ax, data, title, color in charts:
                ax.plot(session_nums, data, 'o-', color=color, linewidth=2.5, 
                       markersize=10, markerfacecolor='white', markeredgewidth=2)
                ax.fill_between(session_nums, data, alpha=0.3, color=color)
                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.set_xlabel('شماره جلسه', fontsize=10)
                ax.set_ylabel('مساحت (mm²)', fontsize=10)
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
            save_path_str = str(Path(save_path).absolute())
            plt.savefig(save_path_str, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            
            if os.path.exists(save_path_str):
                print(f"📊 Therapy chart saved: {save_path_str}")
                return True
            return False
            
        except Exception as e:
            print(f"Error creating therapy chart: {e}")
            plt.close()
            return False
    
    @staticmethod
    def create_overall_chart(entries: List[Dict], patient_id: str, 
                            save_path: str) -> bool:
        """ایجاد نمودار پیشرفت کلی"""
        if len(entries) < 2:
            return False
        
        try:
            therapies = {}
            for entry in entries:
                tid = entry.get('therapy_id', 'Unknown')
                if tid not in therapies:
                    therapies[tid] = []
                therapies[tid].append(entry)
            
            therapy_ids = list(therapies.keys())
            color_map = {
                tid: Config.THERAPY_COLORS[i % len(Config.THERAPY_COLORS)] 
                for i, tid in enumerate(therapy_ids)
            }
            
            fig, ax = plt.subplots(figsize=(14, 8))
            
            x_positions = list(range(1, len(entries) + 1))
            total_areas = [ChartGenerator._get_total_area(e) for e in entries]
            colors = [color_map.get(e.get('therapy_id', 'Unknown'), '#999999') for e in entries]
            labels = [f"{e.get('therapy_id', '?')}\nS{e.get('session', '?')}" for e in entries]
            
            ax.plot(x_positions, total_areas, 'k-', alpha=0.3, linewidth=1.5, zorder=1)
            
            for x, y, c in zip(x_positions, total_areas, colors):
                ax.scatter(x, y, c=c, s=200, zorder=3, edgecolors='white', linewidth=2)
                ax.annotate(f'{y:.1f}', (x, y), textcoords="offset points",
                           xytext=(0, 15), ha='center', fontsize=9, fontweight='bold')
            
            ax.set_xticks(x_positions)
            ax.set_xticklabels(labels, fontsize=9, rotation=0)
            
            legend_patches = [
                mpatches.Patch(color=color_map[tid], label=tid) 
                for tid in therapy_ids
            ]
            ax.legend(handles=legend_patches, loc='upper right', title='درمان‌ها',
                     fontsize=10, title_fontsize=11)
            
            ax.set_xlabel('ورودی (درمان-جلسه)', fontsize=11)
            ax.set_ylabel('مساحت کل زخم (mm²)', fontsize=11)
            ax.set_title(
                f'پیشرفت کلی زخم - بیمار: {patient_id}\n'
                f'تمام درمان‌ها', 
                fontsize=13, fontweight='bold'
            )
            ax.grid(True, alpha=0.3, linestyle='--')
            
            if len(total_areas) > 0 and total_areas[0] > 0:
                overall_change = ((total_areas[-1] - total_areas[0]) / total_areas[0]) * 100
                symbol = '↓' if overall_change < 0 else '↑'
                color_text = '#27ae60' if overall_change < 0 else '#e74c3c'
                ax.text(0.02, 0.98, f'کلی: {symbol} {abs(overall_change):.1f}%', 
                       transform=ax.transAxes, fontsize=14, color=color_text,
                       fontweight='bold', va='top', ha='left',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='white', 
                                edgecolor=color_text, alpha=0.9))
            
            plt.tight_layout()
            save_path_str = str(Path(save_path).absolute())
            plt.savefig(save_path_str, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close()
            
            if os.path.exists(save_path_str):
                print(f"📊 Overall chart saved: {save_path_str}")
                return True
            return False
            
        except Exception as e:
            print(f"Error creating overall chart: {e}")
            plt.close()
            return False


# ═══════════════════════════════════════════════════════════════════════════════
# 🎨 قسمت 7: نمایش نتایج (RESULT VISUALIZER)
# ═══════════════════════════════════════════════════════════════════════════════

class ResultVisualizer:
    """رسم نتایج تحلیل روی تصویر"""
    
    @staticmethod
    def draw_result(image: np.ndarray, mask: np.ndarray, 
                    square_contour: Optional[np.ndarray],
                    areas: Dict, patient_id: str, 
                    therapy_id: str, session: int) -> np.ndarray:
        """رسم نتیجه نهایی با ماسک و اطلاعات"""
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
        
        # رسم contour‌های هر کلاس
        for class_id, name in [(1, 'wound'), (2, 'slough'), (3, 'necrosis'), (4, 'bone')]:
            binary = (mask == class_id).astype(np.uint8) * 255
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                if cv2.contourArea(cnt) >= 100:
                    cv2.drawContours(result, [cnt], -1, Config.COLORS[name], 3)
        
        # پنل اطلاعات
        h, w = result.shape[:2]
        overlay = result.copy()
        panel_height = 130
        cv2.rectangle(overlay, (0, 0), (w, panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.75, result, 0.25, 0, result)
        
        cv2.putText(result, f"Patient: {patient_id}", (10, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(result, f"Therapy: {therapy_id} | Session: {session}", (10, 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        y = 85
        items = [
            ('WOUND', areas['wound']['mm2'], Config.COLORS['wound']),
            ('SLOUGH', areas['slough']['mm2'], Config.COLORS['slough']),
            ('NECROSIS', areas['necrosis']['mm2'], Config.COLORS['necrosis']),
            ('BONE', areas['bone']['mm2'], Config.COLORS['bone']),
        ]
        
        x_step = w // 5
        for i, (label, area, color) in enumerate(items):
            x = 10 + i * x_step
            cv2.circle(result, (x, y), 8, color, -1)
            cv2.putText(result, f"{label}: {area:.2f}mm2", (x + 15, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        total = areas['total']['mm2']
        cv2.putText(result, f"TOTAL WOUND AREA: {total:.2f} mm2", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        return result


# ═══════════════════════════════════════════════════════════════════════════════
# 🏥 قسمت 8: سیستم اصلی تحلیل زخم (MAIN SYSTEM)
# ═══════════════════════════════════════════════════════════════════════════════

class WoundAnalysisSystem:
    """سیستم کامل تحلیل زخم"""
    
    def __init__(self):
        # مسیرهای خروجی
        self.base_output = Path(Config.BASE_OUTPUT_DIR).absolute()
        self.patients_dir = self.base_output / "patients"
        self.charts_dir = self.base_output / "charts"
        
        # ایجاد پوشه‌ها
        ensure_dir(self.base_output)
        ensure_dir(self.patients_dir)
        ensure_dir(self.charts_dir)
        
        print(f"\n📂 Output directory: {self.base_output}")
        print(f"📂 Patients directory: {self.patients_dir}")
        print(f"📂 Charts directory: {self.charts_dir}\n")
        
        print("🔄 Loading models...")
        self.binary_detector = BinaryWoundDetector()
        self.square_detector = YOLOSquareDetector()
        self.segmentation = HybridEnsembleSegmentation()
        self.history_manager = PatientHistoryManager(str(self.base_output))
        print("✅ All models loaded successfully!\n")
    
    def _validate_input(self, data: Dict) -> Tuple[bool, str]:
        """اعتبارسنجی ورودی"""
        required_fields = ['id', 'image', 'therapy', 'therapy_session']
        
        for field in required_fields:
            if field not in data:
                return False, f"Missing required field: '{field}'"
            if data[field] is None or str(data[field]).strip() == '':
                return False, f"Field '{field}' cannot be empty"
        
        try:
            session = int(data['therapy_session'])
            if session < 1:
                return False, "Field 'therapy_session' must be a positive integer"
        except ValueError:
            return False, "Field 'therapy_session' must be a valid integer"
        
        return True, ""
    
    def _calculate_areas(self, mask: np.ndarray, pixels_per_mm2: float) -> Dict:
        """محاسبه مساحت‌ها"""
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
        """تحلیل کامل زخم"""
        try:
            print("\n" + "="*70)
            print("🔬 Starting wound analysis...")
            print("="*70)
            
            # خواندن JSON
            if os.path.exists(json_input):
                with open(json_input, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                print(f"✅ JSON file loaded: {json_input}")
            else:
                data = json.loads(json_input)
                print("✅ JSON string parsed")
            
            # اعتبارسنجی
            is_valid, error_msg = self._validate_input(data)
            if not is_valid:
                return {
                    "code": 400,
                    "image_path": data.get('image', 'unknown'),
                    "error_message": error_msg
                }
            
            patient_id = str(data['id']).strip()
            image_path = str(data['image']).strip()
            therapy_id = str(data['therapy']).strip()
            session = int(data['therapy_session'])
            
            print(f"📋 Patient: {patient_id}, Therapy: {therapy_id}, Session: {session}")
            
            # بررسی فایل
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
            
            # تشخیص باینری
            print("🔍 Binary wound detection...")
            is_wound, confidence = self.binary_detector.predict(image_rgb)
            
            if not is_wound:
                return {
                    "code": 400,
                    "image_path": image_path,
                    "error_message": f"This image does not contain a wound. Confidence: {confidence:.2f}%"
                }
            
            print(f"✅ Wound detected (confidence: {confidence:.2f}%)")
            
            # تشخیص مربع مرجع
            print("📐 Detecting reference square...")
            square_contour, pixels_per_mm2 = self.square_detector.detect(image_rgb)
            
            square_area_pixels = 0
            if square_contour is not None:
                square_area_pixels = int(cv2.contourArea(square_contour))
                print(f"✅ Reference square found: {square_area_pixels} pixels")
            else:
                print("⚠️ Reference square not found, using default calibration")
            
            # سگمنتیشن
            print("🧠 Running segmentation...")
            mask = self.segmentation.predict(image_rgb)
            print("✅ Segmentation complete")
            
            # محاسبه مساحت
            areas = self._calculate_areas(mask, pixels_per_mm2)
            print(f"📏 Total wound area: {areas['total']['mm2']:.2f} mm²")
            
            # رسم نتیجه
            print("🎨 Drawing results...")
            result_image = ResultVisualizer.draw_result(
                image_rgb, mask, square_contour, areas, 
                patient_id, therapy_id, session
            )
            
            # ذخیره تصویر
            patient_folder = self.patients_dir / patient_id / therapy_id
            ensure_dir(patient_folder)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            result_filename = f"session_{session}_{timestamp}.png"
            result_path = patient_folder / result_filename
            result_path_str = str(result_path.absolute())
            
            print(f"💾 Saving result image to: {result_path_str}")
            
            result_image_bgr = cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR)
            
            if not save_image_safe(result_image_bgr, result_path_str):
                return {
                    "code": 400,
                    "image_path": image_path,
                    "error_message": f"Failed to save output image to: {result_path_str}"
                }
            
            # ذخیره تاریخچه
            print("💾 Saving history...")
            self.history_manager.save_entry(
                patient_id, therapy_id, session, areas, 
                result_path_str, pixels_per_mm2
            )
            
            # تولید نمودارها
            therapy_chart_path = None
            overall_chart_path = None
            
            therapy_sessions = self.history_manager.get_therapy_sessions(patient_id, therapy_id)
            if len(therapy_sessions) >= 2:
                print(f"📊 Creating therapy chart ({len(therapy_sessions)} sessions)...")
                therapy_chart_file = f"{patient_id}_{therapy_id}_progress.png"
                therapy_chart_full_path = self.charts_dir / therapy_chart_file
                if ChartGenerator.create_therapy_chart(
                    therapy_sessions, patient_id, therapy_id, str(therapy_chart_full_path.absolute())
                ):
                    therapy_chart_path = str(therapy_chart_full_path.absolute())
            
            all_entries = self.history_manager.get_all_entries_sorted(patient_id)
            unique_therapies = set(e.get('therapy_id') for e in all_entries)
            
            if len(unique_therapies) > 1 and len(all_entries) >= 2:
                print(f"📊 Creating overall chart ({len(unique_therapies)} therapies)...")
                overall_chart_file = f"{patient_id}_overall_progress.png"
                overall_chart_full_path = self.charts_dir / overall_chart_file
                if ChartGenerator.create_overall_chart(
                    all_entries, patient_id, str(overall_chart_full_path.absolute())
                ):
                    overall_chart_path = str(overall_chart_full_path.absolute())
            
            # توضیحات
            description = (
                f"Wound analysis completed for Patient {patient_id}, "
                f"Therapy {therapy_id}, Session {session}. "
                f"Total: {areas['total']['mm2']:.2f} mm². "
                f"Granulation: {areas['wound']['mm2']:.2f}, "
                f"Slough: {areas['slough']['mm2']:.2f}, "
                f"Necrosis: {areas['necrosis']['mm2']:.2f}, "
                f"Bone: {areas['bone']['mm2']:.2f} mm²."
            )
            
            # خروجی
            result = {
                "code": 200,
                "output_image_path": result_path_str,
                "description": description,
                "areas": {
                    "wound_granulation_mm2": areas['wound']['mm2'],
                    "slough_mm2": areas['slough']['mm2'],
                    "necrosis_mm2": areas['necrosis']['mm2'],
                    "bone_mm2": areas['bone']['mm2'],
                    "total_wound_area_mm2": areas['total']['mm2']
                },
                "reference_square": {
                    "area_pixels": square_area_pixels,
                    "area_mm2": Config.REFERENCE_SQUARE_MM2,
                    "pixels_per_mm2": round(pixels_per_mm2, 2)
                }
            }
            
            if therapy_chart_path:
                result["therapy_chart_path"] = therapy_chart_path
            
            if overall_chart_path:
                result["overall_chart_path"] = overall_chart_path
            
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


# ═══════════════════════════════════════════════════════════════════════════════
# 🚀 قسمت 9: API اصلی (MAIN API)
# ═══════════════════════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════════════════════
# 🧪 قسمت 10: تست (برای اجرای مستقیم فایل)
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🧪 TESTING WOUND ANALYSIS SYSTEM")
    print("="*70 + "\n")
    
    print(f"📂 Base directory: {Config.BASE_DIR}")
    print(f"📂 Output directory: {Config.BASE_OUTPUT_DIR}")
    print(f"📂 Models directory: {Config.MODELS_DIR}")
    print("\n⚠️  برای تست، از فایل main.py استفاده کنید")
