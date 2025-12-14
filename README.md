# 🏥 سیستم پیشرفته تحلیل زخم

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)](https://tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

سیستم جامع تحلیل زخم مبتنی بر هوش مصنوعی که از یادگیری عمیق برای تشخیص خودکار زخم، سگمنتیشن بافت‌ها و اندازه‌گیری مساحت با فیلترینگ پیشرفته چند مرحله‌ای استفاده می‌کند.

## ✨ ویژگی‌ها

### 🎯 قابلیت‌های اصلی
- **تشخیص باینری زخم**: تشخیص خودکار وجود زخم در تصاویر
- **تشخیص مربع مرجع**: تشخیص مبتنی بر YOLO برای کالیبراسیون مساحت (۱۰۰ میلی‌متر مربع)
- **سگمنتیشن چند بافتی**: 
  - بافت گرانولاسیون (زخم)
  - اسلاف (Slough)
  - نکروز (Necrosis)
  - استخوان برهنه
- **تشخیص پوست**: سگمنتیشن پیشرفته پوست برای زمینه‌سازی

### 🔍 سیستم فیلترینگ پیشرفته
1. **فیلتر عمق**: تخمین عمق مبتنی بر MiDaS برای حذف اجسام دور
2. **فیلتر نزدیکی**: فیلترینگ تطبیقی مبتنی بر فاصله از نواحی پوست
3. **فیلتر یکدستی**: تحلیل بافت برای رد کردن سطوح یکدست (فقط زخم)

### 📊 مدیریت درمان
- ردیابی مبتنی بر جلسه (Session)
- ثبت خودکار تاریخچه (JSON)
- نمایش بصری پیشرفت با نمودار
- تحلیل زمانی در طول جلسات

### 🎨 نمایش بصری
- پوشش‌های رنگی بافت‌ها
- هایلایت مربع مرجع
- پنل‌های اطلاعاتی جزئی
- نمایش آمار فیلترها

## 🚀 شروع سریع

### پیش‌نیازها
```bash
Python 3.8 به بالا
GPU با قابلیت CUDA (پیشنهادی)
```

### نصب
```bash
# کلون کردن مخزن
git clone https://github.com/yourusername/wound-analysis-system.git
cd wound-analysis-system

# نصب وابستگی‌ها
pip install -r requirements.txt
```

### مدل‌های مورد نیاز

مدل‌های پیش‌آموزش‌دیده زیر را در پوشه `models/` قرار دهید:
```
models/
├── model_weights_final.weights.h5          # کلاسیفایر باینری
├── square_detector_yolo_obb.pt             # تشخیص مربع YOLO
├── SKIN.pth                                # سگمنتیشن پوست
├── wound_model_finetuned.pth               # سگمنتیشن زخم
├── necrosis_slough_model_finetuned.pth    # سگمنتیشن نکروز/اسلاف
└── bone_model_finetuned.pth                # سگمنتیشن استخوان
```

## 💻 نحوه استفاده

### مثال ساده
```python
from wound_analysis import analyze_wound
import json

# ساخت JSON ورودی
input_data = {
    "id": "P001",
    "image": "path/to/wound_image.jpg",
    "therapy": "T1",
    "therapy_session": 1
}

# تحلیل زخم
result = analyze_wound(json.dumps(input_data))

# بررسی نتیجه
if result['code'] == 200:
    print(f"مساحت کل زخم: {result['areas']['total_wound_area_mm2']} mm²")
    print(f"مسیر تصویر خروجی: {result['output_image_path']}")
else:
    print(f"خطا: {result['error_message']}")
```

### فرمت JSON ورودی
```json
{
  "id": "P001",
  "image": "path/to/image.jpg",
  "therapy": "T1",
  "therapy_session": 1
}
```

**فیلدها:**
- `id`: شناسه بیمار/مورد (اختیاری)
- `image`: مسیر تصویر زخم (الزامی)
- `therapy`: شناسه درمان (الزامی)
- `therapy_session`: شماره جلسه (اختیاری، برای ردیابی فعال می‌شود)

### فرمت خروجی

**موفقیت (کد 200):**
```json
{
  "code": 200,
  "output_image_path": "therapies/T1/img_1.png",
  "description": "تحلیل زخم با موفقیت انجام شد...",
  "areas": {
    "wound_granulation_mm2": 245.67,
    "slough_mm2": 12.34,
    "necrosis_mm2": 5.67,
    "bone_mm2": 0.0,
    "total_wound_area_mm2": 263.68
  },
  "reference_square": {
    "area_pixels": 1234,
    "area_mm2": 100,
    "pixels_per_mm2": 12.34
  },
  "filter_stats": {
    "depth_used": true,
    "skin_detected": true,
    "accepted_pixels": 3456,
    "rejected_depth_pixels": 234,
    "rejected_proximity_pixels": 123,
    "rejected_uniform_pixels": 89
  },
  "therapy_chart_path": "therapies/T1/chart/therapy_progress.png"
}
```

**خطا (کد 400):**
```json
{
  "code": 400,
  "image_path": "path/to/image.jpg",
  "error_message": "این تصویر حاوی زخم نیست."
}
```

## ⚙️ تنظیمات

کلاس `Config` را در کد ویرایش کنید:
```python
class Config:
    # اندازه مربع مرجع
    REFERENCE_SQUARE_MM2 = 100
    
    # تنظیمات الگوریتم
    ALGORITHM = {
        'use_depth_filter': True,        # فعال/غیرفعال فیلتر عمق
        'depth_threshold': 0.4,           # آستانه عمق (0-1)
        'depth_model': 'MiDaS_small',     # مدل تخمین عمق
        
        'max_distance_to_skin': 50,       # حداکثر فاصله از پوست (پیکسل)
        'adaptive_distance': True,        # فاصله تطبیقی
        
        'check_uniformity': True,         # بررسی یکدستی
        'min_color_std': 15,              # حداقل انحراف معیار رنگ
        'min_edge_density': 0.05,         # حداقل تراکم لبه
        'min_entropy': 3.0,               # حداقل آنتروپی
    }
    
    # آستانه‌های سگمنتیشن
    THRESHOLDS = {
        'skin': 0.2,
        'wound': 0.1,
        'slough': 0.2,
        'necrosis': 0.3,
        'bone': 0.4,
    }
```

## 📁 ساختار پروژه
```
wound-analysis-system/
├── wound_analysis.py           # کد اصلی
├── models/                     # مدل‌های پیش‌آموزش دیده
│   ├── model_weights_final.weights.h5
│   ├── square_detector_yolo_obb.pt
│   ├── SKIN.pth
│   ├── wound_model_finetuned.pth
│   ├── necrosis_slough_model_finetuned.pth
│   └── bone_model_finetuned.pth
├── therapies/                  # پوشه خروجی
│   └── T1/
│       ├── img_1.png
│       ├── img_2.png
│       ├── history.json
│       └── chart/
│           └── therapy_progress.png
├── requirements.txt
└── README.md
```

## 🔬 روند تحلیل

1. **تشخیص باینری**: بررسی وجود زخم در تصویر
2. **تشخیص مربع مرجع**: یافتن و کالیبره کردن مقیاس
3. **تخمین عمق**: محاسبه نقشه عمق با MiDaS
4. **تشخیص پوست**: سگمنتیشن نواحی پوست
5. **سگمنتیشن بافت**: تشخیص انواع بافت‌ها
6. **فیلترینگ چند مرحله‌ای**:
   - فیلتر اندازه (حذف کامپوننت‌های کوچک)
   - فیلتر عمق (حذف اجسام دور)
   - فیلتر نزدیکی (حذف نواحی دور از پوست)
   - فیلتر یکدستی (حذف سطوح یکدست)
7. **محاسبه مساحت**: اندازه‌گیری دقیق بافت‌ها
8. **تولید تصویر**: رسم نتایج و ذخیره

## 📊 مدیریت جلسات درمانی

### با جلسه (Session-based)
```python
# جلسه اول
result1 = analyze_wound(json.dumps({
    "image": "img1.jpg",
    "therapy": "T1",
    "therapy_session": 1
}))

# جلسه دوم
result2 = analyze_wound(json.dumps({
    "image": "img2.jpg",
    "therapy": "T1",
    "therapy_session": 2
}))

# نمودار پیشرفت خودکار ایجاد می‌شود
```

### بدون جلسه (One-time analysis)
```python
result = analyze_wound(json.dumps({
    "image": "img.jpg",
    "therapy": "T1"
}))
# history.json بروزرسانی نمی‌شود
# نمودار ایجاد نمی‌شود
```

## 🎨 رنگ‌بندی بافت‌ها

| بافت | رنگ | کد BGR |
|------|-----|---------|
| زخم/گرانولاسیون | 🟢 سبز | (0, 255, 0) |
| اسلاف | 🟡 زرد | (0, 255, 255) |
| نکروز | 🟣 بنفش | (128, 0, 128) |
| استخوان | ⚪ سفید | (255, 255, 255) |
| مربع مرجع | 🔵 آبی | (255, 0, 0) |
| رد شده (نزدیکی) | 🔴 قرمز | (0, 0, 255) |
| رد شده (عمق) | ⚫ خاکستری | (128, 128, 128) |
| رد شده (یکدستی) | 🟠 نارنجی | (0, 165, 255) |

## 📈 نمودار پیشرفت

سیستم به صورت خودکار نمودار پیشرفت درمان را برای هر therapy با حداقل 2 جلسه ایجاد می‌کند:

- نمودار مساحت زخم در طول زمان
- نمودار اسلاف در طول زمان
- نمودار نکروز در طول زمان
- نمودار استخوان در طول زمان
- نمایش درصد تغییرات

## 🛠️ وابستگی‌ها
```txt
opencv-python>=4.8.0
numpy>=1.24.0
torch>=2.0.0
torchvision>=0.15.0
tensorflow>=2.13.0
segmentation-models-pytorch>=0.3.3
ultralytics>=8.0.0
matplotlib>=3.7.0
```

## ⚠️ نکات مهم

1. **مربع مرجع**: برای اندازه‌گیری دقیق، حتماً مربع 100 میلی‌متر مربع در تصویر قرار دهید
2. **کیفیت تصویر**: تصاویر با وضوح بالا نتایج بهتری دارند
3. **نور**: نور یکنواخت برای نتایج بهتر ضروری است
4. **GPU**: برای سرعت بالاتر از GPU استفاده کنید

## 🔧 عیب‌یابی

### مشکل: "No wound detected"
- کیفیت تصویر را بررسی کنید
- نور را اصلاح کنید
- آستانه تشخیص را در کد تنظیم کنید

### مشکل: "Reference square not found"
- مربع مرجع را واضح‌تر قرار دهید
- کنتراست تصویر را افزایش دهید
- از مربع مشکی روی پس‌زمینه سفید استفاده کنید

### مشکل: نتایج سگمنتیشن ضعیف
- آستانه‌های `THRESHOLDS` را تنظیم کنید
- پارامترهای فیلتر را تنظیم کنید

## 📝 لایسنس

این پروژه تحت لایسنس MIT منتشر شده است - فایل [LICENSE](LICENSE) را برای جزئیات بیشتر ببینید.

## 👥 مشارکت

مشارکت‌ها خوش‌آمد هستند! لطفاً:

1. پروژه را Fork کنید
2. برنچ feature خود را بسازید (`git checkout -b feature/AmazingFeature`)
3. تغییرات را commit کنید (`git commit -m 'Add some AmazingFeature'`)
4. به برنچ Push کنید (`git push origin feature/AmazingFeature`)
5. Pull Request باز کنید

## 📧 تماس

برای سوالات و پشتیبانی، لطفاً Issue باز کنید.

## 🙏 قدردانی

- [Intel MiDaS](https://github.com/isl-org/MiDaS) - برای تخمین عمق
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) - برای تشخیص مربع
- [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models.pytorch) - برای سگمنتیشن

---

**نسخه:** 3.0.0  
**آخرین بروزرسانی:** دسامبر 2024
