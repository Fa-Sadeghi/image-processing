# 🏥 سیستم تحلیل زخم - Wound Analysis System

سیستم هوش مصنوعی برای سگمنتیشن و اندازه‌گیری مساحت زخم با استفاده از یادگیری عمیق.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)

---

## 🌟 قابلیت‌ها

- ✅ **تشخیص باینری زخم** - تشخیص وجود زخم با MobileNetV2
- 📐 **تشخیص مربع مرجع** - ترکیب YOLO-OBB و Computer Vision
- 🧠 **سگمنتیشن چندکلاسه** - U-Net++ Ensemble برای:
  - بافت گرانولاسیون (زخم)
  - Slough
  - نکروز (Necrosis)
  - استخوان برهنه (Exposed bone)
- 📊 **پیگیری تاریخچه بیمار** - ذخیره پیشرفت درمان
- 📈 **نمودارهای پیشرفت** - نمایش خودکار روند درمان
- 🎯 **پارامترهای بهینه‌شده** - تنظیم شده با Optuna (IoU: 0.5990)

---

## 📁 ساختار پروژه

```
wound-analysis/
├── wound_analysis.py      # 🏥 کد اصلی سیستم (با کامنت‌های فارسی)
├── main.py                # 🧪 فایل تست
├── test_input.json        # 📄 نمونه ورودی
├── requirements.txt       # 📦 وابستگی‌ها
├── README.md              # 📚 این فایل
├── .gitignore             # 🚫 فایل‌های ignore
└── models/                # 🧠 مدل‌ها (باید جداگانه دانلود شوند)
    └── .gitkeep
```

---

## 📋 پیش‌نیازها

- **Python**: 3.8 یا بالاتر
- **GPU**: توصیه می‌شود (CUDA)
- **مدل‌ها**: باید جداگانه دانلود شوند

---

## 🚀 نصب و راه‌اندازی

### مرحله 1: دانلود پروژه

```bash
# کلون کردن یا دانلود ZIP
git clone https://github.com/YOUR_USERNAME/wound-analysis.git
cd wound-analysis
```

### مرحله 2: نصب وابستگی‌ها

```bash
pip install -r requirements.txt
```

### مرحله 3: دانلود مدل‌ها

**⚠️ مدل‌ها در این مخزن نیستند (حجم ~500MB)**

پوشه `models/` را بسازید و این فایل‌ها را قرار دهید:

| فایل | حجم | توضیح |
|------|------|-------|
| `model_weights_final.weights.h5` | ~100MB | تشخیص باینری زخم |
| `square_detector_yolo_obb.pt` | ~100MB | تشخیص مربع مرجع |
| `wound_detector_final.pth` | ~100MB | سگمنتیشن زخم |
| `necrosis_slough_detector_final.pth` | ~100MB | سگمنتیشن نکروز/Slough |
| `bone_detector_final.pth` | ~100MB | سگمنتیشن استخوان |

**📥 لینک دانلود**: [اینجا لینک Google Drive خود را قرار دهید]

**مسیر نهایی:**
```
models/
├── model_weights_final.weights.h5
├── square_detector_yolo_obb.pt
├── wound_detector_final.pth
├── necrosis_slough_detector_final.pth
└── bone_detector_final.pth
```

### مرحله 4: تست

```bash
python main.py
```

---

## 💻 نحوه استفاده

### روش 1: استفاده از فایل JSON

**ایجاد `test_input.json`:**

```json
{
  "id": "P001",
  "image": "/مسیر/مطلق/به/تصویر/زخم.jpg",
  "therapy": "T1",
  "therapy_session": 1
}
```

**اجرا:**

```bash
python main.py
```

### روش 2: استفاده در کد Python

```python
from wound_analysis import analyze_wound
import json

# روش 1: با فایل JSON
result = analyze_wound("test_input.json")

# روش 2: با رشته JSON
data = {
    "id": "P001",
    "image": "/path/to/image.jpg",
    "therapy": "T1",
    "therapy_session": 1
}
result = analyze_wound(json.dumps(data))

# بررسی نتیجه
if result['code'] == 200:
    print(f"✅ موفق!")
    print(f"مساحت کل: {result['areas']['total_wound_area_mm2']} mm²")
    print(f"تصویر خروجی: {result['output_image_path']}")
else:
    print(f"❌ خطا: {result['error_message']}")
```

---

## 📊 فرمت ورودی

فایل JSON باید این فیلدها را داشته باشد:

```json
{
  "id": "P001",              // شناسه بیمار (رشته)
  "image": "/path/image.jpg", // مسیر مطلق تصویر
  "therapy": "T1",           // شناسه درمان (رشته)
  "therapy_session": 1       // شماره جلسه (عدد صحیح ≥ 1)
}
```

---

## 📈 فرمت خروجی

### پاسخ موفق (کد 200)

```json
{
  "code": 200,
  "output_image_path": "/مسیر/به/تصویر/نتیجه.png",
  "description": "...",
  "areas": {
    "wound_granulation_mm2": 450.25,
    "slough_mm2": 120.50,
    "necrosis_mm2": 80.75,
    "bone_mm2": 15.00,
    "total_wound_area_mm2": 666.50
  },
  "reference_square": {
    "area_pixels": 12500,
    "area_mm2": 100,
    "pixels_per_mm2": 125.0
  },
  "therapy_chart_path": "/مسیر/به/نمودار_درمان.png",
  "overall_chart_path": "/مسیر/به/نمودار_کلی.png"
}
```

### پاسخ خطا (کد 400)

```json
{
  "code": 400,
  "image_path": "/مسیر/به/تصویر.jpg",
  "error_message": "توضیح خطا"
}
```

---

## 📂 ساختار خروجی

```
wound_analysis_output/
├── patients/              # تصاویر بیماران
│   └── P001/
│       ├── T1/
│       │   ├── session_1_20241208_143022.png
│       │   └── session_2_20241208_150530.png
│       └── T2/
│           └── session_1_20241208_160845.png
├── charts/                # نمودارهای پیشرفت
│   ├── P001_T1_progress.png
│   ├── P001_T2_progress.png
│   └── P001_overall_progress.png
└── history/               # تاریخچه JSON
    └── P001_history.json
```

---

## 🔧 تنظیمات

تنظیمات در کلاس `Config` در فایل `wound_analysis.py`:

### مسیر مدل‌ها

```python
MODELS_DIR = BASE_DIR / "models"
BINARY_MODEL_PATH = str(MODELS_DIR / "model_weights_final.weights.h5")
# ...
```

### آستانه‌های سگمنتیشن

```python
# Sliding Window
SW_WOUND_THRESHOLD = 0.45
SW_SLOUGH_THRESHOLD = 0.45
SW_NECROSIS_THRESHOLD = 0.2
SW_BONE_THRESHOLD = 0.5

# Full Image
FULL_WOUND_THRESHOLD = 0.45
# ...
```

### پارامترهای Sliding Window

```python
WINDOW_SIZE = 320
OVERLAP = 96
MIN_WINDOW_SIZE = 256
```

---

## 🏆 عملکرد مدل

| جزء | معماری | عملکرد |
|-----|---------|---------|
| تشخیص باینری | MobileNetV2 | دقت بالا |
| تشخیص مربع | YOLO-OBB + CV | قوی و دقیق |
| سگمنتیشن | U-Net++ Ensemble | **IoU: 0.5990** (بهینه‌شده با Optuna) |

### کلاس‌های سگمنتیشن

- **کلاس 0**: پس‌زمینه
- **کلاس 1**: بافت گرانولاسیون (زخم)
- **کلاس 2**: Slough
- **کلاس 3**: نکروز
- **کلاس 4**: استخوان برهنه

---

## 📊 نمودارها

سیستم به صورت خودکار تولید می‌کند:

### 1. نمودار درمان خاص
- ایجاد می‌شود وقتی ≥2 جلسه برای یک درمان وجود داشته باشد
- پیگیری مساحت زخم، slough، نکروز و استخوان در طول زمان
- نمایش درصد تغییر

### 2. نمودار پیشرفت کلی
- ایجاد می‌شود وقتی بیمار چند درمان داشته باشد
- مقایسه مساحت کل زخم در تمام درمان‌ها
- رنگ‌بندی بر اساس نوع درمان

---

## 🛠️ رفع مشکلات

### مدل‌ها یافت نشدند

```
Error: [Errno 2] No such file or directory: '.../models/model_weights_final.weights.h5'
```

**راه‌حل**: مدل‌ها را دانلود و در پوشه `models/` قرار دهید.

### کمبود حافظه GPU

```
RuntimeError: CUDA out of memory
```

**راه‌حل:**
- استفاده از تصاویر کوچک‌تر
- کاهش `WINDOW_SIZE` در تنظیمات
- استفاده از CPU: `DEVICE = torch.device('cpu')`

### تصویر یافت نشد

```
Error: Image file not found at path: /path/to/image.jpg
```

**راه‌حل**: مطمئن شوید مسیر مطلق است و فایل وجود دارد.

---

## 🌐 آپلود به GitHub

### مراحل سریع:

```bash
# 1. شروع Git
git init

# 2. اضافه کردن فایل‌ها
git add .

# 3. اولین commit
git commit -m "Initial commit: Wound Analysis System"

# 4. اضافه کردن remote
git remote add origin https://github.com/YOUR_USERNAME/wound-analysis.git

# 5. Push
git branch -M main
git push -u origin main
```

**⚠️ نکته:** مدل‌ها در `.gitignore` هستند و آپلود نمی‌شوند (حجم زیاد).

---

## 📄 مجوز

[نوع مجوز خود را اینجا مشخص کنید - مثلاً MIT]

---

## 👨‍💻 نویسنده

[نام شما]
- GitHub: [@your-username](https://github.com/your-username)
- ایمیل: your.email@example.com

---

## 🙏 تشکرات

- **Segmentation Models PyTorch** (smp) - Pavel Yakubovskiy
- **Ultralytics YOLO** - تیم Ultralytics
- **TensorFlow/Keras** - Google
- **PyTorch** - Meta AI

---

## 📝 استناد

اگر از این سیستم در تحقیقات خود استفاده می‌کنید:

```bibtex
@software{wound_analysis_system,
  author = {نام شما},
  title = {سیستم تحلیل زخم},
  year = {2024},
  url = {https://github.com/your-username/wound-analysis}
}
```

---

## 🔮 بهبودهای آینده

- [ ] پشتیبانی از پردازش دسته‌ای (Batch)
- [ ] API وب (REST)
- [ ] رابط کاربری وب
- [ ] پشتیبانی از ویدیو
- [ ] چندزبانه بودن
- [ ] خروجی DICOM

---

## 📞 پشتیبانی

برای مشکلات، سوالات یا مشارکت:
- باز کردن Issue در GitHub
- تماس: your.email@example.com

---

**ساخته شده با ❤️ برای بهبود مراقبت از زخم**
