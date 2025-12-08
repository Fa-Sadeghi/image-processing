"""
🧪 تست سیستم تحلیل زخم
"""

import json
import time
from pathlib import Path
from wound_analysis import analyze_wound


def main():
    print("="*70)
    print("🏥 سیستم تحلیل زخم - Wound Analysis System")
    print("="*70)
    
    # مسیر فایل JSON
    json_file = Path(__file__).parent / "test_input.json"
    
    if not json_file.exists():
        print(f"\n❌ خطا: فایل test_input.json یافت نشد!")
        print(f"مسیر مورد انتظار: {json_file}")
        print("\nفایل test_input.json را با این فرمت بسازید:")
        print(json.dumps({
            "id": "P001",
            "image": "/مسیر/به/تصویر/زخم.jpg",
            "therapy": "T1",
            "therapy_session": 1
        }, indent=2, ensure_ascii=False))
        return
    
    print(f"\n📄 ورودی: {json_file}\n")
    
    # اجرا با زمان‌سنجی
    t1 = time.time()
    result = analyze_wound(str(json_file))
    t2 = time.time()
    
    # نمایش کامل خروجی
    print("\n" + "="*70)
    print("📊 نتیجه کامل (JSON):")
    print("="*70)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("="*70)
    
    # نمایش خلاصه
    print("\n" + "="*70)
    print("📋 خلاصه:")
    print("="*70)
    print(f"🔢 کد وضعیت: {result.get('code')}")
    
    if result.get('code') == 200:
        print(f"✅ وضعیت: موفق")
        print(f"🖼️  تصویر خروجی: {result.get('output_image_path')}")
        print(f"📏 مساحت کل: {result['areas']['total_wound_area_mm2']} mm²")
        print(f"   - بافت گرانولاسیون: {result['areas']['wound_granulation_mm2']} mm²")
        print(f"   - Slough: {result['areas']['slough_mm2']} mm²")
        print(f"   - نکروز: {result['areas']['necrosis_mm2']} mm²")
        print(f"   - استخوان: {result['areas']['bone_mm2']} mm²")
        
        if 'therapy_chart_path' in result:
            print(f"📊 نمودار درمان: {result['therapy_chart_path']}")
        
        if 'overall_chart_path' in result:
            print(f"📈 نمودار کلی: {result['overall_chart_path']}")
    
    elif result.get('code') == 400:
        print(f"❌ وضعیت: خطا")
        print(f"📷 مسیر تصویر: {result.get('image_path')}")
        print(f"💬 پیام خطا: {result.get('error_message')}")
    
    else:
        print(f"⚠️  کد وضعیت ناشناخته: {result.get('code')}")
    
    print("="*70)
    print(f"\n⏱️  زمان پردازش: {t2-t1:.2f} ثانیه\n")


if __name__ == "__main__":
    main()
