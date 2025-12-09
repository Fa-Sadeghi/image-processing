import json 
from pathlib import Path
from wound_analysis import analyze_wound
import time
t1=time.time()

def main():
    print("="*70)
    print("🏥 WOUND ANALYSIS SYSTEM")
    print("="*70)
    
    # مسیر فایل JSON
    json_file = Path(__file__).parent / "test_input.json"
    
    print(f"\n📄 Input: {json_file}\n")
    
    # اجرا
    result = analyze_wound(str(json_file))
    
    # نمایش کامل خروجی
    print("\n" + "="*70)
    print("📊 COMPLETE RESULT (JSON):")
    print("="*70)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("="*70)
    
    # نمایش ساده‌تر
    print("\n" + "="*70)
    print("📋 SUMMARY:")
    print("="*70)
    print(f"🔢 Status Code: {result.get('code')}")
    
    if result.get('code') == 200:
        print(f"✅ Status: SUCCESS")
        print(f"🖼️  Output Image: {result.get('output_image_path')}")
        print(f"📏 Total Area: {result['areas']['total_wound_area_mm2']} mm²")
        
        if 'therapy_chart_path' in result:
            print(f"📊 Therapy Chart: {result['therapy_chart_path']}")
        
        if 'overall_chart_path' in result:
            print(f"📈 Overall Chart: {result['overall_chart_path']}")
    
    elif result.get('code') == 400:
        print(f"❌ Status: ERROR")
        print(f"📷 Image Path: {result.get('image_path')}")
        print(f"💬 Error Message: {result.get('error_message')}")
    
    else:
        print(f"⚠️  Unknown status code: {result.get('code')}")
    
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
t2=time.time()

print(t2-t1)
