"""
🧪 Test Script for Wound Analysis System v3.0
==============================================
با پشتیبانی از Depth Filter
"""

import json 
from pathlib import Path
from wound_analysis import analyze_wound
import time
import numpy as np


def convert_to_native(obj):
    if isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    else:
        return obj


def main():
    print("\n" + "="*70)
    print("🏥 WOUND ANALYSIS SYSTEM - V3.0 (WITH DEPTH FILTER)")
    print("="*70)
    
    # ⏱️ شروع زمان‌سنجی
    t1 = time.time()
    
    # مسیر فایل JSON
    json_file = Path(__file__).parent / "test_input.json"
    
    print(f"\n📄 Input: {json_file}\n")
    
    # اجرا
    result = analyze_wound(str(json_file))
    
    # ⏱️ پایان زمان‌سنجی
    t2 = time.time()
    elapsed = t2 - t1
    
    # ✅ تبدیل به types قابل serialize
    result = convert_to_native(result)
    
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
        
        # مساحت‌ها
        print(f"\n📏 AREAS:")
        areas = result.get('areas', {})
        print(f"   • Wound (Granulation): {areas.get('wound_granulation_mm2', 0)} mm²")
        print(f"   • Slough: {areas.get('slough_mm2', 0)} mm²")
        print(f"   • Necrosis: {areas.get('necrosis_mm2', 0)} mm²")
        print(f"   • Bone: {areas.get('bone_mm2', 0)} mm²")
        print(f"   • 📐 TOTAL: {areas.get('total_wound_area_mm2', 0)} mm²")
        
        # آمار فیلترها
        print(f"\n🔧 FILTER STATS:")
        filter_stats = result.get('filter_stats', {})
        print(f"   • Depth Filter Used: {'✅ Yes' if filter_stats.get('depth_used') else '❌ No'}")
        print(f"   • Skin Detected: {'✅ Yes' if filter_stats.get('skin_detected') else '❌ No'}")
        print(f"   • ✅ Accepted Pixels: {filter_stats.get('accepted_pixels', 0)}")
        print(f"   • ❌ Rejected (Depth): {filter_stats.get('rejected_depth_pixels', 0)}")
        print(f"   • ❌ Rejected (Proximity): {filter_stats.get('rejected_proximity_pixels', 0)}")
        print(f"   • ❌ Rejected (Uniform): {filter_stats.get('rejected_uniform_pixels', 0)}")
        
        # مربع مرجع
        print(f"\n📐 REFERENCE SQUARE:")
        ref = result.get('reference_square', {})
        print(f"   • Area (pixels): {ref.get('area_pixels', 0)}")
        print(f"   • Area (mm²): {ref.get('area_mm2', 100)}")
        print(f"   • Pixels per mm²: {ref.get('pixels_per_mm2', 0)}")
        
        # نمودارها
        if 'therapy_chart_path' in result:
            print(f"\n📊 Therapy Chart: {result['therapy_chart_path']}")
    
    elif result.get('code') == 400:
        print(f"❌ Status: ERROR")
        print(f"📷 Image Path: {result.get('image_path')}")
        print(f"💬 Error Message: {result.get('error_message')}")
    
    # زمان اجرا
    print("\n" + "="*70)
    print(f"⏱️  Execution Time: {elapsed:.2f} seconds")
    print("="*70 + "\n")
    
    return result


if __name__ == "__main__":
    main()
