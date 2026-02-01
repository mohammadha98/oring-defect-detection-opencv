import streamlit as st
import cv2
import numpy as np
import os
import sys

# Add src to python path to allow importing main.py
sys.path.append(os.path.join(os.path.dirname(__file__), 'oring_defect_detector', 'src'))

from main import process_image

# Page Config
st.set_page_config(page_title="سیستم تشخیص عیب اورینگ", page_icon="🔧", layout="centered")

# Title and Description
st.title("🔧 سیستم تشخیص عیب اورینگ")
st.markdown("""
این اپلیکیشن با استفاده از تکنیک‌های بینایی ماشین (Computer Vision)، تصاویر اورینگ‌ها را تحلیل کرده و آن‌ها را در سه دسته طبقه‌بندی می‌کند:
- **Good (سالم):** حلقه کامل و بدون نقص
- **Break (شکسته):** حلقه پاره شده
- **Notch (دارای بریدگی):** حلقه پیوسته اما دارای زدگی یا بریدگی
""")

# File Uploader
uploaded_file = st.file_uploader("لطفاً تصویر اورینگ را آپلود کنید", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    # Read the file
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    
    if image is not None:
        # Process the image
        results = process_image(image_path=None, return_data=True, input_image=image)
        
        if results:
            # Display Images (Original vs Binary)
            st.subheader("تصاویر پردازش شده")
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(results['original_image'], caption="تصویر اصلی", channels="BGR")
            
            with col2:
                st.image(results['binary_image'], caption="تصویر باینری (Otsu)", channels="GRAY")
            
            # Diagnostics Report
            st.markdown("---")
            st.subheader("📊 گزارش تشخیص (Diagnostics Report)")
            
            # Metrics
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric(label="تعداد کانتورهای اصلی", value=results['filtered_contour_count'])
            with m_col2:
                st.metric(label="شاخص گردی (Circularity)", value=f"{results['circularity']:.4f}")
            
            # Classification Result
            classification = results['classification']
            st.markdown("### نتیجه نهایی:")
            
            if classification == "Good":
                st.success(f"✅ {classification} (سالم)")
            elif classification == "Notch":
                st.warning(f"⚠️ {classification} (دارای بریدگی)")
            elif classification == "Break":
                st.error(f"❌ {classification} (شکسته)")
            else:
                st.info(f"❓ {classification} (ناشناخته)")
                
            # Visual Contour Inspection
            if results['largest_contour'] is not None:
                st.markdown("---")
                st.subheader("🔍 تحلیل بصری کانتور")
                
                contour_img = results['original_image'].copy()
                cv2.drawContours(contour_img, [results['largest_contour']], -1, (0, 255, 0), 2)
                
                st.image(contour_img, caption="بزرگترین کانتور شناسایی شده (سبز)", channels="BGR")
                
    else:
        st.error("خطا در خواندن تصویر. لطفاً فایل معتبر آپلود کنید.")
